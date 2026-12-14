// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Late DCT128 placement over a closed small-transform seed. Each AC group
//! owns its layout, quantizer and token scratch. The final writer judges the
//! combined group edits against the same incumbent used by the other passes.

use super::super::ac_group::predict_from_top_and_left;
use super::super::ac_strategy::{
    AcStrategyMap, COVERED_X, COVERED_Y, RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT32X32,
    RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT128X128,
};
use super::super::ac_strategy_rd::{edge_isolation::EdgeIsolation, retained::Cover};
use super::super::ac_trellis::{AnsCostTable, GroupRect};
use super::super::adaptive_rdo::layout::TileTrial;
use super::super::bitstream::{ProgressivePassConfig, tokenize_ac_group};
use super::super::common::{DCT_BLOCK_SIZE, GROUP_DIM_IN_BLOCKS};
use super::super::dc_coding::clamped_gradient;
use super::super::rdo_oracle::{CropObjective, IqaObjective};
use super::super::ssim2_rdo::{Ssim2Ref, Ssim2Scratch};
use super::super::transform::{FrameDctCache, GroupTransformResult, TransformOutput};
use super::super::tuning_policy::Ssim2TuneKnobs;
use super::ac_feedback::{
    coded_bits, default_rate_lambda, fit_code, frame_tokens, group_trellis, token_prices,
};
use super::crop::{
    CropGeom, LocalCropBuffers, affected_metric_rect, clone_acs, edit_crop, estimate_ac_meta_bits,
    estimate_cfl_bits, measure_single_transform_ac_bits, scatter_group_into_crop, site_is_closed,
    slice_ref_crop,
};
use super::hf_payload::Payload;
use super::ranked_moves::RankedMoves;
use super::reconstruction_memo::{PendingReconstruction, ReconstructionMemo};
use super::ssim2_checkpoint::{Checkpoint, FrameSsim2, Rect as PixelRect, Region, ScoreScratch};
use super::state::{EntropyCache, FrameState, Mode2Context};
use super::wire_trial::Candidate;
use crate::api::ProgressiveMode;
use crate::budget::MemoryBudget;
use crate::entropy_coding::token::Token;
use crate::error::{Error, Result, check_stop};

mod affected_rate;
mod rate_bracket;
pub(super) mod sites;
use affected_rate::AffectedRate;
use rate_bracket::RateBracket;

const SITE: usize = 16;
const MAX_SEED_HF_BPP: f64 = 1.0;
const MAX_MID_SPLITS: usize = 48;
const MAX_RATE_SPLITS: usize = 24;
const MAX_SPLIT_QUOTES: usize = 6;
pub(super) const HALVES: [(usize, usize, u8); 4] = [
    (0, 0, RAW_STRATEGY_DCT128X64),
    (8, 0, RAW_STRATEGY_DCT128X64),
    (0, 0, RAW_STRATEGY_DCT64X128),
    (0, 8, RAW_STRATEGY_DCT64X128),
];

pub(super) fn adaptive_large_layout(ctx: &Mode2Context<'_>) -> bool {
    cfg!(feature = "adaptive-rdo")
        && ctx.encoder.adaptive_rdo
        && ctx.constraints.allow_dct128
        && sites::has_room(
            ctx.xsize_blocks,
            ctx.ysize_blocks,
            adaptive_rectangular_edges(ctx),
        )
}

fn adaptive_rectangular_edges(ctx: &Mode2Context<'_>) -> bool {
    cfg!(feature = "adaptive-rdo")
        && ctx.encoder.adaptive_rdo
        && !super::spatial_qf::adaptive_source_order(ctx.encoder)
        && !std::env::var_os("IMAZEN_JXLRDO_ADAPTIVE_LAYOUT_SITES")
            .is_some_and(|arm| arm == "square-sites-v1")
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::vardct) enum Trial {
    SmallSeed,
    Place,
    FrameCheckpoint,
    FrameCheckpointTrellis,
    FrameCheckpointPayload,
    FrameCheckpointBand,
    FrameRetainBand,
    FrameRetainSplit,
    FrameRetainCoarse,
    FrameRateSplit,
    FrameRetainedRateSplit,
}

impl Trial {
    pub(super) fn uses_frame_checkpoint(self) -> bool {
        matches!(
            self,
            Self::FrameCheckpoint
                | Self::FrameCheckpointTrellis
                | Self::FrameCheckpointPayload
                | Self::FrameCheckpointBand
                | Self::FrameRetainBand
                | Self::FrameRetainSplit
                | Self::FrameRetainCoarse
                | Self::FrameRateSplit
                | Self::FrameRetainedRateSplit
        )
    }

    pub(in crate::vardct) fn keeps_initial_128(self) -> bool {
        matches!(
            self,
            Self::FrameRetainBand
                | Self::FrameRetainSplit
                | Self::FrameRetainCoarse
                | Self::FrameRateSplit
                | Self::FrameRetainedRateSplit
        )
    }

    pub(in crate::vardct) fn from_env() -> Option<Self> {
        match std::env::var_os("IMAZEN_JXLRDO_LARGE_LAYOUT").as_deref() {
            Some(s) if s == "small-seed-v1" => Some(Self::SmallSeed),
            Some(s) if s == "after-ac-v1" => Some(Self::Place),
            Some(s) if s == "frame-checkpoint-v1" => Some(Self::FrameCheckpoint),
            Some(s) if s == "frame-checkpoint-trellis-v1" => Some(Self::FrameCheckpointTrellis),
            Some(s) if s == "frame-checkpoint-payload-v1" => Some(Self::FrameCheckpointPayload),
            Some(s) if s == "frame-checkpoint-band-v1" => Some(Self::FrameCheckpointBand),
            Some(s) if s == "frame-retain-band-v1" => Some(Self::FrameRetainBand),
            Some(s) if s == "frame-retain-split-v1" => Some(Self::FrameRetainSplit),
            Some(s) if s == "frame-retain-coarse-v1" => Some(Self::FrameRetainCoarse),
            Some(s) if s == "frame-rate-split-v1" => Some(Self::FrameRateSplit),
            Some(s) if s == "frame-retained-rate-split-v1" => Some(Self::FrameRetainedRateSplit),
            _ => None,
        }
    }
}

struct Patch {
    raw_strategy: u8,
    qf: u8,
    levels: GroupTransformResult,
    payload: Payload,
}

impl Patch {
    fn rect(&self) -> GroupRect {
        let t = &self.levels;
        GroupRect {
            x: t.start_bx,
            y: t.start_by,
            w: t.width,
            h: t.height,
        }
    }

    fn apply(
        self,
        layout: &mut AcStrategyMap,
        field: &mut [u8],
        t: &mut TransformOutput,
        xb: usize,
    ) {
        let GroupRect { x, y, w, h } = self.rect();
        layout.set(x, y, self.raw_strategy);
        for row in y..y + h {
            field[row * xb + x..row * xb + x + w].fill(self.qf);
        }
        self.levels.scatter_into(t, xb);
    }
}

struct GroupTrial {
    rect: GroupRect,
    layout: AcStrategyMap,
    qf: Vec<u8>,
    ac: [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    nz: [Vec<Vec<u8>>; 3],
    raw_nz: [Vec<Vec<u16>>; 3],
    crop: LocalCropBuffers,
    judge: Option<CropJudge>,
}

struct CropJudge {
    reference: Option<Ssim2Ref>,
    scratch: Option<Ssim2Scratch>,
    objective: CropObjective,
}

impl GroupTrial {
    fn new(
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        objective: Option<&IqaObjective>,
        rect: GroupRect,
        geom: CropGeom,
    ) -> Self {
        let GroupRect { x, y, w, h } = rect;
        let judge = objective.map(|objective| {
            let (planes, interleaved) = slice_ref_crop(ctx.linear_rgb, ctx.width, geom);
            let objective = objective.prepare_crop_evaluator(
                [&planes[0], &planes[1], &planes[2]],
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
            let scratch = reference
                .as_ref()
                .map(|_| Ssim2Scratch::new(geom.pw, geom.ph));
            CropJudge {
                reference,
                scratch,
                objective,
            }
        });
        let mut layout = AcStrategyMap::new_dct8(w, h);
        for by in y..y + h {
            for bx in x..x + w {
                if state.ac_strategy.is_first(bx, by) {
                    layout.set(bx - x, by - y, state.ac_strategy.raw_strategy(bx, by));
                }
            }
        }
        let xb = ctx.xsize_blocks;
        let qf = (y..y + h)
            .flat_map(|by| {
                state.quant_field[by * xb + x..by * xb + x + w]
                    .iter()
                    .copied()
            })
            .collect();
        let crop = LocalCropBuffers::from_frame(
            geom,
            state.ac_strategy,
            state.quant_field,
            &state.cur_sharp,
            state.cfl_map,
            state.transform_out,
            xb,
        );
        Self {
            rect,
            layout,
            qf,
            ac: region_rows(&state.transform_out.quant_ac, rect),
            nz: region_rows(&state.transform_out.nzeros, rect),
            raw_nz: region_rows(&state.transform_out.raw_nzeros, rect),
            crop,
            judge,
        }
    }

    fn place(&mut self, patch: &Patch) {
        let GroupRect { x, y, w, h } = patch.rect();
        let (lx, ly) = (x - self.rect.x, y - self.rect.y);
        let geom = self.crop.geom;
        let (cx, cy) = (x - geom.cbx0, y - geom.cby0);
        self.layout.set(lx, ly, patch.raw_strategy);
        self.crop.sub_acs.set_crop_local(cx, cy, patch.raw_strategy);
        for dy in 0..h {
            let row = (ly + dy) * self.rect.w + lx;
            self.qf[row..row + w].fill(patch.qf);
            let crop_row = (cy + dy) * geom.bw() + cx;
            self.crop.sub_qf[crop_row..crop_row + w].fill(patch.qf);
            for c in 0..3 {
                let src = dy * w..(dy + 1) * w;
                self.ac[c][ly + dy][lx..lx + w]
                    .copy_from_slice(&patch.levels.quant_ac[c][src.clone()]);
                self.nz[c][ly + dy][lx..lx + w]
                    .copy_from_slice(&patch.levels.nzeros[c][src.clone()]);
                self.raw_nz[c][ly + dy][lx..lx + w]
                    .copy_from_slice(&patch.levels.raw_nzeros[c][src]);
            }
        }
        scatter_group_into_crop(&patch.levels, &mut self.crop);
    }

    fn restore(&mut self, patch: &Patch, base: &FrameState<'_>, xb: usize) {
        let GroupRect { x, y, w, h } = patch.rect();
        let geom = self.crop.geom;
        let (lx, cx) = (x - self.rect.x, x - geom.cbx0);
        let t = &*base.transform_out;
        for by in y..y + h {
            let (ly, cy) = (by - self.rect.y, by - geom.cby0);
            let qf = &base.quant_field[by * xb + x..by * xb + x + w];
            self.qf[ly * self.rect.w + lx..ly * self.rect.w + lx + w].copy_from_slice(qf);
            self.crop.sub_qf[cy * geom.bw() + cx..cy * geom.bw() + cx + w].copy_from_slice(qf);
            for c in 0..3 {
                let ac = &t.quant_ac[c][by][x..x + w];
                self.ac[c][ly][lx..lx + w].copy_from_slice(ac);
                self.nz[c][ly][lx..lx + w].copy_from_slice(&t.nzeros[c][by][x..x + w]);
                self.raw_nz[c][ly][lx..lx + w].copy_from_slice(&t.raw_nzeros[c][by][x..x + w]);
                self.crop.sub_qac[c][cy][cx..cx + w].copy_from_slice(ac);
                self.crop.sub_qdc[c][cy][cx..cx + w].copy_from_slice(&t.quant_dc[c][by][x..x + w]);
            }
            for bx in x..x + w {
                if base.ac_strategy.is_first(bx, by) {
                    let raw = base.ac_strategy.raw_strategy(bx, by);
                    self.layout.set(bx - self.rect.x, ly, raw);
                    self.crop.sub_acs.set_crop_local(bx - geom.cbx0, cy, raw);
                }
            }
        }
    }

    fn bits(
        &self,
        entropy: &EntropyCache,
        prices: &AnsCostTable,
        config: &ProgressivePassConfig,
    ) -> f64 {
        self.with_aux_bits(self.hf_bits(entropy, prices, config), entropy)
    }

    fn hf_bits(
        &self,
        entropy: &EntropyCache,
        prices: &AnsCostTable,
        config: &ProgressivePassConfig,
    ) -> f64 {
        let GroupRect { w, h, .. } = self.rect;
        let tokens = tokenize_ac_group(
            0,
            w,
            h,
            1,
            &self.ac,
            &self.nz,
            &self.raw_nz,
            &self.qf,
            &self.layout,
            &entropy.bcm,
            entropy.custom_orders.as_deref(),
            entropy.used_orders,
            config,
        );
        token_prices(prices, &tokens[0])
    }

    fn with_aux_bits(&self, ac: f64, entropy: &EntropyCache) -> f64 {
        self.with_aux_bits_for(ac, entropy, self.rect)
    }

    fn with_aux_bits_for(&self, ac: f64, entropy: &EntropyCache, extent: GroupRect) -> f64 {
        let GroupRect { x, y, w, h } = extent;
        let geom = self.crop.geom;
        let lx = x.saturating_sub(geom.cbx0);
        let ly = y.saturating_sub(geom.cby0);
        let right = (x + w + 1).saturating_sub(geom.cbx0).min(geom.bw());
        let bottom = (y + h + 1).saturating_sub(geom.cby0).min(geom.bh());
        let mut dc = 0.0;
        // Include the next row and column when present. Their causal residuals
        // can change even though the proposed transform ends at the group edge.
        for c in 0..3 {
            let p = &self.crop.sub_qdc[c];
            for by in ly..bottom {
                for bx in lx..right {
                    let n = if by > 0 { p[by - 1][bx] } else { 0 };
                    let w = if bx > 0 { p[by][bx - 1] } else { 0 };
                    let nw = if bx > 0 && by > 0 {
                        p[by - 1][bx - 1]
                    } else {
                        0
                    };
                    dc += entropy
                        .dc_emp
                        .bits(c, p[by][bx] - clamped_gradient(n, w, nw));
                }
            }
        }
        ac + 0.75 * dc + estimate_ac_meta_bits(&self.layout, &self.qf, self.rect.w, self.rect.h)
    }

    fn draw(&mut self, ctx: &Mode2Context<'_>, state: &FrameState<'_>) -> Result<usize> {
        let smooth = state
            .params
            .dc_adaptive_smoothing(ctx.encoder.resolved_improvements.dc_adaptive_smoothing);
        self.crop
            .reconstruct_linear(ctx.encoder, state.params, smooth, None, ctx.padded_width)
    }

    fn losses(&mut self, ctx: &Mode2Context<'_>, state: &FrameState<'_>) -> Result<Vec<f64>> {
        let stride = self.draw(ctx, state)?;
        let judge = self.judge.as_mut().expect("crop objective allocated");
        Ok(self.crop.score_with(
            stride,
            judge.reference.as_ref(),
            &mut judge.scratch,
            &mut judge.objective,
        ))
    }

    fn draw_candidate(
        &mut self,
        patches: &[&Patch],
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        memo: Option<&ReconstructionMemo>,
    ) -> Result<(Region<'_>, Option<PendingReconstruction>)> {
        let first = patches[0].rect();
        let mut low = (first.x, first.y);
        let mut high = (first.x + first.w, first.y + first.h);
        for p in &patches[1..] {
            let r = p.rect();
            low = (low.0.min(r.x), low.1.min(r.y));
            high = (high.0.max(r.x + r.w), high.1.max(r.y + r.h));
        }
        let rect = affected_metric_rect(ctx, state, low, high);
        let pending = if let Some(memo) = memo {
            let blocks = super::crop::affected_blocks(ctx, state, low, high);
            Some(memo.draw(&mut self.crop, ctx, state, blocks, rect)?)
        } else {
            self.draw(ctx, state)?;
            None
        };
        Ok((self.crop.metric_region(rect)?, pending))
    }
}

fn site_crop(ctx: &Mode2Context<'_>, state: &FrameState<'_>, site: GroupRect) -> CropGeom {
    let GroupRect { x, y, w, h } = site;
    edit_crop(ctx, state, (x, y), (x + w, y + h))
}

fn region_rows<T: Copy>(frame: &[Vec<Vec<T>>; 3], rect: GroupRect) -> [Vec<Vec<T>>; 3] {
    let GroupRect { x, y, w, h } = rect;
    core::array::from_fn(|c| {
        frame[c][y..y + h]
            .iter()
            .map(|row| row[x..x + w].to_vec())
            .collect()
    })
}

struct FrozenPrices<'a> {
    entropy: &'a EntropyCache,
    prices: &'a AnsCostTable,
    config: &'a ProgressivePassConfig,
    frame_bits: f64,
    trellis: Option<Ssim2TuneKnobs>,
    search_payloads: bool,
    search_band: bool,
    reuse_initial: bool,
    halve_sites: bool,
    rectangular_edges: bool,
    mid_trial: Option<MidTrial>,
    affected_rate: bool,
    edge_isolation: Option<EdgeIsolation>,
}

#[derive(Clone, Copy)]
enum MidTrial {
    Split,
    Coarsen,
    RateSplit { retained: bool },
}

impl MidTrial {
    fn is_rate_split(self) -> bool {
        matches!(self, Self::RateSplit { .. })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Split => "mid-split",
            Self::Coarsen => "mid-coarse",
            Self::RateSplit { retained: false } => "rate-split",
            Self::RateSplit { retained: true } => "retained-rate-split",
        }
    }
}

struct PriceScratch {
    tokens: Vec<Token>,
    coefficients: Vec<i32>,
}

impl PriceScratch {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            coefficients: vec![0; SITE * SITE * DCT_BLOCK_SIZE],
        }
    }
}

impl FrozenPrices<'_> {
    fn reuses(&self, state: &FrameState<'_>, xb: usize, x: usize, y: usize, raw: u8) -> bool {
        if !self.reuse_initial
            || !state.ac_strategy.is_first(x, y)
            || state.ac_strategy.raw_strategy(x, y) != raw
        {
            return false;
        }
        let (w, h) = (COVERED_X[raw as usize], COVERED_Y[raw as usize]);
        let start = y * xb + x;
        let quant = state.quant_field[start];
        (0..h).all(|row| {
            let start = start + row * xb;
            state.quant_field[start..start + w]
                .iter()
                .all(|&q| q == quant)
        })
    }

    fn allows(
        &self,
        state: &FrameState<'_>,
        rect: GroupRect,
        xb: usize,
        scratch: &mut PriceScratch,
    ) -> bool {
        let GroupRect { x, y, w, h } = rect;
        if self
            .edge_isolation
            .as_ref()
            .is_some_and(|mask| mask.excludes(x, y, w, h))
            || !site_is_closed(state.ac_strategy, x, y, w, h)
        {
            return false;
        }
        let t = &*state.transform_out;
        let mut bits = 0.0;
        for by in y..y + h {
            for bx in x..x + w {
                if state.ac_strategy.is_first(bx, by) {
                    bits += measure_single_transform_ac_bits(
                        &t.quant_ac,
                        &t.nzeros,
                        &t.raw_nzeros,
                        state.ac_strategy,
                        state.quant_field,
                        bx,
                        by,
                        xb,
                        &self.entropy.bcm,
                        self.entropy.custom_orders.as_deref(),
                        self.entropy.used_orders,
                        self.prices,
                        0,
                        &mut scratch.tokens,
                        &mut scratch.coefficients,
                    );
                }
            }
        }
        bits <= MAX_SEED_HF_BPP * (w * h * DCT_BLOCK_SIZE) as f64
    }
}

/// The incumbent's transform and quantizer are already live in the frame.
/// Copy its levels once so that sparse alternatives use the same DC and CfL
/// and change precisely the scored HF payload.
fn existing_patch(state: &FrameState<'_>, xb: usize, x: usize, y: usize, raw: u8) -> Patch {
    let (w, h) = (COVERED_X[raw as usize], COVERED_Y[raw as usize]);
    let mut levels = GroupTransformResult::new(x, y, w, h);
    let source = &*state.transform_out;
    for c in 0..3 {
        for row in 0..h {
            let src = x..x + w;
            let dst = row * w..(row + 1) * w;
            let dc = (y + row) * xb + x;
            levels.quant_dc[c][dst.clone()]
                .copy_from_slice(&source.quant_dc[c][y + row][src.clone()]);
            levels.float_dc[c][dst.clone()].copy_from_slice(&source.float_dc[c][dc..dc + w]);
            levels.quant_ac[c][dst.clone()]
                .copy_from_slice(&source.quant_ac[c][y + row][src.clone()]);
            levels.nzeros[c][dst.clone()].copy_from_slice(&source.nzeros[c][y + row][src.clone()]);
            levels.raw_nzeros[c][dst].copy_from_slice(&source.raw_nzeros[c][y + row][src]);
        }
    }
    Patch {
        raw_strategy: raw,
        qf: state.quant_field[y * xb + x],
        levels,
        payload: Payload::Full,
    }
}

pub(super) fn patch_quant(
    field: &[u8],
    stride: usize,
    rect: GroupRect,
    distance: f32,
    adaptive: bool,
) -> u8 {
    let GroupRect { x, y, w, h } = rect;
    let mut sum = 0u32;
    let mut high = 1u8;
    for by in y..y + h {
        for &q in &field[by * stride + x..by * stride + x + w] {
            sum += u32::from(q);
            high = high.max(q);
        }
    }
    if adaptive {
        return super::super::adaptive_rdo::aggregate_quant(high, sum, w * h, distance);
    }
    let mean = sum as f32 / (w * h) as f32;
    let mix = 1.0 - ((distance - 1.54138) * 0.56391).clamp(0.0, 1.0);
    (f32::from(high) * mix + mean * (1.0 - mix))
        .round()
        .clamp(1.0, 255.0) as u8
}

#[cfg(test)]
#[test]
fn adaptive_rdo_leaf_uses_maximum_for_two_block_owners() {
    let field = [255, 8, 12, 255, 255, 16, 12, 255];
    let horizontal = GroupRect {
        x: 1,
        y: 0,
        w: 2,
        h: 1,
    };
    let vertical = GroupRect {
        x: 1,
        y: 0,
        w: 1,
        h: 2,
    };
    assert_eq!(patch_quant(&field, 4, horizontal, 4.0, false), 10);
    assert_eq!(patch_quant(&field, 4, horizontal, 4.0, true), 12);
    assert_eq!(patch_quant(&field, 4, vertical, 4.0, false), 12);
    assert_eq!(patch_quant(&field, 4, vertical, 4.0, true), 16);
}

#[allow(clippy::too_many_arguments)]
fn make_patch(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    field: &mut [u8],
    frozen: &FrozenPrices<'_>,
    (x, y): (usize, usize),
    raw: u8,
    qf_override: Option<u8>,
    source_cache: Option<&FrameDctCache>,
) -> Result<Option<Patch>> {
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let (w, h) = (COVERED_X[raw as usize], COVERED_Y[raw as usize]);
    let mut layout = AcStrategyMap::new_dct8_tile(xb, yb, x, y, w, h);
    layout.set(x, y, raw);
    let qf = qf_override.unwrap_or_else(|| {
        patch_quant(
            state.quant_field,
            xb,
            GroupRect { x, y, w, h },
            state.params.distance,
            ctx.encoder.adaptive_rdo,
        )
    });
    for by in y..y + h {
        field[by * xb + x..by * xb + x + w].fill(qf);
    }
    let mut levels = GroupTransformResult::new(x, y, w, h);
    let prepared_cache = (source_cache.is_none() && frozen.trellis.is_some())
        .then(|| {
            FrameDctCache::prepare_region(
                [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b],
                ctx.padded_width,
                (x, y),
                (w, h),
                &layout,
                ctx.encoder.source_dct(),
                ctx.encoder.budget.as_ref(),
                ctx.stop,
            )
        })
        .transpose()?;
    let cache = source_cache.or(prepared_cache.as_ref());
    ctx.encoder.transform_blocks_into_with_rdoq(
        ctx.xyb_x,
        ctx.xyb_y,
        ctx.xyb_b,
        ctx.padded_width,
        xb,
        state.params,
        field,
        state.cfl_map,
        &layout,
        y,
        y + h,
        x,
        x + w,
        None,
        &mut levels,
        cache,
        None,
    );
    let qf = levels.quant_adjustments.first().map_or(qf, |&(_, q)| q);
    // Header flags are determined from the incumbent before the terminal race.
    if !levels
        .quant_dc
        .iter()
        .flatten()
        .all(|&v| i16::try_from(v).is_ok())
    {
        return Ok(None);
    }
    let mut patch = Patch {
        raw_strategy: raw,
        qf,
        levels,
        payload: Payload::Full,
    };
    apply_patch_trellis(ctx, state, &layout, frozen, &mut patch, cache);
    Ok(Some(patch))
}

fn apply_patch_trellis(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    layout: &AcStrategyMap,
    frozen: &FrozenPrices<'_>,
    patch: &mut Patch,
    cache: Option<&FrameDctCache>,
) {
    if let Some(knobs) = &frozen.trellis {
        let rect = patch.rect();
        let GroupRect { x, y, .. } = rect;
        let group_x = x / GROUP_DIM_IN_BLOCKS * GROUP_DIM_IN_BLOCKS;
        let seed = state.transform_out.nzeros.each_ref().map(|plane| {
            let top = (y % GROUP_DIM_IN_BLOCKS != 0).then(|| &plane[y - 1][group_x..]);
            predict_from_top_and_left(top, &plane[y][group_x..], x - group_x, 32)
        });
        let trellis = group_trellis(
            ctx,
            state,
            layout,
            frozen.entropy.into(),
            frozen.prices,
            knobs,
            seed,
        );
        let ac = trellis.quantize(rect, |_, _| patch.qf, cache);
        patch.levels.quant_ac = ac.quant_ac.map(Vec::into_boxed_slice);
        patch.levels.nzeros = ac.nzeros.map(Vec::into_boxed_slice);
        patch.levels.raw_nzeros = ac.raw_nzeros.map(Vec::into_boxed_slice);
    }
}

struct LayoutScore {
    indices: &'static [usize],
    net: f64,
    bits: f64,
    hf_bits: Option<f64>,
    losses: Vec<f64>,
}

impl LayoutScore {
    fn nominate(self, best: &mut Option<Self>) {
        if best.as_ref().is_none_or(|b| b.net < self.net) {
            *best = Some(self);
        }
    }
}

fn choose_payload(
    full: Patch,
    options: &FrozenPrices<'_>,
    incumbent: bool,
    mut score: impl FnMut(&Patch) -> Result<Option<LayoutScore>>,
) -> Result<Option<(Patch, LayoutScore)>> {
    let mut best = if incumbent {
        None
    } else {
        score(&full)?.map(|s| (None, s))
    };
    if options.search_payloads {
        for payload in Payload::alternatives(&full.levels, options.search_band) {
            let Some(levels) = payload.levels(&full.levels) else {
                continue;
            };
            let trial = Patch {
                raw_strategy: full.raw_strategy,
                qf: full.qf,
                levels,
                payload,
            };
            if let Some(s) = score(&trial)?
                && best.as_ref().is_none_or(|(_, prior)| s.net > prior.net)
            {
                best = Some((Some(trial), s));
            }
        }
    }
    Ok(best.map(|(patch, s)| (patch.unwrap_or(full), s)))
}

struct FrameJudge<'a, 'ref_frame> {
    metric: &'a mut FrameSsim2<'ref_frame>,
    objective: &'a mut IqaObjective,
    bits: &'a mut f64,
    checkpoint: &'a mut Checkpoint,
    memo: Option<&'a mut ReconstructionMemo>,
    read_only: bool,
    adaptive_score: Option<super::spatial_qf::AdaptiveExchange>,
}

impl FrameJudge<'_, '_> {
    fn quote(
        &self,
        pixels: Region<'_>,
        scratch: &mut ScoreScratch,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f64> {
        if let Some(exchange) = self.adaptive_score {
            self.metric
                .score_region_weighted_sum(pixels, scratch, stop)
                .map(|sum| exchange.loss.map_weighted_sum(sum))
        } else {
            self.metric.score_region(pixels, scratch, stop)
        }
    }

    fn install_quote(
        &mut self,
        pixels: Region<'_>,
        loss: f64,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        if let Some(exchange) = self.adaptive_score {
            self.metric
                .apply_quoted_score(pixels, loss, self.checkpoint, stop, |frame| {
                    exchange.loss.measure(frame)
                })
        } else {
            self.metric
                .apply_quoted(pixels, loss, self.checkpoint, stop)
        }
    }

    fn compare(&self, base: &[f64], trial: &[f64], change: f64) -> (bool, f64) {
        if let Some(exchange) = self.adaptive_score {
            exchange.compare(base[0], trial[0], *self.bits, change)
        } else {
            let rate = 100.0 * (change / *self.bits).ln_1p();
            self.objective.eval_move(base, trial, rate)
        }
    }

    fn losses(&mut self) -> Vec<f64> {
        if let Some(exchange) = self.adaptive_score {
            return vec![exchange.loss.measure(self.metric)];
        }
        let p = self.metric.pixels();
        self.objective.score_all(
            self.metric.loss(),
            p.pixels,
            p.stride,
            p.rect.width(),
            p.rect.height(),
        )
    }
}

enum GroupFrame<'a, 'codec> {
    Shared(&'a FrameState<'codec>),
    Editable(&'a mut FrameState<'codec>),
}

impl<'codec> GroupFrame<'_, 'codec> {
    fn get(&self) -> &FrameState<'codec> {
        match self {
            Self::Shared(state) => state,
            Self::Editable(state) => state,
        }
    }
}

#[derive(Default)]
struct GroupResult {
    patches: Vec<Patch>,
    pixels: usize,
    sites: usize,
    transforms: usize,
    cfl_only: usize,
    lf_only: usize,
    near_lf: usize,
    memo_trials: usize,
    incumbent_payloads: usize,
    regional_quotes: usize,
    eligible_sites: usize,
    skipped_sites: usize,
    verified_hf_quotes: usize,
}

fn search_group(
    ctx: &Mode2Context<'_>,
    mut input: GroupFrame<'_, '_>,
    objective: Option<&IqaObjective>,
    frozen: &FrozenPrices<'_>,
    rect: GroupRect,
    mut frame: Option<FrameJudge<'_, '_>>,
) -> Result<GroupResult> {
    check_stop(ctx.stop)?;
    let state = input.get();
    let GroupRect { x, y, w, h } = rect;
    if !sites::has_room(w, h, frozen.rectangular_edges) {
        return Ok(GroupResult::default());
    }
    let xb = ctx.xsize_blocks;
    let mut price_scratch = PriceScratch::new();
    let mut admitted = Vec::new();
    for site in sites::sites(rect, frozen.rectangular_edges) {
        check_stop(ctx.stop)?;
        let halves = HALVES.map(|(dx, dy, raw)| {
            let (w, h) = (COVERED_X[raw as usize], COVERED_Y[raw as usize]);
            let (x, y) = (site.x + dx, site.y + dy);
            sites::fits(site, dx, dy, raw)
                && (frozen.reuses(state, xb, x, y, raw)
                    || frozen.allows(state, GroupRect { x, y, w, h }, xb, &mut price_scratch))
        });
        let incumbent_square = sites::fits(site, 0, 0, RAW_STRATEGY_DCT128X128)
            && frozen.reuses(state, xb, site.x, site.y, RAW_STRATEGY_DCT128X128);
        if incumbent_square || halves.iter().any(|&eligible| eligible) {
            admitted.push((site, halves, incumbent_square));
        }
    }
    if admitted.is_empty() {
        return Ok(GroupResult::default());
    }
    let eligible_sites = admitted.len();
    if frozen.halve_sites
        && eligible_sites > 1
        && let Some(judge) = frame.as_ref().filter(|j| j.read_only)
    {
        let mut ranked = RankedMoves::new(eligible_sites.div_ceil(2));
        for &(site, halves, square) in &admitted {
            let priority = judge.metric.block_deficit_density(site);
            ranked.push(priority as f32, (site, halves, square));
        }
        admitted.clear();
        admitted.extend(ranked.into_rank_order());
        // Preserve causal raster decisions among the retained sites.
        admitted.sort_unstable_by_key(|&(site, _, _)| (site.y, site.x));
    }
    let group_geom = CropGeom::from_site(
        state.ac_strategy,
        x,
        y,
        w,
        h,
        if frame.is_some() { 20 } else { 8 },
        xb,
        ctx.ysize_blocks,
        ctx.width,
        ctx.height,
    );
    let working = (group_geom.bw() * group_geom.bh() * DCT_BLOCK_SIZE) as u64 * 160
        + state.quant_field.len() as u64;
    let _working = MemoryBudget::reserve_opt(ctx.encoder.budget.as_ref(), working)?;
    let mut field = state.quant_field.clone();
    let geom = if frame.is_some() {
        site_crop(ctx, state, admitted[0].0)
    } else {
        group_geom
    };
    let mut group = GroupTrial::new(ctx, state, objective, rect, geom);
    let mut base_loss = if let Some(judge) = &mut frame {
        judge.losses()
    } else {
        group.losses(ctx, state)?
    };
    let mut base_hf = frame
        .as_ref()
        .filter(|judge| judge.adaptive_score.is_some())
        .map(|_| group.hf_bits(frozen.entropy, frozen.prices, frozen.config));
    let mut base_bits = if let Some(hf) = base_hf {
        group.with_aux_bits(hf, frozen.entropy)
    } else {
        group.bits(frozen.entropy, frozen.prices, frozen.config)
    };
    let mut result = GroupResult {
        eligible_sites,
        skipped_sites: eligible_sites - admitted.len(),
        ..GroupResult::default()
    };
    let mut winning_checkpoint = Checkpoint::default();
    let mut quote_scratch = ScoreScratch::default();
    let verify_edits = ctx.trace
        && frame.is_some()
        && std::env::var_os("IMAZEN_JXLRDO_CHECKPOINT_VERIFY_EDITS").is_some();
    if frame.is_none() {
        result.pixels = geom.pw * geom.ph;
    }
    for (index, (site, halves, incumbent_square)) in admitted.into_iter().enumerate() {
        let (sx, sy) = (site.x, site.y);
        let state = input.get();
        if frame.is_some() && index > 0 {
            let geom = site_crop(ctx, state, site);
            group.crop = LocalCropBuffers::from_frame(
                geom,
                state.ac_strategy,
                state.quant_field,
                &state.cur_sharp,
                state.cfl_map,
                state.transform_out,
                xb,
            );
        }
        let crop_pixels = group.crop.geom.pw * group.crop.geom.ph;
        let mut affected = base_hf.map(|hf| AffectedRate::new(&group, frozen, site, hf));
        if let Some(hf) = base_hf {
            base_bits = group.with_aux_bits_for(hf, frozen.entropy, site);
        }
        let mut best: Option<LayoutScore> = None;
        let mut winning_net = f64::NEG_INFINITY;
        let mut winning_raw = None;
        let mut parts: [Option<Patch>; 5] = core::array::from_fn(|_| None);
        let mut try_layout = |indices: &'static [usize],
                              patches: &[&Patch]|
         -> Result<Option<LayoutScore>> {
            check_stop(ctx.stop)?;
            for p in patches {
                group.place(p);
            }
            let hf_bits = affected.as_mut().map(|cache| cache.hf_bits(&group, frozen));
            let bits = if let Some(hf) = hf_bits {
                if ctx.trace {
                    let full = group.hf_bits(frozen.entropy, frozen.prices, frozen.config);
                    if (full - hf).abs() > 1e-7 {
                        return Err(Error::InvalidInput(
                            "large-transform affected AC quote disagrees with the full group quote"
                                .into(),
                        ));
                    }
                    result.verified_hf_quotes += 1;
                }
                group.with_aux_bits_for(hf, frozen.entropy, site)
            } else {
                group.bits(frozen.entropy, frozen.prices, frozen.config)
            };
            let (losses, keep, net) = if let Some(judge) = &mut frame {
                let original_bits = verify_edits.then(|| judge.metric.loss().to_bits());
                let (pixels, raw) =
                    group.draw_candidate(patches, ctx, state, judge.memo.as_deref())?;
                result.memo_trials += usize::from(raw.is_some());
                let delta = bits - base_bits;
                let (losses, keep, net) = if judge.read_only {
                    let loss = judge.quote(pixels, &mut quote_scratch, ctx.stop)?;
                    result.regional_quotes += 1;
                    if verify_edits {
                        judge.install_quote(pixels, loss, ctx.stop)?;
                        judge.metric.restore(judge.checkpoint);
                    }
                    let (keep, net) = judge.compare(&base_loss, &[loss], delta);
                    let losses = if keep { vec![loss] } else { Vec::new() };
                    (losses, keep, net)
                } else {
                    judge.metric.apply(pixels, judge.checkpoint, ctx.stop)?;
                    let losses = judge.losses();
                    let (keep, net) = judge.compare(&base_loss, &losses, delta);
                    if frozen.search_payloads && keep && net > winning_net {
                        judge.metric.exchange(judge.checkpoint);
                        core::mem::swap(judge.checkpoint, &mut winning_checkpoint);
                        judge.checkpoint.clear();
                        winning_net = net;
                        winning_raw = raw;
                    } else {
                        judge.metric.restore(judge.checkpoint);
                    }
                    (losses, keep, net)
                };
                if original_bits.is_some_and(|prior| judge.metric.loss().to_bits() != prior) {
                    return Err(Error::InvalidInput(
                        "late-layout rollback changed the checkpointed SSIMULACRA2 score".into(),
                    ));
                }
                (losses, keep, net)
            } else {
                let losses = group.losses(ctx, state)?;
                let delta = 100.0 * (bits - base_bits) / frozen.frame_bits;
                let judge = group.judge.as_ref().expect("crop objective allocated");
                let (keep, net) = judge.objective.eval_crop_move(&base_loss, &losses, delta);
                (losses, keep, net)
            };
            result.pixels += crop_pixels;
            for p in patches {
                group.restore(p, state, xb);
            }
            Ok(keep.then_some(LayoutScore {
                indices,
                net,
                bits,
                hf_bits,
                losses,
            }))
        };
        for (i, &(dx, dy, raw)) in HALVES.iter().enumerate() {
            if !halves[i] {
                continue;
            }
            let (x, y) = (sx + dx, sy + dy);
            let incumbent = frozen.reuses(state, xb, x, y, raw);
            let full = if incumbent {
                Some(existing_patch(state, xb, x, y, raw))
            } else {
                make_patch(ctx, state, &mut field, frozen, (x, y), raw, None, None)?
            };
            if let Some(full) = full
                && let Some((patch, scored)) = choose_payload(full, frozen, incumbent, |p| {
                    try_layout([&[0][..], &[1], &[2], &[3]][i], &[p])
                })?
            {
                parts[i] = Some(patch);
                scored.nominate(&mut best);
            }
        }
        if best.is_none() && !incumbent_square {
            continue;
        }
        for (indices, [a, b]) in [(&[0, 1][..], [0, 1]), (&[2, 3], [2, 3])] {
            if let (Some(a), Some(b)) = (&parts[a], &parts[b])
                && let Some(scored) = try_layout(indices, &[a, b])?
            {
                scored.nominate(&mut best);
            }
        }
        let square = if incumbent_square {
            Some(existing_patch(state, xb, sx, sy, RAW_STRATEGY_DCT128X128))
        } else if sites::fits(site, 0, 0, RAW_STRATEGY_DCT128X128)
            && frozen.allows(state, site, xb, &mut price_scratch)
        {
            make_patch(
                ctx,
                state,
                &mut field,
                frozen,
                (sx, sy),
                RAW_STRATEGY_DCT128X128,
                None,
                None,
            )?
        } else {
            None
        };
        if let Some(full) = square
            && let Some((patch, scored)) =
                choose_payload(full, frozen, incumbent_square, |p| try_layout(&[4], &[p]))?
        {
            parts[4] = Some(patch);
            scored.nominate(&mut best);
        }
        let Some(best) = best else { continue };
        result.sites += 1;
        let mut selected = Vec::with_capacity(best.indices.len());
        for &i in best.indices {
            let p = parts[i].take().expect("selected layout was evaluated");
            let GroupRect { x, y, .. } = p.rect();
            if ctx.trace && (site.w < SITE || site.h < SITE) {
                eprintln!(
                    "adaptive_layout_edge x={x} y={y} site={}x{} strategy={}",
                    site.w, site.h, p.raw_strategy,
                );
            }
            result.incumbent_payloads +=
                usize::from(frozen.reuses(state, xb, x, y, p.raw_strategy));
            result.cfl_only += usize::from(matches!(p.payload, Payload::CflOnly));
            result.lf_only += usize::from(matches!(p.payload, Payload::LfOnly));
            result.near_lf += usize::from(matches!(p.payload, Payload::NearLf));
            group.place(&p);
            selected.push(p);
        }
        result.transforms += selected.len();
        let mut changed = None;
        if let Some(judge) = &mut frame {
            let raw = if frozen.search_payloads && !judge.read_only {
                debug_assert_eq!(winning_net, best.net);
                changed = Some(judge.metric.exchange(&mut winning_checkpoint));
                winning_checkpoint.clear();
                winning_raw
            } else {
                let patches = selected.iter().collect::<Vec<_>>();
                let (pixels, raw) =
                    group.draw_candidate(&patches, ctx, state, judge.memo.as_deref())?;
                result.memo_trials += usize::from(raw.is_some());
                changed = Some(pixels.rect);
                if judge.read_only {
                    judge.install_quote(pixels, best.losses[0], ctx.stop)?;
                } else {
                    judge.metric.apply(pixels, judge.checkpoint, ctx.stop)?;
                }
                judge.metric.keep(judge.checkpoint);
                raw
            };
            if let (Some(memo), Some(raw)) = (judge.memo.as_deref_mut(), raw) {
                memo.keep(raw);
            }
            *judge.bits += best.bits - base_bits;
            result.pixels += crop_pixels;
        }
        match &mut input {
            GroupFrame::Shared(_) => result.patches.extend(selected),
            GroupFrame::Editable(state) => {
                for patch in selected {
                    patch.apply(
                        state.ac_strategy,
                        state.quant_field,
                        state.transform_out,
                        xb,
                    );
                }
                if verify_edits && let Some(judge) = &frame {
                    let dirty = changed.expect("enabled checkpoint edit");
                    let actual = ctx.render_metric_frame(state)?;
                    let (count, bounds, max_diff) =
                        compare_pixels(ctx, &actual, judge.metric.pixels());
                    if count > 0 {
                        let geom = group.crop.geom;
                        eprintln!(
                            "checkpoint_edit site={sx},{sy} count={count} bounds={bounds:?} max={max_diff:.9} dirty={dirty:?} crop={:?} smooth={} epf={} gab={}",
                            (geom.cbx0, geom.cby0, geom.cbx1, geom.cby1),
                            state.params.dc_adaptive_smoothing(
                                ctx.encoder.resolved_improvements.dc_adaptive_smoothing
                            ),
                            state.params.epf_iters,
                            ctx.encoder.enable_gaborish,
                        );
                        return Err(Error::InvalidInput(
                            "checkpoint edit disagrees with the dense RGB reconstruction".into(),
                        ));
                    }
                }
            }
        }
        base_loss = best.losses;
        base_bits = best.bits;
        base_hf = best.hf_bits;
    }
    Ok(result)
}

fn mid_split_sites(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    frozen: &FrozenPrices<'_>,
    trial: MidTrial,
) -> Result<Vec<GroupRect>> {
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let rate_split = trial.is_rate_split();
    let mut ranked = RankedMoves::new(if rate_split {
        MAX_RATE_SPLITS
    } else {
        MAX_MID_SPLITS
    });
    let mut scratch = PriceScratch::new();
    let t = &*state.transform_out;
    for y in 0..yb {
        check_stop(ctx.stop)?;
        for x in 0..xb {
            if !state.ac_strategy.is_first(x, y) {
                continue;
            }
            let (w, h) = (
                state.ac_strategy.covered_blocks_x(x, y),
                state.ac_strategy.covered_blocks_y(x, y),
            );
            let eligible = if rate_split {
                w.max(h) == 8
                    && w % 4 == 0
                    && h % 4 == 0
                    && !frozen
                        .edge_isolation
                        .as_ref()
                        .is_some_and(|mask| mask.excludes(x, y, w, h))
                    && site_is_closed(state.ac_strategy, x, y, w, h)
                    && (!matches!(trial, MidTrial::RateSplit { retained: true })
                        || ctx.retained_layout.is_some_and(|layout| {
                            layout
                                .get(x, y, state.ac_strategy.raw_strategy(x, y))
                                .is_some()
                        }))
            } else {
                matches!(w.max(h), 4 | 8)
            };
            if !eligible || t.raw_nzeros.iter().all(|p| p[y][x] == 0) {
                continue;
            }
            let bits = measure_single_transform_ac_bits(
                &t.quant_ac,
                &t.nzeros,
                &t.raw_nzeros,
                state.ac_strategy,
                state.quant_field,
                x,
                y,
                xb,
                &frozen.entropy.bcm,
                frozen.entropy.custom_orders.as_deref(),
                frozen.entropy.used_orders,
                frozen.prices,
                0,
                &mut scratch.tokens,
                &mut scratch.coefficients,
            );
            ranked.push(bits as f32, GroupRect { x, y, w, h });
        }
    }
    Ok(ranked.into_rank_order().collect())
}

#[allow(clippy::too_many_arguments)]
fn split_patches(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    frozen: &FrozenPrices<'_>,
    field: &mut [u8],
    GroupRect { x, y, w, h }: GroupRect,
    children: &AcStrategyMap,
    qf: impl Fn(usize, usize) -> u8,
    source_cache: Option<&FrameDctCache>,
) -> Result<Option<Vec<Patch>>> {
    let mut patches = Vec::new();
    for by in y..y + h {
        check_stop(ctx.stop)?;
        for bx in x..x + w {
            if children.is_first(bx, by) {
                let Some(patch) = make_patch(
                    ctx,
                    state,
                    field,
                    frozen,
                    (bx, by),
                    children.raw_strategy(bx, by),
                    Some(qf(bx, by)),
                    source_cache,
                )?
                else {
                    return Ok(None);
                };
                patches.push(patch);
            }
        }
    }
    Ok(Some(patches))
}

struct PricedSplit {
    bits: f64,
    patches: Vec<Patch>,
}

#[derive(Default)]
struct RateSplitStats {
    quotes: usize,
    mixed_quantizers: usize,
    bracketed: usize,
    verified_quotes: usize,
    max_quote_error: f64,
}

#[allow(clippy::too_many_arguments)]
fn quote_rate_splits(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    frozen: &FrozenPrices<'_>,
    field: &mut [u8],
    group: &mut GroupTrial,
    original: &Patch,
    base_bits: f64,
    stats: &mut RateSplitStats,
    retained: Option<&Cover>,
    initial_hf: Option<f64>,
) -> Result<Vec<PricedSplit>> {
    let site = original.rect();
    let GroupRect { x, y, w, h } = site;
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let mut candidates = Vec::with_capacity(4);
    let mut affected = initial_hf.map(|hf| AffectedRate::new(group, frozen, site, hf));
    for (side, raw) in [(4, RAW_STRATEGY_DCT32X32), (2, RAW_STRATEGY_DCT16X16)] {
        let mut children = AcStrategyMap::new_dct8_tile(xb, yb, x, y, w, h);
        if let Some(cover) = retained {
            for child in cover.children() {
                children.set(
                    x + usize::from(child.x),
                    y + usize::from(child.y),
                    child.strategy,
                );
            }
        } else {
            for by in (y..y + h).step_by(side) {
                for bx in (x..x + w).step_by(side) {
                    children.set(bx, by, raw);
                }
            }
        }
        let cache = FrameDctCache::prepare_region(
            [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b],
            ctx.padded_width,
            (x, y),
            (w, h),
            &children,
            ctx.encoder.source_dct(),
            ctx.encoder.budget.as_ref(),
            ctx.stop,
        )?;
        let mut bracket = RateBracket::new(base_bits, original.qf);
        let mut under: Option<PricedSplit> = None;
        let mut over: Option<PricedSplit> = None;
        for _ in 0..MAX_SPLIT_QUOTES {
            let Some(qf) = bracket.next() else { break };
            let mut targets = [qf; 64];
            if let Some(cover) = retained {
                for &child in cover.children() {
                    targets[usize::from(child.y) * w + usize::from(child.x)] =
                        cover.scaled_qf(child, qf);
                }
            }
            let Some(patches) = split_patches(
                ctx,
                state,
                frozen,
                field,
                site,
                &children,
                |bx, by| targets[(by - y) * w + bx - x],
                Some(&cache),
            )?
            else {
                break;
            };
            for patch in &patches {
                group.place(patch);
            }
            let bits = if let Some(affected) = &mut affected {
                let quoted = affected.bits(group, frozen);
                if ctx.trace {
                    let full = group.bits(frozen.entropy, frozen.prices, frozen.config);
                    let difference = (full - quoted).abs();
                    if difference > 1e-7 {
                        return Err(Error::InvalidInput(
                            "affected AC-token quote disagrees with a full group retokenization"
                                .into(),
                        ));
                    }
                    stats.verified_quotes += 1;
                    stats.max_quote_error = stats.max_quote_error.max(difference);
                }
                quoted
            } else {
                group.bits(frozen.entropy, frozen.prices, frozen.config)
            };
            group.restore(original, state, xb);
            bracket.observe(qf, bits);
            stats.quotes += 1;
            if ctx.trace
                && let Some(first) = patches.first()
                && patches[1..].iter().any(|patch| patch.qf != first.qf)
            {
                stats.mixed_quantizers += 1;
            }
            let entry = if bits <= base_bits {
                &mut under
            } else {
                &mut over
            };
            if entry
                .as_ref()
                .is_none_or(|p| (bits - base_bits).abs() < (p.bits - base_bits).abs())
            {
                *entry = Some(PricedSplit { bits, patches });
            }
        }
        stats.bracketed += usize::from(under.is_some() && over.is_some());
        candidates.extend(under.into_iter().chain(over));
        if retained.is_some() {
            break;
        }
    }
    Ok(candidates)
}

fn search_mid(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    frozen: &FrozenPrices<'_>,
    judge: &mut FrameJudge<'_, '_>,
    trial: MidTrial,
    incumbent_name: Option<&'static str>,
    incumbent: &mut Option<Candidate>,
) -> Result<usize> {
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let columns = xb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let sites = mid_split_sites(ctx, state, frozen, trial)?;
    let mut field = state.quant_field.clone();
    let start = *judge.bits;
    let mut attempted = 0;
    let mut accepted = 0;
    let mut cheaper = 0;
    let mut lower_loss = 0;
    let mut max_net = f64::NEG_INFINITY;
    let mut rate_split = RateSplitStats::default();
    let mut winning = Checkpoint::default();
    for GroupRect { x, y, w, h } in sites {
        check_stop(ctx.stop)?;
        if !ctx.budget.can_afford_full_evals(2) {
            break;
        }
        let raw = state.ac_strategy.raw_strategy(x, y);
        let (children, cache) = match trial {
            MidTrial::Split => {
                let mut children = AcStrategyMap::new_dct8_tile(xb, yb, x, y, w, h);
                children.set(x, y, raw);
                if !children.split_one_level(x, y) {
                    continue;
                }
                (Some(children), None)
            }
            MidTrial::Coarsen => {
                let cache = FrameDctCache::prepare_region(
                    [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b],
                    ctx.padded_width,
                    (x, y),
                    (w, h),
                    state.ac_strategy,
                    ctx.encoder.source_dct(),
                    ctx.encoder.budget.as_ref(),
                    ctx.stop,
                )?;
                (None, Some(cache))
            }
            MidTrial::RateSplit { .. } => (None, None),
        };
        let group_id = (y / GROUP_DIM_IN_BLOCKS) * columns + x / GROUP_DIM_IN_BLOCKS;
        let rect = GroupRect::at(group_id, columns, (xb, yb));
        let geom = edit_crop(ctx, state, (x, y), (x + w, y + h));
        let _working = MemoryBudget::reserve_opt(
            ctx.encoder.budget.as_ref(),
            (geom.bw() * geom.bh() * DCT_BLOCK_SIZE) as u64 * 160,
        )?;
        let mut group = GroupTrial::new(ctx, state, None, rect, geom);
        let original = existing_patch(state, xb, x, y, raw);
        let initial_hf = frozen
            .affected_rate
            .then(|| group.hf_bits(frozen.entropy, frozen.prices, frozen.config));
        let base_bits = initial_hf.map_or_else(
            || group.bits(frozen.entropy, frozen.prices, frozen.config),
            |hf| group.with_aux_bits(hf, frozen.entropy),
        );
        let base_loss = judge.losses();
        let stock = u16::from(original.qf);
        let three_quarters = (stock * 3 / 4).max(1) as u8;
        let half = (stock / 2).max(1) as u8;
        let third = (stock / 3).max(1) as u8;
        let choices = match trial {
            MidTrial::Split => [
                Some(original.qf),
                (three_quarters < original.qf).then_some(three_quarters),
                None,
            ],
            MidTrial::Coarsen => [
                (three_quarters < original.qf).then_some(three_quarters),
                (half < three_quarters).then_some(half),
                (third < half).then_some(third),
            ],
            MidTrial::RateSplit { .. } => [None; 3],
        };
        let mut proposals = Vec::new();
        if let MidTrial::RateSplit { retained } = trial {
            let cover = if retained {
                let Some(cover) = ctx.retained_layout.and_then(|plan| plan.get(x, y, raw)) else {
                    continue;
                };
                Some(cover)
            } else {
                None
            };
            proposals.extend(
                quote_rate_splits(
                    ctx,
                    state,
                    frozen,
                    &mut field,
                    &mut group,
                    &original,
                    base_bits,
                    &mut rate_split,
                    cover,
                    initial_hf,
                )?
                .into_iter()
                .map(|p| (Some(p.bits), p.patches)),
            );
        }
        let mut best = None;
        for qf in choices.into_iter().flatten() {
            let patches = if let Some(children) = &children {
                let Some(patches) = split_patches(
                    ctx,
                    state,
                    frozen,
                    &mut field,
                    original.rect(),
                    children,
                    |_, _| qf,
                    None,
                )?
                else {
                    continue;
                };
                patches
            } else {
                let mut patch = existing_patch(state, xb, x, y, raw);
                patch.qf = qf;
                apply_patch_trellis(
                    ctx,
                    state,
                    state.ac_strategy,
                    frozen,
                    &mut patch,
                    cache.as_ref(),
                );
                vec![patch]
            };
            proposals.push((None, patches));
        }
        for (quoted_bits, patches) in proposals {
            for patch in &patches {
                group.place(patch);
            }
            let bits = quoted_bits
                .unwrap_or_else(|| group.bits(frozen.entropy, frozen.prices, frozen.config));
            let refs = patches.iter().collect::<Vec<_>>();
            let (pixels, pending) =
                group.draw_candidate(&refs, ctx, state, judge.memo.as_deref())?;
            judge.metric.apply(pixels, judge.checkpoint, ctx.stop)?;
            let rate = 100.0 * ((bits - base_bits) / *judge.bits).ln_1p();
            let new_loss = judge.losses();
            let (keep, net) = judge.objective.eval_move(&base_loss, &new_loss, rate);
            if ctx.trace {
                cheaper += usize::from(bits < base_bits);
                lower_loss += usize::from(new_loss[0] < base_loss[0]);
                max_net = max_net.max(net);
            }
            if keep && net > 0.0 && best.as_ref().is_none_or(|(leader, _, _, _)| net > *leader) {
                judge.metric.exchange(judge.checkpoint);
                core::mem::swap(judge.checkpoint, &mut winning);
                judge.checkpoint.clear();
                best = Some((net, bits, patches, pending));
            } else {
                judge.metric.restore(judge.checkpoint);
            }
            group.restore(&original, state, xb);
            attempted += 1;
            ctx.budget.record_crop_eval(geom.pw * geom.ph, None);
        }
        if let Some((_, bits, patches, pending)) = best {
            if accepted == 0
                && let Some(name) = incumbent_name
            {
                let baseline = clone_levels(ctx, state.transform_out)?;
                *incumbent = Some(late_candidate(
                    ctx,
                    state,
                    name,
                    baseline,
                    clone_acs(state.ac_strategy, xb, yb),
                    state.quant_field.clone(),
                ));
            }
            judge.metric.exchange(&mut winning);
            winning.clear();
            if let (Some(memo), Some(raw)) = (judge.memo.as_deref_mut(), pending) {
                memo.keep(raw);
            }
            for patch in patches {
                patch.apply(
                    state.ac_strategy,
                    state.quant_field,
                    state.transform_out,
                    xb,
                );
            }
            *judge.bits = (*judge.bits + bits - base_bits).max(1.0);
            accepted += 1;
        }
    }
    if ctx.trace {
        if trial.is_rate_split() {
            eprintln!(
                "late_layout_rate_split quotes={} bracketed_partitions={} mixed_quantizer_quotes={}",
                rate_split.quotes, rate_split.bracketed, rate_split.mixed_quantizers,
            );
            if frozen.affected_rate {
                eprintln!(
                    "late_layout_affected_rate verified_quotes={} max_cost_error={:.12}",
                    rate_split.verified_quotes, rate_split.max_quote_error,
                );
            }
        }
        eprintln!(
            "late_layout_mid mode={} attempts={attempted} cheaper={cheaper} lower_loss={lower_loss} best_net={max_net:.6} accepted={accepted} local_bits={start:.2}->{:.2}",
            trial.name(),
            *judge.bits,
        );
    }
    Ok(accepted)
}

pub(super) fn propose(
    trial: Trial,
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
) -> Result<Vec<Candidate>> {
    propose_with_seed(trial, ctx, state, objective, None)
}

pub(super) struct FrameSeed<'a> {
    pub(super) reference: &'a Ssim2Ref,
    pub(super) metric: FrameSsim2<'a>,
    pub(super) memo: Option<ReconstructionMemo>,
}

pub(super) fn propose_with_seed(
    trial: Trial,
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    seed: Option<FrameSeed<'_>>,
) -> Result<Vec<Candidate>> {
    if !objective.has_valid_slope() || !ctx.budget.can_afford_full_evals(2) {
        return Ok(Vec::new());
    }
    match screen(trial, ctx, state, objective, seed) {
        Err(Error::AllocationLimit { .. }) => Ok(Vec::new()),
        result => result,
    }
}

struct IncumbentPrices {
    entropy: EntropyCache,
    prices: AnsCostTable,
    config: ProgressivePassConfig,
    frame_bits: f64,
    columns: usize,
    groups: usize,
}

fn freeze_incumbent(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
) -> Result<IncumbentPrices> {
    let entropy = state.take_entropy(ctx)?;
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let columns = xb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let groups = columns * yb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let config = ProgressivePassConfig::from_mode(ProgressiveMode::Single);
    let tokens = crate::parallel::parallel_map(groups, |g| {
        frame_tokens(
            g,
            columns,
            state,
            state.transform_out,
            (&entropy).into(),
            &config,
            (xb, yb),
        )
    });
    let slices = tokens.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let code = fit_code(ctx, (&entropy).into(), &slices);
    let hf = coded_bits(&code, slices.into_iter(), ctx.stop)?;
    let prices = AnsCostTable::from_ans(&code);
    drop(code);
    drop(tokens);
    let bits = hf as f64
        + entropy
            .dc_emp
            .total_bits_ma_calibrated(&state.transform_out.quant_dc, xb, yb)
        + estimate_ac_meta_bits(state.ac_strategy, state.quant_field, xb, yb)
        + estimate_cfl_bits(state.cfl_map);
    Ok(IncumbentPrices {
        entropy,
        prices,
        config,
        frame_bits: bits,
        columns,
        groups,
    })
}

pub(super) fn apply_adaptive_trials(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    trials: &[TileTrial],
) -> Result<bool> {
    if trials.is_empty() || !ctx.ssim2_global_lambda.is_finite() || ctx.ssim2_global_lambda <= 0.0 {
        return Ok(false);
    }
    let Some(reference) = ctx.ssim2_ref.take() else {
        return Ok(false);
    };
    let result = if reference.psy_cfg.is_frame_active() {
        Ok(false)
    } else {
        apply_adaptive_with_reference(ctx, state, trials, &reference, None, None, false)
    };
    ctx.ssim2_ref = Some(reference);
    result
}

pub(super) fn apply_adaptive_with_reference<'a>(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    trials: &[TileTrial],
    reference: &'a Ssim2Ref,
    measured: Option<(&mut IqaObjective, super::spatial_qf::AdaptiveExchange)>,
    seed: Option<(FrameSsim2<'a>, Option<ReconstructionMemo>)>,
    try_large: bool,
) -> Result<bool> {
    let IncumbentPrices {
        entropy,
        prices,
        config,
        frame_bits,
        columns,
        groups,
    } = freeze_incumbent(ctx, state)?;
    let frozen = FrozenPrices {
        entropy: &entropy,
        prices: &prices,
        config: &config,
        frame_bits: frame_bits.max(1.0),
        trellis: None,
        search_payloads: false,
        search_band: false,
        reuse_initial: true,
        halve_sites: false,
        rectangular_edges: adaptive_rectangular_edges(ctx),
        mid_trial: None,
        affected_rate: false,
        edge_isolation: None,
    };
    let restart = std::env::var_os("IMAZEN_JXLRDO_ADAPTIVE_LAYOUT_SEED")
        .is_some_and(|arm| arm == "restart-v1");
    let verify = ctx.trace && std::env::var_os("IMAZEN_JXLRDO_CHECKPOINT_VERIFY_EDITS").is_some();
    let (mut metric, mut memo) = if let Some(seed) = seed.filter(|_| !restart) {
        if ctx.trace {
            eprintln!(
                "adaptive_layout_seed source=spatial-qf reuse_metric=true reuse_reconstruction={}",
                seed.1.is_some()
            );
        }
        seed
    } else {
        let has_patches = ctx.patches_data.is_some();
        let (memo, rendered) = ReconstructionMemo::start_with_default(ctx, state, has_patches)?;
        if has_patches && memo.is_none() {
            state.put_entropy(entropy);
            return Ok(false);
        }
        let plane = Region {
            pixels: rendered.each_ref().map(Vec::as_slice),
            stride: ctx.padded_width,
            rect: PixelRect::full(ctx.width, ctx.height),
        };
        (
            FrameSsim2::new(reference, plane, ctx.encoder.budget.as_ref(), ctx.stop)?,
            memo,
        )
    };
    let mut field = state.quant_field.clone();
    let mut checkpoint = Checkpoint::default();
    let mut tested = 0;
    let mut accepted = 0;
    let mut rebuilt = 0;
    let mut verified_rate_quotes = 0;
    let mut hf_by_group = vec![None; groups];
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let mut live_bits = frozen.frame_bits;
    let mut placed_large = 0;
    let mut candidate_large = 0;
    let mut verified_large_quotes = 0;
    let read_only = measured.is_some()
        && match std::env::var_os("IMAZEN_JXLRDO_ADAPTIVE_LAYOUT_SCORE").as_deref() {
            Some(arm) => arm == "read-only-v1",
            None => {
                adaptive_large_layout(ctx) && !super::spatial_qf::adaptive_source_order(ctx.encoder)
            }
        };
    let measured_score = measured.as_ref().map(|(_, exchange)| *exchange);
    if let Some((objective, exchange)) = measured
        && try_large
        && ctx.constraints.allow_dct128
    {
        for id in 0..groups {
            if ctx.budget.is_exhausted() {
                break;
            }
            let rect = GroupRect::at(id, columns, (xb, yb));
            let judge = FrameJudge {
                metric: &mut metric,
                objective,
                bits: &mut live_bits,
                checkpoint: &mut checkpoint,
                memo: memo.as_mut(),
                read_only,
                adaptive_score: Some(exchange),
            };
            let result = search_group(
                ctx,
                GroupFrame::Editable(state),
                None,
                &frozen,
                rect,
                Some(judge),
            )?;
            if result.pixels != 0 {
                ctx.budget.record_crop_eval(result.pixels, None);
            }
            placed_large += result.sites;
            candidate_large += result.eligible_sites;
            verified_large_quotes += result.verified_hf_quotes;
        }
    }
    if verify {
        super::spatial_qf::verify_frame(ctx, state, metric.pixels())?;
    }
    let edge = GROUP_DIM_IN_BLOCKS;
    let mut regional_scores = ScoreScratch::default();
    for trial in trials {
        check_stop(ctx.stop)?;
        if ctx.budget.is_exhausted() {
            break;
        }
        let (x, y) = trial.origin;
        let (w, h) = trial.shape;
        if !site_is_closed(state.ac_strategy, x, y, w, h) {
            continue;
        }
        let owners = trial.owners().filter(|&(x, y, raw)| {
            !state.ac_strategy.is_first(x, y) || state.ac_strategy.raw_strategy(x, y) != raw
        });
        let mut patches = Vec::new();
        for (px, py, raw) in owners {
            let Some(patch) =
                make_patch(ctx, state, &mut field, &frozen, (px, py), raw, None, None)?
            else {
                patches.clear();
                break;
            };
            patches.push(patch);
        }
        if patches.is_empty() {
            continue;
        }
        let id = (y / edge) * columns + x / edge;
        let coding_group = GroupRect::at(id, columns, (xb, yb));
        let geom = edit_crop(ctx, state, (x, y), (x + w, y + h));
        let pixels = geom.pw * geom.ph;
        let mut group = GroupTrial::new(ctx, state, None, coding_group, geom);
        let measure = |metric: &FrameSsim2<'_>| {
            measured_score.map_or_else(|| metric.loss(), |exchange| exchange.loss.measure(metric))
        };
        let before = measure(&metric);
        let extent = GroupRect { x, y, w, h };
        let initial_hf =
            *hf_by_group[id].get_or_insert_with(|| group.hf_bits(&entropy, &prices, &config));
        let mut affected = AffectedRate::new(&group, &frozen, extent, initial_hf);
        let bits = group.with_aux_bits_for(initial_hf, &entropy, extent);
        for patch in &patches {
            group.place(patch);
        }
        rebuilt += patches.len();
        let next_hf = affected.hf_bits(&group, &frozen);
        if ctx.trace {
            let full = group.hf_bits(&entropy, &prices, &config);
            if (full - next_hf).abs() > 1e-7 {
                return Err(Error::InvalidInput(
                    "retile affected AC quote disagrees with the full group quote".into(),
                ));
            }
            verified_rate_quotes += 1;
        }
        let after_bits = group.with_aux_bits_for(next_hf, &entropy, extent);
        let refs = patches.iter().collect::<Vec<_>>();
        let (region, memo_delta) = group.draw_candidate(&refs, ctx, state, memo.as_ref())?;
        let quote = if read_only {
            let exchange = measured_score.expect("measured read-only score");
            let value = exchange
                .loss
                .map_weighted_sum(metric.score_region_weighted_sum(
                    region,
                    &mut regional_scores,
                    ctx.stop,
                )?);
            if ctx.trace {
                let base = before.to_bits();
                metric.apply_quoted_score(region, value, &mut checkpoint, ctx.stop, measure)?;
                metric.restore(&mut checkpoint);
                if measure(&metric).to_bits() != base {
                    return Err(Error::InvalidInput(
                        "retile read-only quote changed the incumbent checkpoint".into(),
                    ));
                }
            }
            Some(value)
        } else {
            metric.apply(region, &mut checkpoint, ctx.stop)?;
            None
        };
        let after = quote.unwrap_or_else(|| measure(&metric));
        let (keep, net) = if let Some(exchange) = measured_score {
            if matches!(exchange.loss, super::spatial_qf::AdaptiveLoss::Deficit) {
                exchange.compare(before, after, live_bits, after_bits - bits)
            } else {
                let log_rate = 100.0 * ((after_bits - bits) / live_bits).ln_1p();
                let net = before - after - f64::from(exchange.slope) * log_rate - 1e-7;
                (net > 0.0, net)
            }
        } else {
            let net = before - after - 0.5 * ctx.ssim2_global_lambda * (after_bits - bits);
            (net > 0.0, net)
        };
        if keep {
            if let Some(loss) = quote {
                metric.apply_quoted_score(region, loss, &mut checkpoint, ctx.stop, measure)?;
            }
            if let (Some(memo), Some(delta)) = (&mut memo, memo_delta) {
                memo.keep(delta);
            }
            for patch in patches {
                patch.apply(
                    state.ac_strategy,
                    state.quant_field,
                    state.transform_out,
                    xb,
                );
            }
            checkpoint.clear();
            hf_by_group[id] = Some(next_hf);
            live_bits += after_bits - bits;
            accepted += 1;
            if verify {
                eprintln!("adaptive_retile_keep x={x} y={y} w={w} h={h} score={net:.9}");
            }
        } else if !read_only {
            metric.restore(&mut checkpoint);
        }
        tested += 1;
        ctx.budget.record_crop_eval(pixels, None);
    }
    if verify {
        super::spatial_qf::verify_frame(ctx, state, metric.pixels())?;
    }
    if accepted + placed_large == 0 {
        state.put_entropy(entropy);
    } else {
        state.invalidate_entropy();
    }
    if ctx.trace {
        eprintln!(
            "adaptive_retile proposed={} tested={tested} accepted={accepted} changed_owner_quotes={rebuilt} verified_rate_quotes={verified_rate_quotes} large_sites={candidate_large} large_accepted={placed_large} large_verified_quotes={verified_large_quotes} read_only={read_only}",
            trials.len()
        );
    }
    Ok(accepted + placed_large != 0)
}

fn screen(
    trial: Trial,
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    seed: Option<FrameSeed<'_>>,
) -> Result<Vec<Candidate>> {
    // Retained edits outlive the per-worker crop scratch. Each covered block
    // appears in at most one retained patch, including the members of a pair.
    let _retained =
        MemoryBudget::reserve_opt(ctx.encoder.budget.as_ref(), ctx.padded_n as u64 * 16)?;
    let IncumbentPrices {
        entropy,
        prices,
        config,
        frame_bits: bits,
        columns,
        groups,
    } = freeze_incumbent(ctx, state)?;
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let frozen = FrozenPrices {
        entropy: &entropy,
        prices: &prices,
        config: &config,
        frame_bits: bits.max(1.0),
        trellis: matches!(
            trial,
            Trial::FrameCheckpointTrellis
                | Trial::FrameCheckpointPayload
                | Trial::FrameCheckpointBand
                | Trial::FrameRetainBand
                | Trial::FrameRetainSplit
                | Trial::FrameRetainCoarse
                | Trial::FrameRateSplit
                | Trial::FrameRetainedRateSplit
        )
        .then(|| {
            let mut knobs = ctx.knobs;
            knobs.trellis_lambda = default_rate_lambda(ctx);
            knobs
        }),
        search_payloads: matches!(
            trial,
            Trial::FrameCheckpointPayload
                | Trial::FrameCheckpointBand
                | Trial::FrameRetainBand
                | Trial::FrameRetainSplit
                | Trial::FrameRetainCoarse
        ),
        search_band: matches!(
            trial,
            Trial::FrameCheckpointBand
                | Trial::FrameRetainBand
                | Trial::FrameRetainSplit
                | Trial::FrameRetainCoarse
        ),
        reuse_initial: trial.keeps_initial_128(),
        halve_sites: trial == Trial::FrameRetainBand
            && std::env::var_os("IMAZEN_JXLRDO_LATE_SITES").is_some_and(|s| s == "deficit-half-v1"),
        rectangular_edges: false,
        mid_trial: match trial {
            Trial::FrameRetainSplit => Some(MidTrial::Split),
            Trial::FrameRetainCoarse => Some(MidTrial::Coarsen),
            Trial::FrameRateSplit => Some(MidTrial::RateSplit { retained: false }),
            Trial::FrameRetainedRateSplit => Some(MidTrial::RateSplit { retained: true }),
            _ => None,
        },
        affected_rate: matches!(trial, Trial::FrameRateSplit | Trial::FrameRetainedRateSplit)
            && std::env::var_os("IMAZEN_JXLRDO_LATE_RATE").is_some_and(|arm| arm == "affected-v1"),
        edge_isolation: EdgeIsolation::from_env(
            ctx.encoder.effort >= 12
                && !ctx.encoder.profile.dct_pass_order_libjxl
                && std::env::var_os("IMAZEN_JXLRDO_LAYOUT").is_some_and(|arm| {
                    arm == "hierarchical-v1" || arm == "hierarchical-uncached-v1"
                }),
            ctx.linear_rgb,
            ctx.width,
            ctx.height,
        ),
    };
    if trial.uses_frame_checkpoint() {
        let candidate = if let Some(seed) = seed {
            screen_frame_with_reference(
                ctx,
                state,
                objective,
                &frozen,
                columns,
                groups,
                seed.reference,
                Some((seed.metric, seed.memo)),
            )
        } else {
            screen_frame(ctx, state, objective, &frozen, columns, groups)
        };
        state.put_entropy(entropy);
        return candidate;
    }
    let workers = objective
        .memory_budget
        .effective_crop_parallelism(32 * 1024 * 1024, crate::parallel::effective_threads())
        .max(1);
    let mut patches = Vec::new();
    let mut sites = 0;
    for batch in (0..groups).step_by(workers) {
        check_stop(ctx.stop)?;
        if !ctx.budget.can_afford_full_evals(2) {
            break;
        }
        let results = crate::parallel::parallel_map(workers.min(groups - batch), |i| {
            search_group(
                ctx,
                GroupFrame::Shared(state),
                Some(objective),
                &frozen,
                GroupRect::at(i + batch, columns, (xb, yb)),
                None,
            )
        });
        for result in results {
            let mut group = result?;
            if group.pixels != 0 {
                ctx.budget.record_crop_eval(group.pixels, None);
            }
            sites += group.sites;
            patches.append(&mut group.patches);
        }
    }
    state.put_entropy(entropy);
    if ctx.trace {
        eprintln!(
            "late_layout groups={groups} accepted_sites={sites} new_transforms={}",
            patches.len()
        );
    }
    if patches.is_empty() || !ctx.budget.can_afford_full_evals(2) {
        return Ok(Vec::new());
    }
    let mut layout = clone_acs(state.ac_strategy, xb, yb);
    let mut qf = state.quant_field.clone();
    let mut transform = clone_levels(ctx, state.transform_out)?;
    for patch in patches {
        patch.apply(&mut layout, &mut qf, &mut transform, xb);
    }
    let cost = ctx.estimate_decode_cost(state.params, &layout, state.epf_sharpness.is_some());
    Ok(vec![Candidate {
        stage: "late_layout",
        name: "dct128",
        params: state.params.clone(),
        transform,
        layout: Some((layout, qf)),
        decode_cost: Some((state.cur_decode_cost, cost)),
    }])
}

fn clone_levels(ctx: &Mode2Context<'_>, prior: &TransformOutput) -> Result<TransformOutput> {
    prior.copy_for_trial(ctx.encoder.budget.as_ref())
}

fn late_candidate(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    name: &'static str,
    transform: TransformOutput,
    layout: AcStrategyMap,
    qf: Vec<u8>,
) -> Candidate {
    let cost = ctx.estimate_decode_cost(state.params, &layout, state.epf_sharpness.is_some());
    Candidate {
        stage: "late_layout",
        name,
        params: state.params.clone(),
        transform,
        layout: Some((layout, qf)),
        decode_cost: Some((state.cur_decode_cost, cost)),
    }
}

fn screen_frame(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    frozen: &FrozenPrices<'_>,
    columns: usize,
    groups: usize,
) -> Result<Vec<Candidate>> {
    let Some(reference) = ctx.ssim2_ref.take() else {
        return Ok(Vec::new());
    };
    let result = if reference.psy_cfg.is_frame_active() {
        if ctx.trace {
            eprintln!("late_layout checkpoint_declined=active_psy");
        }
        Ok(Vec::new())
    } else {
        screen_frame_with_reference(
            ctx, state, objective, frozen, columns, groups, &reference, None,
        )
    };
    ctx.ssim2_ref = Some(reference);
    result
}

#[allow(clippy::too_many_arguments)]
fn screen_frame_with_reference<'a>(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    frozen: &FrozenPrices<'_>,
    columns: usize,
    groups: usize,
    reference: &'a Ssim2Ref,
    seed: Option<(FrameSsim2<'a>, Option<ReconstructionMemo>)>,
) -> Result<Vec<Candidate>> {
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let only_rate_split = frozen.mid_trial.is_some_and(MidTrial::is_rate_split);
    if only_rate_split && !ctx.can_score_ssim2_region(objective, reference) {
        return Ok(Vec::new());
    }
    let seeded = seed.is_some();
    let (mut metric, mut memo) = if let Some(seed) = seed {
        seed
    } else {
        let (memo, rendered) = ReconstructionMemo::start(ctx, state)?;
        let plane = Region {
            pixels: rendered.each_ref().map(Vec::as_slice),
            stride: ctx.padded_width,
            rect: PixelRect::full(ctx.width, ctx.height),
        };
        (
            FrameSsim2::new(reference, plane, ctx.encoder.budget.as_ref(), ctx.stop)?,
            memo,
        )
    };
    if ctx.trace && seeded {
        eprintln!(
            "late_layout seed=spatial-qf reuse_metric=true reuse_reconstruction={}",
            memo.is_some()
        );
    }
    let before = metric.loss();
    let dense_loss = |rgb: [&[f32]; 3], stride: usize| {
        let mut scratch = Ssim2Scratch::new(reference.width, reference.height);
        let (dense, _) = reference.compare_and_block_grad(
            rgb[0],
            rgb[1],
            rgb[2],
            stride,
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
        100.0 - dense
    };
    let dense_before = ctx.trace.then(|| {
        let seed = metric.pixels();
        dense_loss(seed.pixels, seed.stride)
    });
    let mut checkpoint = Checkpoint::default();
    let read_only = ctx.can_score_ssim2_region(objective, reference)
        && std::env::var_os("IMAZEN_JXLRDO_LATE_SCORE").is_some_and(|arm| arm == "read-only-v1");
    let mut transform = clone_levels(ctx, state.transform_out)?;
    let mut layout = clone_acs(state.ac_strategy, xb, yb);
    let mut qf = state.quant_field.clone();
    core::mem::swap(&mut transform, state.transform_out);
    core::mem::swap(&mut layout, state.ac_strategy);
    core::mem::swap(&mut qf, state.quant_field);
    let incumbent_name = if seeded {
        "spatial-qf-layout"
    } else if frozen.search_band {
        "frame-checkpoint-band"
    } else if frozen.search_payloads {
        "frame-checkpoint-payload"
    } else if frozen.trellis.is_some() {
        "frame-checkpoint-trellis"
    } else {
        "frame-checkpoint"
    };
    let mut incumbent = None;
    let result = (|| {
        let mut sites = 0;
        let mut transforms = 0;
        let mut cfl_only = 0;
        let mut lf_only = 0;
        let mut near_lf = 0;
        let mut memo_trials = 0;
        let mut incumbent_payloads = 0;
        let mut regional_quotes = 0;
        let mut eligible_sites = 0;
        let mut skipped_sites = 0;
        let mut bits = frozen.frame_bits;
        let ordinary_groups = if only_rate_split { 0 } else { groups };
        for index in 0..ordinary_groups {
            check_stop(ctx.stop)?;
            if !ctx.budget.can_afford_full_evals(2) {
                break;
            }
            let rect = GroupRect::at(index, columns, (xb, yb));
            let judge = FrameJudge {
                metric: &mut metric,
                objective,
                bits: &mut bits,
                checkpoint: &mut checkpoint,
                memo: memo.as_mut(),
                read_only,
                adaptive_score: None,
            };
            let result = search_group(
                ctx,
                GroupFrame::Editable(state),
                None,
                frozen,
                rect,
                Some(judge),
            )?;
            if result.pixels > 0 {
                ctx.budget.record_crop_eval(result.pixels, None);
            }
            sites += result.sites;
            transforms += result.transforms;
            cfl_only += result.cfl_only;
            lf_only += result.lf_only;
            near_lf += result.near_lf;
            memo_trials += result.memo_trials;
            incumbent_payloads += result.incumbent_payloads;
            regional_quotes += result.regional_quotes;
            eligible_sites += result.eligible_sites;
            skipped_sites += result.skipped_sites;
        }
        let ordinary = transforms != 0 && ctx.budget.can_afford_full_evals(2);
        let advanced_name = if let Some(trial) = frozen.mid_trial {
            let result = search_mid(
                ctx,
                state,
                frozen,
                &mut FrameJudge {
                    metric: &mut metric,
                    objective,
                    bits: &mut bits,
                    checkpoint: &mut checkpoint,
                    memo: memo.as_mut(),
                    read_only: false,
                    adaptive_score: None,
                },
                trial,
                ordinary.then_some(incumbent_name),
                &mut incumbent,
            );
            match result {
                Ok(changes) if changes != 0 => {
                    transforms += changes;
                    ctx.budget.can_afford_full_evals(2).then_some(trial.name())
                }
                Ok(_) | Err(Error::AllocationLimit { .. }) => None,
                Err(err) => return Err(err),
            }
        } else {
            None
        };
        if ctx.trace {
            eprintln!("late_layout site_budget eligible={eligible_sites} skipped={skipped_sites}");
            eprintln!(
                "late_layout regional_score={read_only} regional_quotes={regional_quotes} cross_checked={}",
                read_only && std::env::var_os("IMAZEN_JXLRDO_CHECKPOINT_VERIFY_EDITS").is_some()
            );
            if frozen.reuse_initial {
                eprintln!("late_layout retained_payload_edits={incumbent_payloads}");
            }
            if memo_trials != 0 {
                eprintln!("reconstruction_memo late_layout verified_trials={memo_trials}");
            }
            if frozen.search_payloads {
                eprintln!("late_layout_payload cfl_only={cfl_only} lf_only={lf_only}");
                eprintln!("late_layout_checkpoint reused_sites={sites}");
            }
            if frozen.search_band {
                eprintln!("late_layout_band near_lf={near_lf}");
            }
            let actual = ctx.render_metric_frame(state)?;
            let p = metric.pixels();
            let (different, bounds, max_difference) = compare_pixels(ctx, &actual, p);
            let dense = dense_loss(actual.each_ref().map(Vec::as_slice), ctx.padded_width);
            let dense_before = dense_before.expect("trace dense seed captured");
            let delta_error = (metric.loss() - before) - (dense - dense_before);
            eprintln!(
                "late_layout checkpoint_groups={groups} accepted_sites={sites} new_transforms={transforms} pixel_differences={different} loss={before:.9}->{:.9} dense={dense:.9} dense_before={dense_before:.9} delta_error={delta_error:.9} bounds={bounds:?} max_pixel_delta={max_difference:.9}",
                metric.loss()
            );
            if different != 0 {
                return Err(Error::InvalidInput(
                    "late-layout checkpoint disagrees with the dense RGB reconstruction".into(),
                ));
            }
        }
        Ok(if advanced_name.is_some() {
            advanced_name
        } else if ordinary && incumbent.is_none() {
            Some(incumbent_name)
        } else {
            None
        })
    })();
    core::mem::swap(&mut transform, state.transform_out);
    core::mem::swap(&mut layout, state.ac_strategy);
    core::mem::swap(&mut qf, state.quant_field);
    let mut candidates: Vec<_> = incumbent.into_iter().collect();
    if let Some(name) = result? {
        candidates.push(late_candidate(ctx, state, name, transform, layout, qf));
    }
    Ok(candidates)
}

fn compare_pixels(
    ctx: &Mode2Context<'_>,
    actual: &[Vec<f32>; 3],
    checkpoint: Region<'_>,
) -> (usize, (usize, usize, usize, usize), f32) {
    let mut count = 0;
    let mut bounds = (ctx.width, ctx.height, 0, 0);
    let mut max_diff = 0.0f32;
    for (c, a) in actual.iter().enumerate() {
        for y in 0..ctx.height {
            let a = &a[y * ctx.padded_width..y * ctx.padded_width + ctx.width];
            let b = &checkpoint.pixels[c][y * checkpoint.stride..y * checkpoint.stride + ctx.width];
            for (x, (&a, &b)) in a.iter().zip(b).enumerate() {
                if a.to_bits() != b.to_bits() {
                    count += 1;
                    bounds = (
                        bounds.0.min(x),
                        bounds.1.min(y),
                        bounds.2.max(x),
                        bounds.3.max(y),
                    );
                    max_diff = max_diff.max((a - b).abs());
                }
            }
        }
    }
    (count, bounds, max_diff)
}
