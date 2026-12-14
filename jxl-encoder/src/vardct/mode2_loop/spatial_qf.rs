// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Recode transform-closed quant-field edits against the live frame objective.
//! Each AC group reuses its source DCT and its incumbent levels. The tile
//! path also keeps token prices for unchanged transform owners.

use super::super::ac_strategy::AcStrategyMap;
#[cfg(feature = "adaptive-rdo")]
use super::super::ac_trellis::AdaptiveAcRate;
use super::super::ac_trellis::{
    AnsCostTable, CoefficientSearch, GroupRect, GroupTrellisOut, LumaRecode,
};
use super::super::bitstream::{
    ProgressivePassConfig, tokenize_ac_group_observed, tokenize_ac_group_selected,
};
use super::super::common::{BLOCK_DIM, DCT_BLOCK_SIZE, GROUP_DIM_IN_BLOCKS};
use super::super::rdo_oracle::IqaObjective;
use super::super::ssim2_adjoint::DcEntropyModel;
use super::super::ssim2_rdo::Ssim2Ref;
use super::super::transform::{FrameDctCache, TransformOutput};
use super::ac_feedback::{
    AcCoding, coded_bits, default_rate_lambda, fit_code, frame_tokens, frame_tokens_observed,
    group_trellis, token_prices,
};
use super::crop::{
    CropGeom, LocalCropBuffers, affected_metric_rect, block_metric_rect, clone_acs, edit_crop,
    estimate_ac_meta_bits, estimate_cfl_bits, expand_to_transforms, prepare_ac_contexts,
    reconstruction_crop,
};
use super::hf_payload::TailCut;
use super::late_layout;
use super::ranked_moves::RankedMoves;
use super::reconstruction_memo::{PendingReconstruction, ReconstructionMemo};
use super::ssim2_checkpoint::{Checkpoint, FrameSsim2, Rect, Region, ScoreScratch};
use super::state::{FrameState, Mode2Context};
use super::wire_trial::Candidate;
use crate::api::ProgressiveMode;
use crate::budget::{BudgetGuard, MemoryBudget};
use crate::entropy_coding::token::Token;
use crate::error::{Error, Result, check_stop};
use crate::vardct::adaptive_rdo::study_arm;
use std::sync::{Mutex, PoisonError};

mod marginals;
#[cfg(feature = "adaptive-rdo-polish")]
mod source_layout;

const SITE_BLOCKS: usize = 4;
const MAX_PER_GROUP: usize = 12;
const MAX_MOVES_PER_FRAME: usize = 300;
const MAX_TAIL_SITES: usize = 64;
const ADAPTIVE_QF_ROUNDS: usize = 3;

pub(in crate::vardct) fn enabled() -> bool {
    std::env::var_os("IMAZEN_JXLRDO_SPATIAL_QF").is_some_and(|s| {
        s == "checkpoint-v1" || s == "joint-layout-v1" || s == "joint-layout-mid-hf-v1"
    })
}

pub(super) fn seeds_layout() -> bool {
    std::env::var_os("IMAZEN_JXLRDO_SPATIAL_QF")
        .is_some_and(|s| s == "joint-layout-v1" || s == "joint-layout-mid-hf-v1")
}

struct Edit {
    levels: GroupTrellisOut,
    field: Vec<u8>,
    #[cfg(feature = "adaptive-rdo")]
    dc: Vec<super::super::adaptive_rdo::clip_continuation::DcEdit>,
}

impl Edit {
    fn new(levels: GroupTrellisOut, field: Vec<u8>) -> Self {
        Self {
            levels,
            field,
            #[cfg(feature = "adaptive-rdo")]
            dc: Vec::new(),
        }
    }

    fn swap_into(&mut self, state: &mut FrameState<'_>, stride: usize) {
        self.levels.swap_into(state.transform_out);
        #[cfg(feature = "adaptive-rdo")]
        for dc in &mut self.dc {
            dc.swap_into(state.transform_out, stride);
        }
        let GroupRect { x, y, w, h } = self.levels.rect;
        for dy in 0..h {
            let pos = (y + dy) * stride + x;
            state.quant_field[pos..pos + w].swap_with_slice(&mut self.field[dy * w..(dy + 1) * w]);
        }
    }

    #[cfg(feature = "adaptive-rdo")]
    fn prepare_clipped_dc(&mut self, ctx: &Mode2Context<'_>, state: &FrameState<'_>) -> Result<()> {
        use super::super::adaptive_rdo::clip_continuation::{Block, ClipScratch};

        if !ctx.encoder.source_dct().continues_saturation() {
            return Ok(());
        }
        let rect = self.levels.rect;
        let stride = ctx.xsize_blocks;
        let mut clip = ClipScratch::default();
        for y in rect.y..rect.y + rect.h {
            check_stop(ctx.stop)?;
            for x in rect.x..rect.x + rect.w {
                let quant = self.field[(y - rect.y) * rect.w + x - rect.x];
                let previous = state.quant_field[y * stride + x];
                if previous == quant || !state.ac_strategy.is_first(x, y) {
                    continue;
                }
                let block = Block {
                    origin: (x, y),
                    raw: state.ac_strategy.raw_strategy(x, y),
                    quant,
                    params: state.params,
                };
                if let Some(update) = clip.prepare_dc(
                    &block,
                    previous,
                    [ctx.xyb_y, ctx.xyb_b],
                    ctx.padded_width,
                    stride,
                    ctx.encoder.profile.dct_pass_order_libjxl,
                    state.transform_out,
                ) {
                    self.dc.push(update);
                }
            }
        }
        Ok(())
    }
}

fn losses(frame: &FrameSsim2<'_>, objective: &mut IqaObjective) -> Vec<f64> {
    let plane = frame.pixels();
    objective.score_all(
        frame.loss(),
        plane.pixels,
        plane.stride,
        plane.rect.width(),
        plane.rect.height(),
    )
}

fn sites(ctx: &Mode2Context<'_>, state: &FrameState<'_>, group: GroupRect) -> Vec<GroupRect> {
    let mut sites: Vec<GroupRect> = Vec::new();
    let xmax = group.x + group.w;
    let ymax = group.y + group.h;
    for sy in (group.y..ymax).step_by(SITE_BLOCKS) {
        for sx in (group.x..xmax).step_by(SITE_BLOCKS) {
            let (x, y, x1, y1) = expand_to_transforms(
                state.ac_strategy,
                sx,
                sy,
                (sx + SITE_BLOCKS).min(xmax),
                (sy + SITE_BLOCKS).min(ymax),
                ctx.xsize_blocks,
                ctx.ysize_blocks,
            );
            if x >= group.x
                && y >= group.y
                && x1 <= xmax
                && y1 <= ymax
                && !sites
                    .iter()
                    .any(|r| (r.x, r.y, r.x + r.w, r.y + r.h) == (x, y, x1, y1))
            {
                sites.push(GroupRect {
                    x,
                    y,
                    w: x1 - x,
                    h: y1 - y,
                });
            }
        }
    }
    sites
}

#[derive(Clone, Copy)]
struct Move {
    group: usize,
    rect: GroupRect,
    kind: MoveKind,
}

#[derive(Clone, Copy)]
enum MoveKind {
    Quantizer(i16),
    Trim(TailCut),
    Luma(LumaRecode),
}

#[derive(Clone, Copy)]
enum HfTrial {
    MidTail,
    Luma64,
    Luma64Band,
    Luma32And64Band,
}

impl HfTrial {
    fn from_env(native_ssim2: bool) -> Option<Self> {
        if std::env::var_os("IMAZEN_JXLRDO_SPATIAL_QF")
            .is_some_and(|s| s == "joint-layout-mid-hf-v1")
        {
            Some(Self::MidTail)
        } else if native_ssim2 {
            match std::env::var_os("IMAZEN_JXLRDO_SPATIAL_HF").as_deref() {
                Some(s) if s == "luma64-v1" => Some(Self::Luma64),
                Some(s) if s == "luma64-band-v1" => Some(Self::Luma64Band),
                _ => None,
            }
        } else {
            None
        }
    }

    fn targets(self, length: usize) -> bool {
        match self {
            Self::MidTail => matches!(length, 4 | 8),
            Self::Luma64 | Self::Luma64Band => length == 8,
            Self::Luma32And64Band => matches!(length, 4 | 8),
        }
    }

    fn moves(self) -> [MoveKind; 2] {
        match self {
            Self::MidTail => [
                MoveKind::Trim(TailCut::WeakTail),
                MoveKind::Trim(TailCut::OuterBand),
            ],
            Self::Luma64 => [
                MoveKind::Luma(LumaRecode::Rate(2.0)),
                MoveKind::Luma(LumaRecode::Rate(4.0)),
            ],
            Self::Luma64Band | Self::Luma32And64Band => [
                MoveKind::Luma(LumaRecode::Band(3)),
                MoveKind::Luma(LumaRecode::Band(5)),
            ],
        }
    }
}

fn nominate(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    frame: &FrameSsim2<'_>,
    columns: usize,
    groups: usize,
    finer_only: bool,
) -> Vec<Vec<Move>> {
    let blocks = (ctx.xsize_blocks, ctx.ysize_blocks);
    let mut fine = RankedMoves::new(if finer_only {
        MAX_MOVES_PER_FRAME
    } else {
        MAX_MOVES_PER_FRAME / 2
    });
    let mut coarse = RankedMoves::new(MAX_MOVES_PER_FRAME / 2);
    let mut eligible = 0;
    for g in 0..groups {
        let rect = GroupRect::at(g, columns, blocks);
        let mut sites: Vec<_> = sites(ctx, state, rect)
            .into_iter()
            .map(|site| (frame.block_deficit_density(site), site))
            .collect();
        sites.sort_by(|a, b| b.0.total_cmp(&a.0));
        eligible += sites.len();
        let each = if finer_only {
            MAX_PER_GROUP
        } else {
            sites.len().div_ceil(2).min(MAX_PER_GROUP / 2)
        };
        for &(priority, rect) in sites.iter().take(each) {
            fine.push(
                priority as f32,
                Move {
                    group: g,
                    rect,
                    kind: MoveKind::Quantizer(1),
                },
            );
        }
        if !finer_only {
            for &(priority, rect) in sites.iter().rev().take(each) {
                coarse.push(
                    -priority as f32,
                    Move {
                        group: g,
                        rect,
                        kind: MoveKind::Quantizer(-1),
                    },
                );
            }
        }
    }
    // Keep fine and coarse nominations in separate rank orders.
    let mut by_group = vec![Vec::new(); groups];
    let mut fine = fine.into_rank_order();
    let mut coarse = coarse.into_rank_order();
    let limit = if finer_only {
        MAX_MOVES_PER_FRAME.min((eligible * 3 / 10).max(1))
    } else {
        MAX_MOVES_PER_FRAME
    };
    for i in 0..limit {
        let m = if finer_only || i % 2 == 0 {
            fine.next().or_else(|| coarse.next())
        } else {
            coarse.next().or_else(|| fine.next())
        };
        let Some(m) = m else { break };
        by_group[m.group].push(m);
    }
    by_group
}

fn nominate_hf(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    frame: &FrameSsim2<'_>,
    columns: usize,
    groups: usize,
    trial: HfTrial,
) -> Vec<Vec<Move>> {
    let blocks = (ctx.xsize_blocks, ctx.ysize_blocks);
    let mut ranked = RankedMoves::new(MAX_TAIL_SITES);
    for group in 0..groups {
        let g = GroupRect::at(group, columns, blocks);
        for y in g.y..g.y + g.h {
            for x in g.x..g.x + g.w {
                if !state.ac_strategy.is_first(x, y) {
                    continue;
                }
                let (w, h) = (
                    state.ac_strategy.covered_blocks_x(x, y),
                    state.ac_strategy.covered_blocks_y(x, y),
                );
                if !trial.targets(w.max(h)) || x + w > g.x + g.w || y + h > g.y + g.h {
                    continue;
                }
                let nzeros = &state.transform_out.raw_nzeros;
                let count = match trial {
                    HfTrial::MidTail => nzeros.iter().map(|p| u32::from(p[y][x])).sum(),
                    HfTrial::Luma64 | HfTrial::Luma64Band | HfTrial::Luma32And64Band => {
                        u32::from(nzeros[1][y][x])
                    }
                };
                if count == 0 {
                    continue;
                }
                let rect = GroupRect { x, y, w, h };
                // Spend the bounded search where the incumbent carries HF
                // tokens and the local share of the pooled error is small.
                let error = frame.block_deficit_density(rect) * ctx.n_vis as f64;
                let priority = f64::from(count) / (1.0 + error.max(0.0));
                ranked.push(priority as f32, (group, rect));
            }
        }
    }
    let mut by_group = vec![Vec::new(); groups];
    for (group, rect) in ranked.into_rank_order() {
        for kind in trial.moves() {
            by_group[group].push(Move { group, rect, kind });
        }
    }
    by_group
}

struct Frozen<'a> {
    coding: AcCoding<'a>,
    prices: AnsCostTable,
    config: ProgressivePassConfig,
    columns: usize,
    blocks: (usize, usize),
    causal_extraslow: bool,
    source_tiles: bool,
}

impl Frozen<'_> {
    #[cfg(feature = "adaptive-rdo")]
    fn adaptive_bits<'a>(&self, groups: impl IntoIterator<Item = &'a AdaptiveAcRate>) -> f64 {
        let mut frame = self.prices.empty_adaptive_rate();
        for group in groups {
            frame.merge(group);
        }
        f64::from(frame.bits())
    }

    fn tokens(&self, group: usize, state: &FrameState<'_>) -> Vec<Token> {
        frame_tokens(
            group,
            self.columns,
            state,
            state.transform_out,
            self.coding,
            &self.config,
            self.blocks,
        )
    }
}

// ANS token prices are f32 and at least 0.01 bits, so all are multiples
// of 2^-30. Below 2^23 their sums and differences are exact in f64.
const EXACT_AC_SUM_LIMIT: f64 = 8_388_608.0;

struct OwnerPrices {
    bits: Vec<f64>,
    total: f64,
}

struct PriceUpdate {
    bits: Vec<(usize, f64)>,
    total: f64,
}

struct AcQuote {
    bits: f64,
    update: Option<PriceUpdate>,
    traced_tokens: Option<Vec<Token>>,
}

struct Group {
    rect: GroupRect,
    layout: AcStrategyMap,
    cache: FrameDctCache,
    field: Vec<u8>,
    ac: [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    nz: [Vec<Vec<u8>>; 3],
    raw_nz: [Vec<Vec<u16>>; 3],
    bits: f64,
    prices: Option<OwnerPrices>,
    _working: BudgetGuard,
}

impl Group {
    fn new(
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        rect: GroupRect,
        original_bits: f64,
        prices: Option<OwnerPrices>,
        causal_extraslow: bool,
    ) -> Result<Self> {
        let GroupRect { x, y, w, h } = rect;
        let _working = MemoryBudget::reserve_opt(
            ctx.encoder.budget.as_ref(),
            (w * h * (3 * (DCT_BLOCK_SIZE * size_of::<i32>() + 3) + 1)) as u64,
        )?;
        let mut layout = AcStrategyMap::new_dct8(w, h);
        for by in y..y + h {
            for bx in x..x + w {
                if state.ac_strategy.is_first(bx, by) {
                    layout.set(bx - x, by - y, state.ac_strategy.raw_strategy(bx, by));
                }
            }
        }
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
        let stride = ctx.xsize_blocks;
        let field = (y..y + h)
            .flat_map(|by| {
                state.quant_field[by * stride + x..by * stride + x + w]
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>();
        let bits = if causal_extraslow {
            original_bits
        } else {
            original_bits + estimate_ac_meta_bits(&layout, &field, w, h)
        };
        Ok(Self {
            rect,
            layout,
            cache,
            field,
            ac: group_rows(&state.transform_out.quant_ac, rect),
            nz: group_rows(&state.transform_out.nzeros, rect),
            raw_nz: group_rows(&state.transform_out.raw_nzeros, rect),
            bits,
            prices,
            _working,
        })
    }

    fn exchange(&mut self, edit: &mut Edit) {
        let GroupRect { x, y, w, h } = edit.levels.rect;
        let (x, y) = (x - self.rect.x, y - self.rect.y);
        for dy in 0..h {
            let region = dy * w..(dy + 1) * w;
            let pos = (y + dy) * self.rect.w + x;
            self.field[pos..pos + w].swap_with_slice(&mut edit.field[region.clone()]);
            for c in 0..3 {
                let to = x..x + w;
                self.ac[c][y + dy][to.clone()]
                    .swap_with_slice(&mut edit.levels.quant_ac[c][region.clone()]);
                self.nz[c][y + dy][to.clone()]
                    .swap_with_slice(&mut edit.levels.nzeros[c][region.clone()]);
                self.raw_nz[c][y + dy][to]
                    .swap_with_slice(&mut edit.levels.raw_nzeros[c][region.clone()]);
            }
        }
    }

    fn install(
        &mut self,
        state: &FrameState<'_>,
        rect: GroupRect,
        stride: usize,
        bits: f64,
        update: Option<PriceUpdate>,
    ) {
        let GroupRect { x, y, w, h } = rect;
        let dx = x - self.rect.x;
        for by in y..y + h {
            let dy = by - self.rect.y;
            let pos = dy * self.rect.w + dx;
            self.field[pos..pos + w]
                .copy_from_slice(&state.quant_field[by * stride + x..by * stride + x + w]);
            for c in 0..3 {
                let to = dx..dx + w;
                let from = x..x + w;
                self.ac[c][dy][to.clone()]
                    .copy_from_slice(&state.transform_out.quant_ac[c][by][from.clone()]);
                self.nz[c][dy][to.clone()]
                    .copy_from_slice(&state.transform_out.nzeros[c][by][from.clone()]);
                self.raw_nz[c][dy][to]
                    .copy_from_slice(&state.transform_out.raw_nzeros[c][by][from]);
            }
        }
        self.bits = bits;
        if let Some(update) = update {
            let prices = self.prices.as_mut().expect("cached transform prices");
            for (at, bits) in update.bits {
                prices.bits[at] = bits;
            }
            prices.total = update.total;
        } else {
            self.prices = None;
        }
    }

    fn group_code(
        &self,
        frozen: &Frozen<'_>,
        observe: impl FnMut(usize, usize, &[Token]),
    ) -> Vec<Token> {
        tokenize_ac_group_observed(
            0,
            self.rect.w,
            self.rect.h,
            1,
            &self.ac,
            &self.nz,
            &self.raw_nz,
            &self.field,
            &self.layout,
            frozen.coding.contexts,
            frozen.coding.orders,
            frozen.coding.used_orders,
            &frozen.config,
            &[1, 0, 2],
            observe,
        )
        .pop()
        .expect("one AC pass")
    }

    fn affected_owner(&self, previous: &Edit, bx: usize, by: usize) -> bool {
        let GroupRect { x, y, w, h } = previous.levels.rect;
        let x = x - self.rect.x;
        let y = y - self.rect.y;
        if (x..x + w).contains(&bx) && (y..y + h).contains(&by) {
            return true;
        }
        // Outside the edit, only the first block's top and left nzero
        // predictors can change its tokens. Block context and order are frozen.
        let (nx, ny) = if bx == x + w && (y..y + h).contains(&by) {
            (bx - 1, by)
        } else if by == y + h && (x..x + w).contains(&bx) {
            (bx, by - 1)
        } else {
            return false;
        };
        (0..3).any(|c| self.nz[c][ny][nx] != previous.levels.nzeros[c][(ny - y) * w + nx - x])
    }

    fn price(
        &self,
        ctx: &Mode2Context<'_>,
        frozen: &Frozen<'_>,
        previous: &Edit,
    ) -> Result<AcQuote> {
        let Some(cache) = &self.prices else {
            let tokens = self.group_code(frozen, |_, _, _| {});
            return Ok(AcQuote {
                bits: token_prices(&frozen.prices, &tokens),
                update: None,
                traced_tokens: ctx.trace.then_some(tokens),
            });
        };
        let include = |x, y| self.affected_owner(previous, x, y);
        let mut updates = Vec::new();
        let selected = tokenize_ac_group_selected(
            self.rect.w,
            self.rect.h,
            |c, y| &self.ac[c][y],
            |c, y| &self.nz[c][y],
            |c, y| &self.raw_nz[c][y],
            &self.field,
            &self.layout,
            frozen.coding.contexts,
            frozen.coding.orders,
            frozen.coding.used_orders,
            include,
            |x, y, tokens| {
                updates.push((y * self.rect.w + x, token_prices(&frozen.prices, tokens)));
            },
        );
        let removed = updates.iter().map(|&(at, _)| cache.bits[at]).sum::<f64>();
        let added = updates.iter().map(|&(_, price)| price).sum::<f64>();
        let total = (cache.total - removed) + added;
        let exact = total < EXACT_AC_SUM_LIMIT;
        let full = if ctx.trace {
            let mut dirty = Vec::new();
            let full = self.group_code(frozen, |x, y, tokens| {
                if include(x, y) {
                    dirty.extend_from_slice(tokens);
                }
            });
            if selected[..] != dirty[..]
                || (exact && token_prices(&frozen.prices, &full).to_bits() != total.to_bits())
            {
                return Err(Error::InvalidInput(
                    "dirty AC token prices disagree with full-group prices".into(),
                ));
            }
            Some(full)
        } else {
            None
        };
        if exact {
            Ok(AcQuote {
                bits: total,
                update: Some(PriceUpdate {
                    bits: updates,
                    total,
                }),
                traced_tokens: full,
            })
        } else {
            let tokens = full.unwrap_or_else(|| self.group_code(frozen, |_, _, _| {}));
            Ok(AcQuote {
                bits: token_prices(&frozen.prices, &tokens),
                update: None,
                traced_tokens: ctx.trace.then_some(tokens),
            })
        }
    }

    fn prepare(
        &mut self,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        frozen: &Frozen<'_>,
        work: Work,
        lambda: f32,
        memo: Option<&ReconstructionMemo>,
        incumbent: Region<'_>,
    ) -> Result<Option<Prepared>> {
        check_stop(ctx.stop)?;
        let Some((mut edit, causal_owners)) = self.recode(ctx, state, frozen, work.m, lambda)?
        else {
            return Ok(None);
        };
        let work = if frozen.causal_extraslow {
            let m = Move {
                rect: edit.levels.rect,
                ..work.m
            };
            Work::new(ctx, state, m, true, work.prefilter)
        } else {
            work
        };
        self.exchange(&mut edit);
        let quote = self.price(ctx, frozen, &edit);
        let meta = if frozen.causal_extraslow {
            0.0
        } else {
            estimate_ac_meta_bits(&self.layout, &self.field, self.rect.w, self.rect.h)
        };
        self.exchange(&mut edit);
        let quote = quote?;
        let bits = quote.bits + meta;
        if matches!(work.m.kind, MoveKind::Trim(_) | MoveKind::Luma(_)) && bits >= self.bits {
            return Ok(None);
        }
        #[cfg(not(feature = "adaptive-rdo-polish"))]
        let _ = incumbent;
        let (pixels, raw, guard) = if work.prefilter {
            #[cfg(feature = "adaptive-rdo-polish")]
            {
                let (rect, pixels, guard) = prefilter_edit(ctx, state, frozen, &edit, incumbent)?;
                (PreparedPixels::Prefilter { rect, pixels }, None, guard)
            }
            #[cfg(not(feature = "adaptive-rdo-polish"))]
            unreachable!("prefilter work requires cross reconstruction")
        } else {
            let (crop, raw, guard) = render_edit(ctx, state, &edit, work, memo)?;
            (PreparedPixels::Filtered(crop), raw, guard)
        };
        Ok(Some(Prepared {
            edit,
            work,
            causal_owners,
            bits,
            pixels,
            raw,
            _working: guard,
            traced_tokens: quote.traced_tokens,
            owner_prices: quote.update,
        }))
    }

    fn recode(
        &self,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        frozen: &Frozen<'_>,
        m: Move,
        lambda: f32,
    ) -> Result<Option<(Edit, usize)>> {
        let GroupRect { x, y, w, h } = m.rect;
        let stride = ctx.xsize_blocks;
        let mut field = (y..y + h)
            .flat_map(|by| {
                state.quant_field[by * stride + x..by * stride + x + w]
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>();
        if let MoveKind::Trim(cut) = m.kind {
            return Ok(cut
                .propose(m.rect, state.transform_out)
                .map(|levels| (Edit::new(levels, field), 0)));
        }
        if let MoveKind::Quantizer(step) = m.kind {
            let mut changed = false;
            for q in &mut field {
                let to = (i16::from(*q) + step).clamp(1, 255) as u8;
                changed |= to != *q;
                *q = to;
            }
            if !changed {
                return Ok(None);
            }
        }
        let seed = match m.kind {
            MoveKind::Luma(recode) => Some((
                GroupTrellisOut::copy_from_frame(m.rect, state.transform_out),
                recode,
            )),
            _ => None,
        };
        let search = seed
            .as_ref()
            .map_or(CoefficientSearch::Incumbent, |(seed, recode)| {
                CoefficientSearch::Luma {
                    seed,
                    recode: *recode,
                }
            });
        let mut knobs = ctx.knobs;
        knobs.trellis_lambda = lambda;
        let trellis = group_trellis(
            ctx,
            state,
            state.ac_strategy,
            frozen.coding,
            &frozen.prices,
            &knobs,
            [32; 3],
        );
        #[cfg(feature = "adaptive-rdo")]
        if frozen.causal_extraslow && matches!(m.kind, MoveKind::Quantizer(_)) {
            let quant_at = |bx: usize, by: usize| {
                if (x..x + w).contains(&bx) && (y..y + h).contains(&by) {
                    field[(by - y) * w + bx - x]
                } else {
                    state.quant_field[by * stride + bx]
                }
            };
            let visible = (ctx.width, ctx.height);
            let result = trellis.quantize_extraslow_delta(
                self.rect,
                m.rect,
                visible,
                state.transform_out,
                state.quant_field,
                None,
                quant_at,
                Some(&self.cache),
                ctx.stop,
            )?;
            if ctx.trace
                && m.group == 0
                && std::env::var_os("IMAZEN_JXLRDO_VERIFY_QF_CAUSAL").is_some()
            {
                let dense = trellis.quantize_extraslow(self.rect, visible, quant_at, ctx.stop)?;
                let causal_dense = result.to_dense_with_frame(state.transform_out);
                if dense.quant_ac != causal_dense.quant_ac
                    || dense.nzeros != causal_dense.nzeros
                    || dense.raw_nzeros != causal_dense.raw_nzeros
                {
                    return Err(Error::InvalidInput(
                        "causal ExtraSlow update disagrees with dense group".into(),
                    ));
                }
            }
            let d = result.dirty;
            let (x, y, right, bottom) = expand_to_transforms(
                state.ac_strategy,
                d.x,
                d.y,
                d.x + d.w,
                d.y + d.h,
                ctx.xsize_blocks,
                ctx.ysize_blocks,
            );
            let rect = GroupRect {
                x,
                y,
                w: right - x,
                h: bottom - y,
            };
            let field = (y..bottom)
                .flat_map(|by| (x..right).map(move |bx| quant_at(bx, by)))
                .collect();
            let owners = result.recoded_owners;
            let levels = result.restrict_with_frame(rect, state.transform_out);
            return Ok(Some((Edit::new(levels, field), owners)));
        }
        let levels = trellis.quantize_patch(
            m.rect,
            |bx, by| field[(by - y) * w + bx - x],
            &self.cache,
            &state.transform_out.nzeros,
            search,
        );
        if let Some((seed, _)) = &seed
            && levels.quant_ac[1] == seed.quant_ac[1]
        {
            return Ok(None);
        }
        Ok(Some((Edit::new(levels, field), 0)))
    }
}

fn group_rows<T: Copy>(frame: &[Vec<Vec<T>>; 3], rect: GroupRect) -> [Vec<Vec<T>>; 3] {
    let GroupRect { x, y, w, h } = rect;
    core::array::from_fn(|c| {
        frame[c][y..y + h]
            .iter()
            .map(|row| row[x..x + w].to_vec())
            .collect()
    })
}

struct Prepared {
    edit: Edit,
    work: Work,
    causal_owners: usize,
    bits: f64,
    pixels: PreparedPixels,
    raw: Option<PendingReconstruction>,
    traced_tokens: Option<Vec<Token>>,
    owner_prices: Option<PriceUpdate>,
    _working: BudgetGuard,
}

#[allow(clippy::large_enum_variant)]
enum PreparedPixels {
    Filtered(LocalCropBuffers),
    #[cfg(feature = "adaptive-rdo-polish")]
    Prefilter {
        rect: Rect,
        pixels: [Vec<f32>; 3],
    },
}

impl PreparedPixels {
    fn region(&self, dirty: Rect) -> Result<Region<'_>> {
        match self {
            Self::Filtered(crop) => crop.metric_region(dirty),
            #[cfg(feature = "adaptive-rdo-polish")]
            Self::Prefilter { rect, pixels } => {
                debug_assert_eq!(*rect, dirty);
                Ok(Region {
                    pixels: pixels.each_ref().map(Vec::as_slice),
                    stride: rect.width(),
                    rect: *rect,
                })
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Work {
    m: Move,
    geom: CropGeom,
    dirty: Rect,
    prefilter: bool,
}

impl Work {
    fn new(
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        m: Move,
        keep_edits: bool,
        prefilter: bool,
    ) -> Self {
        let GroupRect { x, y, w, h } = m.rect;
        if prefilter {
            return Self {
                m,
                geom: edit_crop(ctx, state, (x, y), (x + w, y + h)),
                dirty: Rect {
                    x0: x * BLOCK_DIM,
                    y0: y * BLOCK_DIM,
                    x1: ((x + w) * BLOCK_DIM).min(ctx.width),
                    y1: ((y + h) * BLOCK_DIM).min(ctx.height),
                },
                prefilter,
            };
        }
        if keep_edits {
            let dirty = block_metric_rect(ctx, state, (x, y, x + w, y + h));
            return Self {
                m,
                geom: reconstruction_crop(ctx, state, dirty),
                dirty,
                prefilter,
            };
        }
        let low = (x, y);
        let high = (x + w, y + h);
        Self {
            m,
            geom: edit_crop(ctx, state, low, high),
            dirty: affected_metric_rect(ctx, state, low, high),
            prefilter,
        }
    }

    fn footprint(self) -> Rect {
        if self.prefilter {
            return self.dirty;
        }
        Rect {
            x0: self.geom.cbx0 * BLOCK_DIM,
            y0: self.geom.cby0 * BLOCK_DIM,
            x1: self.geom.cbx1 * BLOCK_DIM,
            y1: self.geom.cby1 * BLOCK_DIM,
        }
    }

    fn conflicts(self, other: Self) -> bool {
        let overlaps = |a: Rect, b: Rect| a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
        overlaps(self.dirty, other.footprint()) || overlaps(other.dirty, self.footprint())
    }
}

fn batch(groups: &mut [std::collections::VecDeque<Work>]) -> Vec<Work> {
    let mut ready = Vec::new();
    for group in groups {
        if let Some(&next) = group.front()
            && ready.iter().all(|&other| !next.conflicts(other))
        {
            ready.push(group.pop_front().expect("queued group edit"));
        }
    }
    ready
}

/// Resolution-scaled global move cap so 2.7-3.3 MP photos receive the same
/// spatial-QF move density per group as 1 MP photos.
fn max_moves_for_groups(groups: usize) -> usize {
    (groups * 14).clamp(MAX_MOVES_PER_FRAME, 900)
}

/// Local contrast-masked L3 perceptual error density on `site` comparing
/// candidate vs incumbent linear RGB planes against the frame reference.
/// Returns `true` if a bit-saving coarsening move creates a localized smooth/chroma
/// hotspot that should pay a steeper exchange penalty.
#[cfg(feature = "adaptive-rdo-polish")]
fn coarsening_hotspot_guard(
    linear_ref: &[f32],
    img_w: usize,
    incumbent: Region<'_>,
    candidate: Region<'_>,
    site: GroupRect,
) -> bool {
    let x0 = (site.x * BLOCK_DIM).max(candidate.rect.x0);
    let y0 = (site.y * BLOCK_DIM).max(candidate.rect.y0);
    let x1 = ((site.x + site.w) * BLOCK_DIM).min(candidate.rect.x1);
    let y1 = ((site.y + site.h) * BLOCK_DIM).min(candidate.rect.y1);
    if x1 <= x0 || y1 <= y0 {
        return false;
    }
    let inc_crop = incumbent.crop(candidate.rect);
    let mut sum3_inc = 0.0f64;
    let mut sum3_cand = 0.0f64;
    let mut blocks = 0u32;
    let mut by = y0;
    while by < y1 {
        let bh = (y1 - by).min(BLOCK_DIM);
        let mut bx = x0;
        while bx < x1 {
            let bw = (x1 - bx).min(BLOCK_DIM);
            let count = (bw * bh) as f64;
            let mut sum_y = 0.0f64;
            let mut sum_y2 = 0.0f64;
            let mut err_inc = 0.0f64;
            let mut err_cand = 0.0f64;
            for y in by..by + bh {
                let row = y - candidate.rect.y0;
                let ir = inc_crop.row(0, row);
                let ig = inc_crop.row(1, row);
                let ib = inc_crop.row(2, row);
                let cr = candidate.row(0, row);
                let cg = candidate.row(1, row);
                let cb = candidate.row(2, row);
                let ref_row = y * img_w;
                for x in bx..bx + bw {
                    let col = x - candidate.rect.x0;
                    let ri = (ref_row + x) * 3;
                    let rr = f64::from(linear_ref[ri]);
                    let rg = f64::from(linear_ref[ri + 1]);
                    let rb = f64::from(linear_ref[ri + 2]);
                    let ry = 0.2126 * rr + 0.7152 * rg + 0.0722 * rb;
                    sum_y += ry;
                    sum_y2 += ry * ry;
                    let dr_i = f64::from(ir[col]) - rr;
                    let dg_i = f64::from(ig[col]) - rg;
                    let db_i = f64::from(ib[col]) - rb;
                    let dy_i = 0.2126 * dr_i + 0.7152 * dg_i + 0.0722 * db_i;
                    let dx_i = dr_i - dg_i;
                    let dz_i = db_i - dy_i;
                    err_inc += dy_i * dy_i + 3.0 * dx_i * dx_i + 1.5 * dz_i * dz_i;
                    let dr_c = f64::from(cr[col]) - rr;
                    let dg_c = f64::from(cg[col]) - rg;
                    let db_c = f64::from(cb[col]) - rb;
                    let dy_c = 0.2126 * dr_c + 0.7152 * dg_c + 0.0722 * db_c;
                    let dx_c = dr_c - dg_c;
                    let dz_c = db_c - dy_c;
                    err_cand += dy_c * dy_c + 3.0 * dx_c * dx_c + 1.5 * dz_c * dz_c;
                }
            }
            let mean_y = sum_y / count;
            let var_y = (sum_y2 / count - mean_y * mean_y).max(0.0);
            // Smooth low-variance blocks get higher sensitivity (anti-banding/ringing).
            let mask = (var_y + 0.0025).recip();
            let di = (err_inc / count) * mask;
            let dc = (err_cand / count) * mask;
            sum3_inc += di * di * di;
            sum3_cand += dc * dc * dc;
            blocks += 1;
            bx += BLOCK_DIM;
        }
        by += BLOCK_DIM;
    }
    if blocks == 0 {
        return false;
    }
    let l3_inc = (sum3_inc / f64::from(blocks)).cbrt();
    let l3_cand = (sum3_cand / f64::from(blocks)).cbrt();
    l3_cand > 0.0020 && l3_cand > l3_inc * 1.28
}

/// Keep the original ranked prefix. Each pass consumes tested moves, with
/// the global cap applied before the per-group cap as in ExtraSlow.
fn adaptive_wave(ranked: &mut Vec<Move>, groups: usize) -> Vec<Vec<Move>> {
    adaptive_wave_with_limits(ranked, groups, max_moves_for_groups(groups), 16)
}

fn adaptive_wave_with_limits(
    ranked: &mut Vec<Move>,
    groups: usize,
    global_limit: usize,
    group_limit: usize,
) -> Vec<Vec<Move>> {
    let mut wave = vec![Vec::new(); groups];
    let mut visited = 0;
    ranked.retain(|&edit| {
        visited += 1;
        if visited > global_limit || wave[edit.group].len() >= group_limit {
            return true;
        }
        wave[edit.group].push(edit);
        false
    });
    wave
}

#[cfg(feature = "adaptive-rdo-polish")]
pub(super) fn prefilter_enabled(ctx: &Mode2Context<'_>) -> bool {
    ctx.encoder.adaptive_rdo
        && (ctx.patches_data.is_none() || ctx.overlay_xyb.is_some())
        && matches!(
            study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF")
                .as_deref()
                .and_then(std::ffi::OsStr::to_str),
            Some(
                "prefilter-v1"
                    | "prefilter-deficit-v1"
                    | "prefilter-chroma-v1"
                    | "prefilter-source-v1"
            )
        )
}

#[cfg(not(feature = "adaptive-rdo-polish"))]
pub(super) fn prefilter_enabled(_: &Mode2Context<'_>) -> bool {
    false
}

fn render_probe(
    ctx: &mut Mode2Context<'_>,
    state: &FrameState<'_>,
    frozen: &Frozen<'_>,
    field: &[u8],
    output: &TransformOutput,
    prefilter: bool,
) -> Result<([Vec<f32>; 3], usize)> {
    #[cfg(feature = "adaptive-rdo-polish")]
    if prefilter {
        use super::extraslow_terminal::polish::{capture, prefilter_rgb};
        let _working =
            MemoryBudget::reserve_opt(ctx.encoder.budget.as_ref(), ctx.n_vis as u64 * 24)?;
        let xyb = capture(ctx, state, frozen.coding, &frozen.prices, field, output)?;
        return Ok((prefilter_rgb(xyb), ctx.width));
    }
    let _ = (frozen, prefilter);
    let pixels = ctx.render_metric_frame_with_levels(state, field, output)?;
    Ok((pixels, ctx.padded_width))
}

#[cfg(feature = "adaptive-rdo-polish")]
fn prefilter_edit(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    frozen: &Frozen<'_>,
    edit: &Edit,
    incumbent: Region<'_>,
) -> Result<(Rect, [Vec<f32>; 3], BudgetGuard)> {
    use super::extraslow_terminal::polish::capture_prefilter_edit;
    let rect = edit.levels.rect;
    let _working = MemoryBudget::reserve_opt(
        ctx.encoder.budget.as_ref(),
        (rect.w * rect.h * DCT_BLOCK_SIZE) as u64 * 48,
    )?;
    let trellis = group_trellis(
        ctx,
        state,
        state.ac_strategy,
        frozen.coding,
        &frozen.prices,
        &ctx.knobs,
        [32; 3],
    );
    let local = |x, y| (y - rect.y) * rect.w + x - rect.x;
    let field_at = |x, y| edit.field[local(x, y)];
    let coeff_at = |c: usize, x, y| &edit.levels.quant_ac[c][local(x, y)];
    let changed = |owner: GroupRect| {
        if field_at(owner.x, owner.y) != state.quant_field[owner.y * ctx.xsize_blocks + owner.x] {
            return true;
        }
        (owner.y..owner.y + owner.h).any(|y| {
            (owner.x..owner.x + owner.w).any(|x| {
                (0..3).any(|c| coeff_at(c, x, y) != &state.transform_out.quant_ac[c][y][x])
            })
        })
    };
    let (bounds, rgb) =
        capture_prefilter_edit(ctx, &trellis, rect, field_at, coeff_at, incumbent, changed)?;
    #[cfg(feature = "__internals")]
    if ctx.trace
        && rect.x < GROUP_DIM_IN_BLOCKS
        && rect.y < GROUP_DIM_IN_BLOCKS
        && std::env::var_os("IMAZEN_JXLRDO_VERIFY_QF_CAUSAL").is_some()
    {
        use super::extraslow_terminal::polish::{capture_region, prefilter_rgb};
        let (_, dense) = capture_region(ctx, &trellis, rect, field_at, coeff_at)?;
        for (sparse, dense) in rgb.iter().zip(prefilter_rgb(dense)) {
            if !sparse
                .iter()
                .zip(dense)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return Err(Error::InvalidInput(
                    "sparse prefilter edit disagrees with dense reconstruction".into(),
                ));
            }
        }
    }
    Ok((bounds, rgb, _working))
}

#[test]
fn adaptive_wave_preserves_ranked_candidates_skipped_by_the_group_limit() {
    let mut ranked: Vec<_> = [0, 0, 0, 1, 1]
        .into_iter()
        .enumerate()
        .map(|(x, group)| Move {
            group,
            rect: GroupRect {
                x,
                y: 0,
                w: 4,
                h: 4,
            },
            kind: MoveKind::Quantizer(1),
        })
        .collect();
    let first = adaptive_wave_with_limits(&mut ranked, 2, 3, 1);
    assert_eq!(first[0][0].rect.x, 0);
    assert!(first[1].is_empty());
    let second = adaptive_wave_with_limits(&mut ranked, 2, 3, 1);
    assert_eq!(second[0][0].rect.x, 1);
    assert_eq!(second[1][0].rect.x, 3);
    assert!(ranked.iter().map(|edit| edit.rect.x).eq([2, 4]));
}

fn render_edit(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    edit: &Edit,
    work: Work,
    memo: Option<&ReconstructionMemo>,
) -> Result<(LocalCropBuffers, Option<PendingReconstruction>, BudgetGuard)> {
    let geom = work.geom;
    let working = MemoryBudget::reserve_opt(
        ctx.encoder.budget.as_ref(),
        (geom.bw() * geom.bh() * BLOCK_DIM * BLOCK_DIM) as u64 * 160,
    )?;
    let mut crop = LocalCropBuffers::from_frame(
        geom,
        state.ac_strategy,
        state.quant_field,
        &state.cur_sharp,
        state.cfl_map,
        state.transform_out,
        ctx.xsize_blocks,
    );
    let GroupRect { x, y, w, h } = edit.levels.rect;
    let (dx, dy) = (x - geom.cbx0, y - geom.cby0);
    for row in 0..h {
        let pos = (dy + row) * geom.bw() + dx;
        let levels = row * w..(row + 1) * w;
        crop.sub_qf[pos..pos + w].copy_from_slice(&edit.field[levels.clone()]);
        for c in 0..3 {
            crop.sub_qac[c][dy + row][dx..dx + w]
                .copy_from_slice(&edit.levels.quant_ac[c][levels.clone()]);
        }
    }
    let raw = if let Some(memo) = memo {
        // A QF edit leaves the decoded DC grid unchanged.
        Some(memo.draw(&mut crop, ctx, state, (x, y, x + w, y + h), work.dirty)?)
    } else {
        let dc_smooth = state
            .params
            .dc_adaptive_smoothing(ctx.encoder.resolved_improvements.dc_adaptive_smoothing);
        crop.reconstruct_linear(ctx.encoder, state.params, dc_smooth, None, ctx.padded_width)?;
        None
    };
    Ok((crop, raw, working))
}

pub(super) fn verify_frame(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    predicted: Region<'_>,
) -> Result<()> {
    let dense = ctx.render_metric_frame(state)?;
    for (c, (plane, cached)) in dense.iter().zip(predicted.pixels).enumerate() {
        for y in 0..ctx.height {
            let d = &plane[y * ctx.padded_width..y * ctx.padded_width + ctx.width];
            let p = &cached[y * predicted.stride..y * predicted.stride + ctx.width];
            if let Some(x) = d
                .iter()
                .zip(p)
                .position(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err(Error::InvalidInput(format!(
                    "spatial QF checkpoint disagrees with dense reconstruction at ({x},{y}), plane {c}"
                )));
            }
        }
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct Proposals {
    pub(super) spatial: Option<Candidate>,
    pub(super) combined: Vec<Candidate>,
    native_layout_result: Option<Result<bool>>,
    native_exchange: Option<AdaptiveExchange>,
    #[cfg(feature = "adaptive-rdo")]
    terminal: Option<TerminalPolish>,
}

#[cfg(feature = "adaptive-rdo")]
struct TerminalPolish {
    prices: AnsCostTable,
    exchange: AdaptiveExchange,
    cvvdp_slope: Option<f32>,
    #[cfg(feature = "adaptive-rdo-polish")]
    cross_slopes: Option<super::extraslow_terminal::CrossSlopes>,
}

pub(super) fn adaptive_source_order(encoder: &super::super::encoder::VarDctEncoder) -> bool {
    encoder.adaptive_rdo
        && matches!(
            study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF")
                .as_deref()
                .and_then(std::ffi::OsStr::to_str),
            Some("source-order-v1" | "source-deficit-v1" | "prefilter-source-v1")
        )
}

#[cfg(feature = "adaptive-rdo")]
pub(super) fn adaptive_causal_prices(encoder: &super::super::encoder::VarDctEncoder) -> bool {
    encoder.adaptive_rdo
        && study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF")
            .as_deref()
            .is_some_and(|arm| arm == "prefilter-source-v1")
}

#[derive(Clone, Copy)]
pub(super) enum AdaptiveLoss {
    WeightedSum,
    Deficit,
}

impl AdaptiveLoss {
    fn for_encoder(encoder: &super::super::encoder::VarDctEncoder) -> Self {
        if encoder.adaptive_rdo
            && matches!(
                study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF")
                    .as_deref()
                    .and_then(std::ffi::OsStr::to_str),
                Some(
                    "source-deficit-v1"
                        | "prefilter-deficit-v1"
                        | "prefilter-chroma-v1"
                        | "prefilter-source-v1"
                )
            )
        {
            Self::Deficit
        } else {
            Self::WeightedSum
        }
    }

    pub(super) fn map_weighted_sum(self, weighted_sum: f64) -> f64 {
        match self {
            Self::WeightedSum => weighted_sum,
            Self::Deficit => {
                f64::from((100.0 - super::super::ssim2_rdo::ssim2_transform(weighted_sum)) as f32)
            }
        }
    }

    pub(super) fn measure(self, frame: &FrameSsim2<'_>) -> f64 {
        self.map_weighted_sum(frame.weighted_sum())
    }

    fn name(self) -> &'static str {
        match self {
            Self::WeightedSum => "weighted-sum",
            Self::Deficit => "deficit-f32",
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct AdaptiveExchange {
    pub(super) loss: AdaptiveLoss,
    pub(super) slope: f32,
    pub(super) reference_bits: f64,
}

impl AdaptiveExchange {
    pub(super) fn merit(self, loss: f64, bits: f64) -> f32 {
        let rate = 100.0 * (bits as f32 / self.reference_bits as f32).ln();
        -(loss as f32) - self.slope * rate
    }

    pub(super) fn compare(self, before: f64, after: f64, bits: f64, change: f64) -> (bool, f64) {
        if matches!(self.loss, AdaptiveLoss::Deficit) {
            let initial = self.merit(before, bits);
            let candidate = self.merit(after, (bits + change).max(1.0));
            (candidate > initial + 1e-7, f64::from(candidate - initial))
        } else {
            let rate = 100.0 * (change / bits).ln_1p();
            let delta = f64::from((before - after) as f32 - self.slope * rate as f32);
            (delta > 1e-7, delta)
        }
    }
}

/// True when our own incremental perceptual judges (`fast-ssim2` + `cvvdp`)
/// cover every spatial QF, layout, chroma, and terminal polish stage, making the
/// native `Ssim2Ref` / `FrameSsim2` pyramids unused dead memory.
pub(in crate::vardct) fn adaptive_cross_replaces_ssim2(
    encoder: &super::super::encoder::VarDctEncoder,
    policy: super::super::regional_pipeline::Policy,
    width: usize,
    height: usize,
    has_patches: bool,
    allow_dct128: bool,
) -> bool {
    #[cfg(feature = "adaptive-rdo-polish")]
    {
        let ac_ok = matches!(
            std::env::var("IMAZEN_JXLRDO_ADAPTIVE_AC").as_deref(),
            Err(_) | Ok("extraslow-pass-v1")
        );
        let qf_ok = matches!(
            study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF")
                .as_deref()
                .and_then(std::ffi::OsStr::to_str),
            Some("prefilter-source-v1")
        );
        let tiles_ok = study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF_TILES")
            .as_deref()
            .is_some_and(|arm| arm == "source-v1");
        let judge_ok = study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF_JUDGE")
            .as_deref()
            .is_some_and(|arm| arm == "cross-v1");
        let probes_ok = study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF_PROBES")
            .as_deref()
            .is_some_and(|arm| arm == "cross-v1");
        let layout_ok = allow_dct128
            && study_arm("IMAZEN_JXLRDO_ADAPTIVE_128")
                .as_deref()
                .is_some_and(|arm| arm == "source-priced-v1")
            && source_layout::SmallRoster::from_env().is_some();
        let qm_ok = !study_arm("IMAZEN_JXLRDO_ADAPTIVE_QM")
            .as_deref()
            .is_some_and(|arm| arm == "source-walk-v1");
        let no_hf_override = std::env::var_os("IMAZEN_JXLRDO_SPATIAL_HF").as_deref()
            != Some(std::ffi::OsStr::new("luma32-64-band-v1"));
        let psy_inactive = !super::super::jxl_psy::JxlPsyConfig::from_knobs(
            &super::super::tuning_policy::ssim2_knobs(),
        )
        .is_frame_active();
        let _ = has_patches;
        policy.uses_native_tiles()
            && encoder.adaptive_rdo
            && width >= 8
            && height >= 8
            && ac_ok
            && adaptive_causal_prices(encoder)
            && adaptive_source_order(encoder)
            && qf_ok
            && tiles_ok
            && judge_ok
            && probes_ok
            && layout_ok
            && qm_ok
            && no_hf_override
            && psy_inactive
            && super::extraslow_terminal::use_polish()
    }
    #[cfg(not(feature = "adaptive-rdo-polish"))]
    {
        let _ = (encoder, policy, width, height, has_patches, allow_dct128);
        false
    }
}

/// Apply the tile edits directly to the frame that the normal writer owns.
pub(super) fn apply_native(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    adaptive_trials: Option<&[super::super::adaptive_rdo::layout::TileTrial]>,
    initial_prices: Option<super::ac_feedback::AdaptiveSeedPrices>,
) -> Result<bool> {
    if !ctx.ssim2_global_lambda.is_finite() || ctx.ssim2_global_lambda <= 0.0 {
        return Ok(false);
    }
    let reference = ctx.ssim2_ref.take();
    if reference
        .as_ref()
        .is_some_and(|r| r.psy_cfg.is_frame_active())
    {
        ctx.ssim2_ref = reference;
        return Ok(false);
    }
    #[cfg(feature = "adaptive-rdo-polish")]
    let cross_without_ref = reference.is_none()
        && prefilter_enabled(ctx)
        && initial_prices.is_some()
        && study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF_TILES")
            .as_deref()
            .is_some_and(|arm| arm == "source-v1")
        && study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF_JUDGE")
            .as_deref()
            .is_some_and(|arm| arm == "cross-v1");
    #[cfg(not(feature = "adaptive-rdo-polish"))]
    let cross_without_ref = false;
    if reference.is_none() && !cross_without_ref {
        return Ok(false);
    }
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let mut edits = Vec::new();
    let result = (|| {
        let (contexts, orders, used_orders, prices) = if let Some(initial) = initial_prices {
            (
                initial.contexts,
                initial.orders,
                initial.used_orders,
                Some(initial.prices),
            )
        } else {
            let (contexts, orders, used_orders) = prepare_ac_contexts(
                ctx.encoder,
                state.transform_out,
                state.ac_strategy,
                state.quant_field,
                state.params,
                (xb, yb),
                &ctx.knobs,
                super::ac_feedback::extraslow_contexts(ctx.encoder, state.quant_field),
            )?;
            (contexts, orders, used_orders, None)
        };
        let coding = AcCoding {
            contexts: &contexts,
            orders: orders.as_deref(),
            used_orders,
        };
        let dc = DcEntropyModel::from_dc(&state.transform_out.quant_dc, xb, yb, true)
            .total_bits_ma_calibrated(&state.transform_out.quant_dc, xb, yb);
        let proposals = search(
            ctx,
            state,
            objective,
            reference.as_ref(),
            None,
            &mut edits,
            coding,
            dc,
            None,
            true,
            adaptive_trials,
            prices,
        )?;
        Ok((proposals, (contexts, orders, used_orders)))
    })();
    ctx.ssim2_ref = reference;
    match result {
        Ok((proposals, coding)) => {
            // The late layout uses the committed tile state. Propagate its
            // errors separately so a partially applied layout cannot be written.
            let layout_changed = proposals.native_layout_result.unwrap_or(Ok(false))?;
            let mut chroma_changed = false;
            if let Some(exchange) = proposals.native_exchange
                && matches!(exchange.loss, AdaptiveLoss::Deficit)
                && (study_arm("IMAZEN_JXLRDO_ADAPTIVE_QM")
                    .as_deref()
                    .is_some_and(|arm| arm == "source-walk-v1")
                    || (prefilter_enabled(ctx)
                        && study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF")
                            .as_deref()
                            .is_some_and(|arm| arm == "prefilter-chroma-v1")))
            {
                chroma_changed = super::chroma_qm::apply_adaptive(ctx, state, objective, exchange)?;
            }
            #[cfg(feature = "adaptive-rdo")]
            let terminal_changed = if let Some(terminal) = proposals.terminal {
                let (contexts, orders, used_orders) = coding;
                super::extraslow_terminal::apply(
                    ctx,
                    state,
                    ctx.ssim2_ref.as_ref(),
                    AcCoding {
                        contexts: &contexts,
                        orders: orders.as_deref(),
                        used_orders,
                    },
                    &terminal.prices,
                    terminal.exchange,
                    terminal.cvvdp_slope,
                    #[cfg(feature = "adaptive-rdo-polish")]
                    terminal.cross_slopes,
                )?
            } else {
                false
            };
            #[cfg(not(feature = "adaptive-rdo"))]
            let terminal_changed = {
                let _ = coding;
                false
            };
            Ok(!edits.is_empty() || layout_changed || terminal_changed || chroma_changed)
        }
        Err(error) => {
            for mut edit in edits.into_iter().rev() {
                edit.swap_into(state, xb);
            }
            if matches!(error, Error::AllocationLimit { .. }) {
                Ok(false)
            } else {
                Err(error)
            }
        }
    }
}

pub(super) fn propose(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    lambdas: Option<&[Option<f32>]>,
    layout: Option<late_layout::Trial>,
) -> Result<Proposals> {
    if !objective.has_valid_slope() || !ctx.budget.can_afford_full_evals(2) {
        return Ok(Proposals::default());
    }
    let Some(reference) = ctx.ssim2_ref.take() else {
        return Ok(Proposals::default());
    };
    let mut edits = Vec::new();
    let result = (|| {
        if reference.psy_cfg.is_frame_active() {
            return Ok(Proposals::default());
        }
        let entropy = state.take_entropy(ctx)?;
        let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
        let dc = entropy
            .dc_emp
            .total_bits_ma_calibrated(&state.transform_out.quant_dc, xb, yb);
        let result = search(
            ctx,
            state,
            objective,
            Some(&reference),
            lambdas,
            &mut edits,
            (&entropy).into(),
            dc,
            layout,
            false,
            None,
            None,
        );
        state.put_entropy(entropy);
        result
    })();
    for mut edit in edits.into_iter().rev() {
        edit.swap_into(state, ctx.xsize_blocks);
    }
    ctx.ssim2_ref = Some(reference);
    match result {
        Err(Error::AllocationLimit { .. }) => {
            if ctx.trace {
                eprintln!("spatial_qf deferred=memory_budget");
            }
            Ok(Proposals::default())
        }
        outcome => outcome,
    }
}

#[allow(clippy::too_many_arguments)]
fn search(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    reference: Option<&Ssim2Ref>,
    lambdas: Option<&[Option<f32>]>,
    edits: &mut Vec<Edit>,
    coding: AcCoding<'_>,
    dc_bits: f64,
    layout: Option<late_layout::Trial>,
    keep_edits: bool,
    adaptive_trials: Option<&[super::super::adaptive_rdo::layout::TileTrial]>,
    initial_prices: Option<AnsCostTable>,
) -> Result<Proposals> {
    let blocks @ (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let columns = xb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let groups = columns * yb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let config = ProgressivePassConfig::from_mode(ProgressiveMode::Single);
    let dirty_prices = keep_edits
        && match std::env::var_os("IMAZEN_JXLRDO_SPATIAL_TOKEN_PRICING").as_deref() {
            Some(arm) => arm == "dirty-owners-v1",
            None => ctx.encoder.adaptive_rdo && cfg!(feature = "adaptive-rdo"),
        };
    let _price_budget = MemoryBudget::reserve_opt(
        ctx.encoder.budget.as_ref(),
        if dirty_prices {
            (xb * yb * (size_of::<(usize, usize)>() + size_of::<f64>())) as u64
        } else {
            0
        },
    )?;
    let original = crate::parallel::parallel_map(groups, |g| {
        let rect = GroupRect::at(g, columns, blocks);
        let mut spans = if dirty_prices {
            Vec::with_capacity(rect.w * rect.h)
        } else {
            Vec::new()
        };
        let tokens = frame_tokens_observed(
            g,
            columns,
            state,
            state.transform_out,
            coding,
            &config,
            blocks,
            |x, y, span| {
                if dirty_prices {
                    spans.push(((y - rect.y) * rect.w + x - rect.x, span.len()));
                }
            },
        );
        (tokens, spans)
    });
    let slices = original
        .iter()
        .map(|(tokens, _)| tokens.as_slice())
        .collect::<Vec<_>>();
    #[cfg(feature = "__internals")]
    if ctx.encoder.adaptive_rdo
        && let Some(path) = std::env::var_os("IMAZEN_JXLRDO_SEED_TOKENS_PATH")
    {
        use std::io::{BufWriter, Write};
        let mut writer = BufWriter::new(std::fs::File::create_new(path)?);
        for tokens in &slices {
            writer.write_all(&(tokens.len() as u32).to_le_bytes())?;
            for token in *tokens {
                writer.write_all(&token.context().to_le_bytes())?;
                writer.write_all(&token.value.to_le_bytes())?;
            }
        }
        writer.flush()?;
    }
    let code = (!keep_edits).then(|| fit_code(ctx, coding, &slices));
    let causal_extraslow = initial_prices.is_some();
    let source_tiles = causal_extraslow
        && study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF_TILES")
            .as_deref()
            .is_some_and(|arm| arm == "source-v1");
    let prices = if let Some(initial) = initial_prices {
        initial
    } else if let Some(code) = &code {
        AnsCostTable::from_ans(code)
    } else {
        super::ac_feedback::fit_prices(ctx, coding, &slices)?
    };
    let frozen = Frozen {
        coding,
        prices,
        config,
        columns,
        blocks,
        causal_extraslow,
        source_tiles,
    };
    let (original_bits, mut caches): (Vec<_>, Vec<_>) =
        crate::parallel::parallel_map(groups, |g| {
            let (tokens, spans) = &original[g];
            let prices = if dirty_prices {
                let rect = GroupRect::at(g, columns, blocks);
                let mut bits = vec![0.0; rect.w * rect.h];
                let mut at = 0;
                for &(owner, count) in spans {
                    bits[owner] = token_prices(&frozen.prices, &tokens[at..at + count]);
                    at += count;
                }
                debug_assert_eq!(at, tokens.len());
                let total = bits.iter().sum::<f64>();
                (total < EXACT_AC_SUM_LIMIT).then_some(OwnerPrices { bits, total })
            } else {
                None
            };
            let total = prices.as_ref().map_or_else(
                || token_prices(&frozen.prices, tokens),
                |prices| prices.total,
            );
            (total, Mutex::new((None::<Group>, prices)))
        })
        .into_iter()
        .unzip();
    let ac_bits = if keep_edits {
        original_bits.iter().sum()
    } else {
        coded_bits(
            code.as_ref()
                .expect("proposal-only search uses a writer code"),
            slices.into_iter(),
            ctx.stop,
        )? as f64
    };
    #[cfg(feature = "adaptive-rdo")]
    let mut adaptive_groups = causal_extraslow.then(|| {
        original
            .iter()
            .map(|(tokens, _)| frozen.prices.adaptive_rate(tokens))
            .collect::<Vec<_>>()
    });
    drop(code);
    drop(original);
    let legacy_initial_bits = || {
        ac_bits
            + estimate_ac_meta_bits(state.ac_strategy, state.quant_field, xb, yb)
            + dc_bits
            + estimate_cfl_bits(state.cfl_map)
    };
    #[cfg(feature = "adaptive-rdo")]
    let initial_bits = adaptive_groups
        .as_ref()
        .map_or_else(legacy_initial_bits, |groups| frozen.adaptive_bits(groups));
    #[cfg(not(feature = "adaptive-rdo"))]
    let initial_bits = legacy_initial_bits();
    let reference_bits = initial_bits.max(1.0);
    let mut current_bits = reference_bits;

    let prefilter = keep_edits && prefilter_enabled(ctx);
    let adaptive_loss = AdaptiveLoss::for_encoder(ctx.encoder);
    #[cfg(feature = "adaptive-rdo-polish")]
    let cross_enabled = prefilter
        && source_tiles
        && study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF_JUDGE")
            .as_deref()
            .is_some_and(|arm| arm == "cross-v1");
    #[cfg(not(feature = "adaptive-rdo-polish"))]
    let cross_enabled = false;
    // Defer the incremental reference SSIMULACRA2 pyramid (`CrossSsim2`) until after
    // the full-frame marginal shift evaluations so its retained reconstruction
    // pyramids do not overlap their temporary frame buffers in peak RSS.
    let (mut memo, mut frame) = if cross_enabled {
        (None, None)
    } else {
        let (memo, pixels, stride) = if prefilter {
            let (pixels, stride) = render_probe(
                ctx,
                state,
                &frozen,
                state.quant_field,
                state.transform_out,
                true,
            )?;
            (None, pixels, stride)
        } else {
            let (memo, pixels) = ReconstructionMemo::start_with_default(ctx, state, keep_edits)?;
            (memo, pixels, ctx.padded_width)
        };
        if keep_edits && ctx.patches_data.is_some() && memo.is_none() {
            return Ok(Proposals::default());
        }
        let initial_region = Region {
            pixels: pixels.each_ref().map(Vec::as_slice),
            stride,
            rect: Rect::full(ctx.width, ctx.height),
        };
        let ssim2_ref = reference.expect("native SSIM2 reference");
        let frame = FrameSsim2::new(
            ssim2_ref,
            initial_region,
            ctx.encoder.budget.as_ref(),
            ctx.stop,
        )?;
        drop(pixels);
        ctx.budget.record_full_eval(ctx.n_vis, None);
        (memo, Some(frame))
    };
    if cross_enabled && keep_edits && ctx.patches_data.is_some() && ctx.overlay_xyb.is_none() {
        return Ok(Proposals::default());
    }
    #[cfg(feature = "adaptive-rdo-polish")]
    let (cross_reference, _cross_memory) = {
        use super::extraslow_terminal::polish::probe_reference;
        let memory = MemoryBudget::reserve_opt(
            ctx.encoder.budget.as_ref(),
            if cross_enabled {
                ctx.n_vis as u64 * 128
            } else {
                0
            },
        )?;
        let reference = cross_enabled.then(|| probe_reference(ctx)).transpose()?;
        (reference, memory)
    };
    #[cfg(feature = "adaptive-rdo-polish")]
    let cross_active = cross_reference.is_some();
    #[cfg(not(feature = "adaptive-rdo-polish"))]
    let cross_active = false;
    let work_queues = |nominations: Vec<Vec<Move>>,
                       ctx: &Mode2Context<'_>,
                       state: &FrameState<'_>| {
        nominations
            .into_iter()
            .map(|moves| {
                moves
                    .into_iter()
                    .map(|m| {
                        if frozen.causal_extraslow {
                            let rect = GroupRect::at(m.group, columns, blocks);
                            // A causal dependency can run to a coding-group
                            // edge. Reserve its halo before batching work.
                            let mut work =
                                Work::new(ctx, state, Move { rect, ..m }, keep_edits, prefilter);
                            work.m = m;
                            work
                        } else {
                            Work::new(ctx, state, m, keep_edits, prefilter)
                        }
                    })
                    .collect()
            })
            .collect::<Vec<std::collections::VecDeque<_>>>()
    };
    let native_ssim2 = reference.map_or(cross_active && objective.terms.is_empty(), |r| {
        ctx.can_score_ssim2_region(objective, r)
    });
    let mut slope = (0.5 * ctx.ssim2_global_lambda * reference_bits / 100.0) as f32;
    let source_order = adaptive_source_order(ctx.encoder);
    let adaptive_slope = keep_edits
        && native_ssim2
        && ctx.encoder.adaptive_rdo
        && (source_order
            || prefilter
            || study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF")
                .as_deref()
                .is_some_and(|arm| arm == "measured-v1"));
    let mut native_exchange_rate = None;
    let mut adaptive_ranked = Vec::new();
    let mut adaptive_passes = 0;
    let mut adaptive_priority = Vec::new();
    #[cfg(feature = "adaptive-rdo")]
    let mut cvvdp_slope = None;
    #[cfg(feature = "adaptive-rdo-polish")]
    let mut nominated_cross_slopes = None;
    #[cfg(feature = "adaptive-rdo-polish")]
    let shared_cross_ref = cross_reference.as_ref();
    #[cfg(not(feature = "adaptive-rdo-polish"))]
    let shared_cross_ref: Option<&()> = None;
    let measured = if adaptive_slope && ctx.budget.can_afford_full_evals(3) {
        match marginals::nominate_adaptive(
            ctx,
            state,
            reference,
            frame.as_ref(),
            &frozen,
            initial_bits,
            ac_bits,
            groups,
            adaptive_loss,
            shared_cross_ref,
        ) {
            Ok((measured_slope, _veto_slope, _cross_slopes, moves)) => {
                #[cfg(feature = "adaptive-rdo")]
                {
                    cvvdp_slope = _veto_slope;
                }
                #[cfg(feature = "adaptive-rdo-polish")]
                {
                    nominated_cross_slopes = _cross_slopes;
                }
                if measured_slope > 0.0 {
                    slope = measured_slope;
                    native_exchange_rate = Some(measured_slope);
                }
                if source_tiles {
                    let columns = xb.div_ceil(SITE_BLOCKS);
                    adaptive_priority.resize(columns * yb.div_ceil(SITE_BLOCKS), usize::MAX);
                    for (i, m) in moves.iter().enumerate() {
                        adaptive_priority
                            [m.rect.y / SITE_BLOCKS * columns + m.rect.x / SITE_BLOCKS] = i;
                    }
                }
                adaptive_ranked = moves;
                adaptive_passes = 1;
                Some(adaptive_wave(&mut adaptive_ranked, groups))
            }
            Err(Error::AllocationLimit { .. }) => None,
            Err(error) => return Err(error),
        }
    } else if !keep_edits
        && native_ssim2
        && marginals::enabled()
        && ctx.budget.can_afford_full_evals(3)
    {
        match marginals::nominate(
            ctx,
            state,
            objective,
            reference.expect("native SSIM2 reference"),
            frame.as_ref().expect("frame judge"),
            &frozen,
            initial_bits,
            groups,
        ) {
            Err(Error::AllocationLimit { .. }) => None,
            outcome => outcome?,
        }
    } else {
        None
    };
    let exchange = AdaptiveExchange {
        loss: adaptive_loss,
        slope,
        reference_bits,
    };
    #[cfg(feature = "adaptive-rdo-polish")]
    let cross_slopes = if nominated_cross_slopes.is_some() && !ctx.encoder.has_custom_rdo_judge() {
        nominated_cross_slopes
    } else if keep_edits && frozen.coding.contexts.is_extraslow_price_map() {
        super::extraslow_terminal::calibrate_cross(
            ctx,
            state,
            frozen.coding,
            &frozen.prices,
            exchange,
            cross_reference.as_ref(),
        )?
    } else {
        None
    };
    #[cfg(feature = "adaptive-rdo-polish")]
    let mut cross_judge = if let Some(ref_cross) = cross_reference.as_ref() {
        use super::extraslow_terminal::polish::CrossSsim2;
        let (pixels, stride) = render_probe(
            ctx,
            state,
            &frozen,
            state.quant_field,
            state.transform_out,
            true,
        )?;
        let initial_region = Region {
            pixels: pixels.each_ref().map(Vec::as_slice),
            stride,
            rect: Rect::full(ctx.width, ctx.height),
        };
        let judge = CrossSsim2::new(ref_cross, initial_region)?;
        drop(pixels);
        ctx.budget.record_full_eval(ctx.n_vis, None);
        Some(judge)
    } else {
        None
    };
    let mut current_loss = if keep_edits {
        #[cfg(feature = "adaptive-rdo-polish")]
        let loss = cross_judge.as_ref().map_or_else(
            || adaptive_loss.measure(frame.as_ref().expect("frame or cross judge")),
            |p| f64::from(p.deficit()),
        );
        #[cfg(not(feature = "adaptive-rdo-polish"))]
        let loss = adaptive_loss.measure(frame.as_ref().expect("frame judge"));
        vec![loss]
    } else {
        losses(frame.as_ref().expect("frame judge"), objective)
    };
    let initial_loss = current_loss.clone();
    let mut queues = work_queues(
        measured.unwrap_or_else(|| {
            if source_order && keep_edits {
                vec![Vec::new(); groups]
            } else {
                nominate(
                    ctx,
                    state,
                    frame.as_ref().expect("frame judge"),
                    columns,
                    groups,
                    keep_edits,
                )
            }
        }),
        ctx,
        state,
    );
    let mut nominations = queues.iter().map(|queue| queue.len()).sum::<usize>();
    let lanes = objective
        .memory_budget
        .effective_crop_parallelism(32 * 1024 * 1024, crate::parallel::effective_threads())
        .max(1);
    let mut checkpoint = Checkpoint::default();
    let read_only = (keep_edits || native_ssim2)
        && std::env::var_os("IMAZEN_JXLRDO_SPATIAL_SCORE").is_some_and(|arm| arm == "read-only-v1");
    let verify_quotes = read_only
        && ctx.trace
        && (keep_edits || std::env::var_os("IMAZEN_JXLRDO_CHECKPOINT_VERIFY_EDITS").is_some());
    let measure = |frame: &FrameSsim2<'_>| {
        if keep_edits {
            adaptive_loss.measure(frame)
        } else {
            frame.loss()
        }
    };
    let mut quote_scratch = ScoreScratch::default();
    let mut rounds = 0;
    let mut attempts = 0;
    let mut memo_trials = 0;
    let mut finer = 0;
    let mut coarser = 0;
    let mut recoded_blocks = 0;
    let mut causal_owners = 0;
    let mut repriced_owners = 0;
    let mut dirty_quotes = 0;
    let native_harmonics = keep_edits
        && native_ssim2
        && std::env::var_os("IMAZEN_JXLRDO_SPATIAL_HF")
            .is_some_and(|arm| arm == "luma32-64-band-v1");
    let hf_trial = if native_harmonics {
        Some(HfTrial::Luma32And64Band)
    } else {
        HfTrial::from_env(!keep_edits && native_ssim2)
    };
    let mut pending_hf = hf_trial;
    let mut tail_nominations = 0;
    let mut tail_trials = 0;
    let mut tail_accepted = [0; 2];
    let mut luma_accepted = 0;
    let mut tail_before = current_bits;
    let mut pass_start = edits.len();
    #[cfg(feature = "adaptive-rdo")]
    let mut dirty_rate_groups = adaptive_groups
        .as_ref()
        .map(|groups| vec![false; groups.len()]);

    // Recode independent groups together. Sequential arbitration sees the live
    // frame after each accepted edit. The input halo of every prepared crop is
    // disjoint from the dirty output of the other edits in that round.
    'search: loop {
        check_stop(ctx.stop)?;
        let mut ready = batch(&mut queues);
        if !adaptive_priority.is_empty() && tail_nominations == 0 {
            let columns = xb.div_ceil(SITE_BLOCKS);
            ready.sort_by_key(|w| {
                let GroupRect { x, y, .. } = w.m.rect;
                adaptive_priority[y / SITE_BLOCKS * columns + x / SITE_BLOCKS]
            });
        }
        if ready.is_empty() {
            #[cfg(feature = "adaptive-rdo")]
            if let (Some(histograms), Some(dirty)) = (&mut adaptive_groups, &mut dirty_rate_groups)
                && edits.len() > pass_start
            {
                for (g, was_dirty) in dirty.iter_mut().enumerate() {
                    if core::mem::take(was_dirty) {
                        let tokens = frozen.tokens(g, state);
                        histograms[g] = frozen.prices.adaptive_rate(&tokens);
                    }
                }
                current_bits = frozen.adaptive_bits(histograms.iter());
            }
            if adaptive_passes > 0
                && adaptive_passes < ADAPTIVE_QF_ROUNDS
                && edits.len() > pass_start
                && !adaptive_ranked.is_empty()
            {
                let wave = adaptive_wave(&mut adaptive_ranked, groups);
                nominations += wave.iter().map(Vec::len).sum::<usize>();
                queues = work_queues(wave, ctx, state);
                adaptive_passes += 1;
                pass_start = edits.len();
                continue;
            }
            if let Some(trial) = pending_hf.take() {
                adaptive_ranked.clear();
                tail_before = current_bits;
                queues = work_queues(
                    nominate_hf(
                        ctx,
                        state,
                        frame.as_ref().expect("frame judge"),
                        columns,
                        groups,
                        trial,
                    ),
                    ctx,
                    state,
                );
                tail_nominations = queues.iter().map(|q| q.len()).sum();
                continue;
            }
            break;
        }
        rounds += 1;
        for work in ready.chunks(lanes) {
            check_stop(ctx.stop)?;
            if !ctx.budget.can_afford_full_evals(1) {
                break 'search;
            }
            #[cfg(feature = "adaptive-rdo-polish")]
            let incumbent = cross_judge.as_ref().map_or_else(
                || frame.as_ref().expect("frame judge").pixels(),
                |cross| cross.pixels(),
            );
            #[cfg(not(feature = "adaptive-rdo-polish"))]
            let incumbent = frame.as_ref().expect("frame judge").pixels();
            let proposals = crate::parallel::parallel_map(work.len(), |i| {
                let job = work[i];
                let idx = job.m.group;
                let mut slot = caches[idx].lock().unwrap_or_else(PoisonError::into_inner);
                let (group, prices) = &mut *slot;
                if group.is_none() {
                    let rect = GroupRect::at(idx, columns, blocks);
                    *group = Some(Group::new(
                        ctx,
                        state,
                        rect,
                        original_bits[idx],
                        prices.take(),
                        frozen.causal_extraslow,
                    )?);
                }
                let lambda = lambdas
                    .and_then(|values| values[idx])
                    .unwrap_or_else(|| default_rate_lambda(ctx));
                group.as_mut().expect("initialized AC group").prepare(
                    ctx,
                    state,
                    &frozen,
                    job,
                    lambda,
                    memo.as_ref(),
                    incumbent,
                )
            });
            for proposal in proposals {
                let Some(mut candidate) = proposal? else {
                    continue;
                };
                attempts += 1;
                let job = candidate.work;
                causal_owners += candidate.causal_owners;
                tail_trials +=
                    usize::from(matches!(job.m.kind, MoveKind::Trim(_) | MoveKind::Luma(_)));
                memo_trials += usize::from(candidate.raw.is_some());
                recoded_blocks += job.m.rect.w * job.m.rect.h;
                if let Some(update) = &candidate.owner_prices {
                    repriced_owners += update.bits.len();
                    dirty_quotes += 1;
                }
                let group = caches[job.m.group]
                    .get_mut()
                    .unwrap_or_else(PoisonError::into_inner)
                    .0
                    .as_mut()
                    .expect("prepared AC group");
                let trial_bits = if frozen.causal_extraslow {
                    f64::from(current_bits as f32 + (candidate.bits as f32 - group.bits as f32))
                } else {
                    (current_bits + candidate.bits - group.bits).max(1.0)
                };
                let pixels = candidate.pixels.region(job.dirty)?;
                #[cfg(feature = "adaptive-rdo-polish")]
                let cross_outcome = cross_judge
                    .as_mut()
                    .map(|p| {
                        let hotspot = keep_edits
                            && matches!(job.m.kind, MoveKind::Quantizer(step) if step < 0)
                            && trial_bits < current_bits
                            && coarsening_hotspot_guard(
                                ctx.linear_rgb,
                                ctx.width,
                                p.pixels(),
                                pixels,
                                job.m.rect,
                            );
                        let site_weight = ctx.encoder.block_salience.as_ref().map_or(1.0f64, |s| {
                            f64::from(s.site_merit_weight(
                                job.m.rect.x,
                                job.m.rect.y,
                                job.m.rect.w,
                                job.m.rect.h,
                            ))
                        });
                        p.try_install(pixels, ctx.stop, |d| {
                            let d = f64::from(d);
                            if keep_edits {
                                let weighted_d =
                                    current_loss[0] + (d - current_loss[0]) * site_weight;
                                let delta_merit = exchange.merit(weighted_d, trial_bits)
                                    - exchange.merit(current_loss[0], current_bits);
                                if hotspot {
                                    // Require a 2x steeper exchange margin when coarsening
                                    // spikes localized contrast-masked L3 error density.
                                    // Kept strictly unweighted so background never collapses.
                                    let loss_increase = (d - current_loss[0]).max(0.0);
                                    let extra_penalty = (loss_increase
                                        / f64::from(exchange.slope.max(1e-9)))
                                        as f32;
                                    delta_merit > extra_penalty + 1e-7
                                } else {
                                    delta_merit > 1e-7
                                }
                            } else {
                                let scored = [d];
                                let (keep, net) = objective.eval_move(
                                    &current_loss,
                                    &scored,
                                    100.0 * (trial_bits / current_bits).ln(),
                                );
                                keep && net > 0.0
                            }
                        })
                    })
                    .transpose()?;
                #[cfg(not(feature = "adaptive-rdo-polish"))]
                let cross_outcome: Option<(f32, bool)> = None;
                let quote = if let Some((d, _)) = cross_outcome {
                    Some(f64::from(d))
                } else if read_only {
                    let frame = frame.as_mut().expect("frame judge");
                    let quote = if keep_edits {
                        adaptive_loss.map_weighted_sum(frame.score_region_weighted_sum(
                            pixels,
                            &mut quote_scratch,
                            ctx.stop,
                        )?)
                    } else {
                        frame.score_region(pixels, &mut quote_scratch, ctx.stop)?
                    };
                    if verify_quotes {
                        let prior = measure(frame).to_bits();
                        frame.apply_quoted_score(
                            pixels,
                            quote,
                            &mut checkpoint,
                            ctx.stop,
                            measure,
                        )?;
                        frame.restore(&mut checkpoint);
                        if measure(frame).to_bits() != prior {
                            return Err(Error::InvalidInput(
                                "spatial QF rollback changed the checkpointed score".into(),
                            ));
                        }
                    }
                    Some(quote)
                } else {
                    frame.as_mut().expect("frame judge").apply(
                        pixels,
                        &mut checkpoint,
                        ctx.stop,
                    )?;
                    None
                };
                ctx.budget.record_crop_eval(job.geom.pw * job.geom.ph, None);
                let scored = if let Some(quote) = quote {
                    vec![quote]
                } else if keep_edits {
                    vec![adaptive_loss.measure(frame.as_ref().expect("frame judge"))]
                } else {
                    losses(frame.as_ref().expect("frame judge"), objective)
                };
                let keep = if let Some((_, kept)) = cross_outcome {
                    kept
                } else if keep_edits {
                    let site_weight = ctx.encoder.block_salience.as_ref().map_or(1.0f64, |s| {
                        f64::from(s.site_merit_weight(
                            job.m.rect.x,
                            job.m.rect.y,
                            job.m.rect.w,
                            job.m.rect.h,
                        ))
                    });
                    let weighted_d = current_loss[0] + (scored[0] - current_loss[0]) * site_weight;
                    exchange.merit(weighted_d, trial_bits)
                        > exchange.merit(current_loss[0], current_bits) + 1e-7
                } else {
                    let (keep, net) = objective.eval_move(
                        &current_loss,
                        &scored,
                        100.0 * (trial_bits / current_bits).ln(),
                    );
                    keep && net > 0.0
                };
                if keep {
                    if !cross_active {
                        let frame = frame.as_mut().expect("frame judge");
                        if let Some(quote) = quote {
                            frame.apply_quoted_score(
                                pixels,
                                quote,
                                &mut checkpoint,
                                ctx.stop,
                                measure,
                            )?;
                        }
                        frame.keep(&mut checkpoint);
                    }
                    if let (Some(memo), Some(raw)) = (&mut memo, candidate.raw) {
                        memo.keep(raw);
                    }
                    #[cfg(feature = "adaptive-rdo")]
                    candidate.edit.prepare_clipped_dc(ctx, state)?;
                    candidate.edit.swap_into(state, xb);
                    group.install(
                        state,
                        job.m.rect,
                        xb,
                        candidate.bits,
                        candidate.owner_prices,
                    );
                    edits.push(candidate.edit);
                    #[cfg(feature = "adaptive-rdo")]
                    if let Some(dirty) = &mut dirty_rate_groups {
                        dirty[job.m.group] = true;
                    }
                    if let Some(tokens) = candidate.traced_tokens {
                        let actual = frozen.tokens(job.m.group, state);
                        if actual[..] != tokens[..] {
                            return Err(Error::InvalidInput(
                                "spatial QF group quote disagrees with frame tokens".into(),
                            ));
                        }
                    }
                    match job.m.kind {
                        MoveKind::Quantizer(step) if step > 0 => finer += 1,
                        MoveKind::Quantizer(_) => coarser += 1,
                        MoveKind::Trim(_) => {
                            tail_accepted[usize::from(job.m.rect.w.max(job.m.rect.h) == 8)] += 1;
                        }
                        MoveKind::Luma(_) => luma_accepted += 1,
                    }
                    current_loss = scored;
                    current_bits = trial_bits;
                } else if !read_only && !cross_active {
                    frame
                        .as_mut()
                        .expect("frame judge")
                        .restore(&mut checkpoint);
                }
            }
        }
    }
    drop(caches);
    // Bound the spatial-only finalist's memory when there is no second pass.
    let memo = if layout.is_some() || adaptive_trials.is_some() {
        memo
    } else {
        None
    };
    if ctx.trace {
        if frozen.causal_extraslow {
            eprintln!("spatial_qf extraslow_causal_owners={causal_owners}");
        }
        if !edits.is_empty() && prefilter {
            let (check, _) = render_probe(
                ctx,
                state,
                &frozen,
                state.quant_field,
                state.transform_out,
                true,
            )?;
            if !cross_active {
                let settled = frame.as_ref().expect("frame judge").pixels();
                for (c, plane) in check.iter().enumerate() {
                    for y in 0..ctx.height {
                        let start = y * settled.stride;
                        let expected = &plane[y * ctx.width..][..ctx.width];
                        let actual = &settled.pixels[c][start..][..ctx.width];
                        if !expected
                            .iter()
                            .zip(actual)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                        {
                            return Err(Error::InvalidInput(
                                "prefilter spatial edit disagrees with full reconstruction".into(),
                            ));
                        }
                    }
                }
            }
            #[cfg(feature = "adaptive-rdo-polish")]
            if let (Some(reference), Some(cross)) = (&cross_reference, &cross_judge) {
                use super::extraslow_terminal::polish::{image, invalid};
                let dense = reference
                    .compare(image(Region {
                        pixels: check.each_ref().map(Vec::as_slice),
                        stride: ctx.width,
                        rect: Rect::full(ctx.width, ctx.height),
                    })?)
                    .map_err(invalid)?;
                let expected = (100.0 - dense) as f32;
                if expected.to_bits() != cross.deficit().to_bits() {
                    return Err(Error::InvalidInput(
                        "ExtraSlow regional SSIMULACRA2 disagrees with dense reconstruction".into(),
                    ));
                }
            }
        } else if !edits.is_empty() {
            verify_frame(ctx, state, frame.as_ref().expect("frame judge").pixels())?;
        }
        eprintln!(
            "spatial_qf groups={groups} rounds={rounds} workers={lanes} nominations={nominations} attempts={attempts} finer={finer} coarser={coarser} recoded_blocks={recoded_blocks} bits={initial_bits:.1}->{current_bits:.1} loss={initial_loss:?}->{current_loss:?} pixel_differences=0 adaptive_passes={adaptive_passes}",
        );
        eprintln!("spatial_qf regional_score={read_only} cross_checked={verify_quotes}");
        if dirty_prices {
            eprintln!(
                "spatial_qf dirty_token_quotes={dirty_quotes} repriced_owners={repriced_owners}"
            );
        }
        if matches!(hf_trial, Some(HfTrial::MidTail)) {
            eprintln!(
                "spatial_qf_mid_hf nominations={tail_nominations} trials={tail_trials} accepted_32={} accepted_64={} local_bits={tail_before:.2}->{current_bits:.2}",
                tail_accepted[0], tail_accepted[1],
            );
        }
        let luma_label = match hf_trial {
            Some(HfTrial::Luma64) => Some("luma64"),
            Some(HfTrial::Luma64Band) => Some("luma64_band"),
            Some(HfTrial::Luma32And64Band) => Some("luma32_64_band"),
            _ => None,
        };
        if let Some(label) = luma_label {
            eprintln!(
                "spatial_qf_{label} nominations={tail_nominations} trials={tail_trials} accepted={luma_accepted} local_bits={tail_before:.2}->{current_bits:.2}"
            );
        }
        if memo_trials != 0 {
            eprintln!(
                "reconstruction_memo spatial_qf verified_trials={memo_trials} rebuilt_blocks={recoded_blocks}"
            );
        }
    }
    if keep_edits {
        let native_exchange =
            native_exchange_rate.map(|slope| AdaptiveExchange { slope, ..exchange });
        let layout_exchange = native_exchange.or_else(|| {
            (native_ssim2
                && late_layout::adaptive_large_layout(ctx)
                && exchange.slope.is_finite()
                && exchange.slope > 0.0)
                .then_some(exchange)
        });
        let native_layout_result =
            adaptive_trials
                .zip(layout_exchange)
                .map(|(trials, exchange)| {
                    #[cfg(feature = "adaptive-rdo-polish")]
                    if prefilter
                        && frozen.causal_extraslow
                        && native_exchange.is_some()
                        && ctx.constraints.allow_dct128
                        && study_arm("IMAZEN_JXLRDO_ADAPTIVE_128")
                            .as_deref()
                            .is_some_and(|arm| arm == "source-priced-v1")
                    {
                        let small_roster = source_layout::SmallRoster::from_env();
                        let large = source_layout::apply(
                            ctx,
                            state,
                            &frozen,
                            frame.as_mut(),
                            exchange,
                            current_bits,
                            cross_judge.take(),
                            cross_reference.as_ref(),
                            small_roster.map(|roster| (roster, trials)),
                        )?;
                        let small = if small_roster.is_some() || trials.is_empty() {
                            false
                        } else {
                            let lazy_ref;
                            let ssim2_ref = match reference {
                                Some(r) => Some(r),
                                None => {
                                    lazy_ref = Ssim2Ref::new_interleaved(
                                        ctx.linear_rgb,
                                        ctx.width,
                                        ctx.height,
                                        ctx.encoder.intensity_target,
                                    );
                                    lazy_ref.as_ref()
                                }
                            };
                            if let Some(ssim2_ref) = ssim2_ref {
                                late_layout::apply_adaptive_with_reference(
                                    ctx,
                                    state,
                                    trials,
                                    ssim2_ref,
                                    Some((objective, exchange)),
                                    None,
                                    false,
                                )?
                            } else {
                                false
                            }
                        };
                        return Ok(large || small);
                    }
                    let lazy_ref;
                    let ssim2_ref = match reference {
                        Some(r) => Some(r),
                        None => {
                            lazy_ref = Ssim2Ref::new_interleaved(
                                ctx.linear_rgb,
                                ctx.width,
                                ctx.height,
                                ctx.encoder.intensity_target,
                            );
                            lazy_ref.as_ref()
                        }
                    };
                    if let Some(ssim2_ref) = ssim2_ref {
                        late_layout::apply_adaptive_with_reference(
                            ctx,
                            state,
                            trials,
                            ssim2_ref,
                            Some((objective, exchange)),
                            (!prefilter).then(|| (frame.expect("frame judge"), memo)),
                            true,
                        )
                    } else {
                        Ok(false)
                    }
                });
        #[cfg(feature = "adaptive-rdo")]
        let terminal = frozen
            .coding
            .contexts
            .is_extraslow_price_map()
            .then(|| TerminalPolish {
                prices: frozen.prices,
                exchange: native_exchange.unwrap_or(exchange),
                cvvdp_slope,
                #[cfg(feature = "adaptive-rdo-polish")]
                cross_slopes,
            });
        return Ok(Proposals {
            native_layout_result,
            native_exchange,
            #[cfg(feature = "adaptive-rdo")]
            terminal,
            ..Proposals::default()
        });
    }
    if edits.is_empty() || !ctx.budget.can_afford_full_evals(1) {
        return Ok(Proposals::default());
    }

    // Freeze the accepted frame for the normal writer. The original state is
    // restored before the terminal byte and dense-metric comparison.
    let mut transform = TransformOutput::new(xb, yb, ctx.encoder.budget.as_ref())?;
    transform.quant_dc.clone_from(&state.transform_out.quant_dc);
    transform.quant_ac.clone_from(&state.transform_out.quant_ac);
    transform.nzeros.clone_from(&state.transform_out.nzeros);
    transform
        .raw_nzeros
        .clone_from(&state.transform_out.raw_nzeros);
    transform.float_dc.clone_from(&state.transform_out.float_dc);
    let spatial = Candidate {
        stage: "spatial_qf",
        name: if luma_accepted > 0 {
            if matches!(hf_trial, Some(HfTrial::Luma64Band)) {
                "checkpoint-luma64-band"
            } else {
                "checkpoint-luma64"
            }
        } else if tail_accepted != [0, 0] {
            "checkpoint-mid-hf"
        } else {
            "checkpoint"
        },
        params: state.params.clone(),
        transform,
        layout: Some((
            clone_acs(state.ac_strategy, xb, yb),
            state.quant_field.clone(),
        )),
        decode_cost: None,
    };
    let combined = if let Some(trial) = layout {
        // The seed's coefficients and field are still installed here. Its
        // previous entropy model is owned by the rollback scope in propose().
        late_layout::propose_with_seed(
            trial,
            ctx,
            state,
            objective,
            Some(late_layout::FrameSeed {
                reference: reference.expect("native SSIM2 reference"),
                metric: frame.expect("frame judge"),
                memo,
            }),
        )?
    } else {
        Vec::new()
    };
    Ok(Proposals {
        spatial: Some(spatial),
        combined,
        ..Proposals::default()
    })
}
