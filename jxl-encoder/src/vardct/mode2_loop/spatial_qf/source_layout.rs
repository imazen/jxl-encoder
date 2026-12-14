// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Quote each 128-family layout against the settled spatial field. Only an
//! accepted candidate changes the strategy, quantizer, AC levels, or DC grid.

use super::super::super::ac_strategy::{COVERED_X, COVERED_Y, RAW_STRATEGY_DCT128X128};
use super::super::super::ac_trellis::extraslow::LayoutDcCell;
use super::super::super::bitstream::tokenize_ac_group_selected;
use super::super::crop::site_is_closed;
use super::super::extraslow_terminal::polish::{
    CrossSsim2, capture_prefilter_edit, probe_reference,
};
use super::super::late_layout::{HALVES, patch_quant, sites};
use super::{
    AcStrategyMap, AdaptiveExchange, Checkpoint, Error, FrameSsim2, FrameState, Frozen, GroupRect,
    GroupTrellisOut, MemoryBudget, Mode2Context, Rect, Region, Result, ScoreScratch, Token,
    check_stop, expand_to_transforms, frame_tokens_observed, group_trellis,
};
use crate::vardct::adaptive_rdo::llf::SourceDcQuantizer;
use crate::vardct::adaptive_rdo::study_arm;

mod chroma;
mod small;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SmallRoster {
    WithoutAligned32,
    WithAligned32,
    Source,
}

impl SmallRoster {
    pub(super) fn from_env() -> Option<Self> {
        match study_arm("IMAZEN_JXLRDO_ADAPTIVE_SMALL")
            .as_deref()
            .and_then(std::ffi::OsStr::to_str)
        {
            Some("source-roster-v1") => Some(Self::WithoutAligned32),
            Some("source-roster-v2") => Some(Self::Source),
            Some("source-priced-v1") => Some(Self::WithAligned32),
            _ => None,
        }
    }
}

type Part = (usize, usize, u8);

#[derive(Clone, Copy)]
enum Variant {
    Half(usize),
    Pair(usize),
    Square,
}

impl Variant {
    fn parts(self) -> impl Iterator<Item = Part> {
        let (first, second) = match self {
            Self::Half(i) => (HALVES[i], None),
            Self::Pair(i) => (HALVES[i], Some(HALVES[i + 1])),
            Self::Square => ((0, 0, RAW_STRATEGY_DCT128X128), None),
        };
        core::iter::once(first).chain(second)
    }

    fn extent(self, site: GroupRect) -> GroupRect {
        match self {
            Self::Half(i) => part_rect(site, HALVES[i]),
            Self::Pair(_) | Self::Square => site,
        }
    }
}

fn part_rect(site: GroupRect, (dx, dy, raw): Part) -> GroupRect {
    GroupRect {
        x: site.x + dx,
        y: site.y + dy,
        w: COVERED_X[raw as usize],
        h: COVERED_Y[raw as usize],
    }
}

fn frozen_bits(frozen: &Frozen<'_>, tokens: &[Token]) -> f32 {
    tokens
        .iter()
        .map(|t| frozen.prices.token_bits(t.context() as usize, t.value))
        .sum()
}

struct GroupRate {
    group: GroupRect,
    bits: f32,
    owner_bits: Vec<f32>,
    tokens: Vec<Token>,
    spans: Vec<core::ops::Range<usize>>,
}

struct TokenEdits {
    tokens: Vec<Token>,
    spans: Vec<(usize, core::ops::Range<usize>)>,
}

#[cfg(test)]
#[test]
fn retained_tokens_follow_current_owners_in_raster_order() {
    let rate = GroupRate {
        group: GroupRect {
            x: 0,
            y: 0,
            w: 3,
            h: 1,
        },
        bits: 0.0,
        owner_bits: vec![0.0; 3],
        tokens: [10, 20, 30, 40]
            .into_iter()
            .map(|value| Token::new(0, value))
            .collect(),
        spans: vec![3..4, 0..0, 2..3],
    };
    assert!(rate.live_tokens().map(|token| token.value).eq([40, 30]));
}

impl GroupRate {
    fn new(frozen: &Frozen<'_>, state: &FrameState<'_>, id: usize) -> Self {
        let group = GroupRect::at(id, frozen.columns, frozen.blocks);
        let mut owner_bits = vec![0.0; group.w * group.h];
        let mut spans = vec![0..0; group.w * group.h];
        let mut start = 0;
        let tokens = frame_tokens_observed(
            id,
            frozen.columns,
            state,
            state.transform_out,
            frozen.coding,
            &frozen.config,
            frozen.blocks,
            |x, y, tokens| {
                let owner = (y - group.y) * group.w + x - group.x;
                owner_bits[owner] = frozen_bits(frozen, tokens);
                let end = start + tokens.len();
                spans[owner] = start..end;
                start = end;
            },
        );
        let bits: f32 = owner_bits.iter().copied().sum();
        Self {
            group,
            bits,
            owner_bits,
            tokens,
            spans,
        }
    }

    // Sum precomputed per-owner bits for unchanged owners and price only
    // newly emitted candidate spans.
    fn candidate_bits(
        &self,
        frozen: &Frozen<'_>,
        layout: &AcStrategyMap,
        edits: &TokenEdits,
    ) -> f32 {
        let mut changed = edits.spans.iter().peekable();
        let mut bits = 0.0_f32;
        for y in 0..self.group.h {
            for x in 0..self.group.w {
                if !layout.is_first(x, y) {
                    continue;
                }
                let owner = y * self.group.w + x;
                if changed.peek().is_some_and(|entry| entry.0 == owner) {
                    let (_, span) = changed.next().expect("changed owner");
                    bits += frozen_bits(frozen, &edits.tokens[span.clone()]);
                } else {
                    bits += self.owner_bits[owner];
                }
            }
        }
        bits
    }

    fn install(
        &mut self,
        frozen: &Frozen<'_>,
        state: &FrameState<'_>,
        bits: f32,
        edits: TokenEdits,
    ) {
        let start = self.tokens.len();
        for (i, span) in edits.spans {
            self.owner_bits[i] = frozen_bits(frozen, &edits.tokens[span.clone()]);
            self.spans[i] = (start + span.start)..(start + span.end);
        }
        self.tokens.extend(edits.tokens);
        self.bits = bits;
        let mut retained = 0;
        for y in 0..self.group.h {
            for x in 0..self.group.w {
                let i = y * self.group.w + x;
                if state
                    .ac_strategy
                    .is_first(self.group.x + x, self.group.y + y)
                {
                    retained += self.spans[i].len();
                } else {
                    self.spans[i] = 0..0;
                    self.owner_bits[i] = 0.0;
                }
            }
        }
        if self.tokens.len() > retained.saturating_mul(2).max(4096) {
            let mut packed = Vec::with_capacity(retained);
            for span in &mut self.spans {
                let start = packed.len();
                packed.extend_from_slice(&self.tokens[span.clone()]);
                *span = start..packed.len();
            }
            self.tokens = packed;
        }
    }

    fn bpp(&self, rect: GroupRect) -> f32 {
        let x = rect.x - self.group.x;
        let y = rect.y - self.group.y;
        let bits: f32 = (y..y + rect.h)
            .map(|row| {
                self.owner_bits[row * self.group.w + x..][..rect.w]
                    .iter()
                    .sum::<f32>()
            })
            .sum();
        bits / (rect.w * rect.h * 64) as f32
    }

    fn live_tokens(&self) -> impl Iterator<Item = &Token> {
        self.spans
            .iter()
            .flat_map(|span| &self.tokens[span.clone()])
    }
}

struct Prepared {
    field: Vec<u8>,
    levels: GroupTrellisOut,
    dc: Vec<LayoutDcCell>,
    bounds: Rect,
    pixels: [Vec<f32>; 3],
    bits: f32,
    rate_edits: TokenEdits,
    parts: Vec<Part>,
    site: GroupRect,
    _memory: crate::budget::BudgetGuard,
}

impl Prepared {
    fn region(&self) -> Region<'_> {
        Region {
            pixels: self.pixels.each_ref().map(Vec::as_slice),
            stride: self.bounds.width(),
            rect: self.bounds,
        }
    }

    fn install(mut self, ctx: &Mode2Context<'_>, state: &mut FrameState<'_>) -> Result<TokenEdits> {
        check_stop(ctx.stop)?;
        let xb = ctx.xsize_blocks;
        for cell in self.dc {
            cell.install(state.transform_out, xb);
        }
        let dc = SourceDcQuantizer::new(state.params);
        for &part in &self.parts {
            let GroupRect { x, y, w, h } = part_rect(self.site, part);
            state.ac_strategy.set(x, y, part.2);
            for by in y..y + h {
                let r = self.levels.rect;
                let start = (by - r.y) * r.w + x - r.x;
                state.quant_field[by * xb + x..][..w].copy_from_slice(&self.field[start..][..w]);
                // A retained owner can still carry rounded DC from an earlier
                // pass. Refresh every cell of the accepted layout, while
                // keeping the exact source samples of unchanged owners.
                for bx in x..x + w {
                    let i = by * xb + bx;
                    let source = state.transform_out.float_dc.each_ref().map(|p| p[i]);
                    for (plane, level) in state
                        .transform_out
                        .quant_dc
                        .iter_mut()
                        .zip(dc.quantize(source))
                    {
                        plane[by][bx] = level;
                    }
                }
            }
        }
        self.levels.swap_into(state.transform_out);
        Ok(self.rate_edits)
    }
}

fn prepare(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    frozen: &Frozen<'_>,
    rate: &GroupRate,
    site: GroupRect,
    extent: GroupRect,
    parts: Vec<Part>,
    incumbent: Region<'_>,
) -> Result<Option<Prepared>> {
    if !site_is_closed(state.ac_strategy, extent.x, extent.y, extent.w, extent.h) {
        return Ok(None);
    }
    let group = rate.group;
    let (xb, yb) = frozen.blocks;
    let _memory = MemoryBudget::reserve_opt(
        ctx.encoder.budget.as_ref(),
        (group.w * group.h * 64 * 3 * 16) as u64,
    )?;
    let mut layout = AcStrategyMap::new_dct8_tile(xb, yb, group.x, group.y, group.w, group.h);
    layout.copy_region_from(
        state.ac_strategy,
        group.x,
        group.y,
        group.x + group.w,
        group.y + group.h,
    );
    let mut field: Vec<_> = (group.y..group.y + group.h)
        .flat_map(|y| {
            state.quant_field[y * xb + group.x..][..group.w]
                .iter()
                .copied()
        })
        .collect();
    let local = |x, y| (y - group.y) * group.w + x - group.x;
    for &part in &parts {
        let rect @ GroupRect { x, y, w, h } = part_rect(site, part);
        let q = patch_quant(state.quant_field, xb, rect, state.params.distance, true);
        layout.set(x, y, part.2);
        for y in y..y + h {
            field[local(x, y)..][..w].fill(q);
        }
    }
    let field_at = |x, y| field[local(x, y)];
    let trellis = group_trellis(
        ctx,
        state,
        &layout,
        frozen.coding,
        &frozen.prices,
        &ctx.knobs,
        [32; 3],
    );
    let mut recode = trellis.quantize_extraslow_delta(
        group,
        extent,
        (ctx.width, ctx.height),
        state.transform_out,
        state.quant_field,
        Some(state.ac_strategy),
        field_at,
        None,
        ctx.stop,
    )?;

    if ctx.trace
        && group.x == 0
        && group.y == 0
        && std::env::var_os("IMAZEN_JXLRDO_VERIFY_QF_CAUSAL").is_some()
    {
        let dense =
            trellis.quantize_extraslow(group, (ctx.width, ctx.height), field_at, ctx.stop)?;
        let causal_dense = recode.to_dense_with_frame(state.transform_out);
        if dense.quant_ac != causal_dense.quant_ac
            || dense.nzeros != causal_dense.nzeros
            || dense.raw_nzeros != causal_dense.raw_nzeros
        {
            return Err(Error::InvalidInput(
                "causal 128-class update disagrees with dense group".into(),
            ));
        }
    }

    let local_layout = layout.rebased_to_origin();
    let row = |y: usize| y * group.w..(y + 1) * group.w;
    let ac = |c: usize, y| recode.ac_row(c, y, state.transform_out);
    let nz = |c: usize, y| &recode.nzeros[c][row(y)];
    let raw_nz = |c: usize, y| &recode.raw_nzeros[c][row(y)];
    let mut spans = Vec::with_capacity(recode.recoded_owners);
    let mut start = 0;
    let tokens = tokenize_ac_group_selected(
        group.w,
        group.h,
        ac,
        nz,
        raw_nz,
        &field,
        &local_layout,
        frozen.coding.contexts,
        frozen.coding.orders,
        frozen.coding.used_orders,
        |x, y| recode.recoded_rows[y] & (1 << x) != 0,
        |x, y, tokens| {
            let end = start + tokens.len();
            spans.push((y * group.w + x, start..end));
            start = end;
        },
    );
    let rate_edits = TokenEdits { tokens, spans };
    let bits = rate.candidate_bits(frozen, &local_layout, &rate_edits);
    if ctx.trace
        && group.x == 0
        && group.y == 0
        && std::env::var_os("IMAZEN_JXLRDO_VERIFY_QF_CAUSAL").is_some()
    {
        let dense = tokenize_ac_group_selected(
            group.w,
            group.h,
            ac,
            nz,
            raw_nz,
            &field,
            &local_layout,
            frozen.coding.contexts,
            frozen.coding.orders,
            frozen.coding.used_orders,
            |_, _| true,
            |_, _, _| {},
        );
        let dense_bits = frozen_bits(frozen, &dense);
        if (bits - dense_bits).abs() > 0.05 {
            return Err(Error::InvalidInput(
                "cached ExtraSlow layout prices disagree with dense group".into(),
            ));
        }
    }
    let d = recode.dirty;
    let (x, y, right, bottom) = expand_to_transforms(
        &local_layout,
        d.x - group.x,
        d.y - group.y,
        d.x + d.w - group.x,
        d.y + d.h - group.y,
        group.w,
        group.h,
    );
    let rect = GroupRect {
        x: x + group.x,
        y: y + group.y,
        w: right - x,
        h: bottom - y,
    };
    let coeff_at = |c: usize, x, y| recode.quant_ac_at(c, x, y, state.transform_out);
    let changed =
        |owner: GroupRect| recode.recoded_rows[owner.y - group.y] & (1 << (owner.x - group.x)) != 0;
    let (bounds, pixels) =
        capture_prefilter_edit(ctx, &trellis, rect, field_at, coeff_at, incumbent, changed)?;
    #[cfg(feature = "__internals")]
    if ctx.trace
        && group.x == 0
        && group.y == 0
        && std::env::var_os("IMAZEN_JXLRDO_VERIFY_QF_CAUSAL").is_some()
    {
        use super::super::extraslow_terminal::polish::{capture_region, prefilter_rgb};
        let (_, dense) = capture_region(ctx, &trellis, rect, field_at, coeff_at)?;
        if !pixels
            .iter()
            .zip(prefilter_rgb(dense))
            .all(|(sparse, dense)| {
                sparse
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(dense.iter().map(|v| v.to_bits()))
            })
        {
            return Err(Error::InvalidInput(
                "cached ExtraSlow layout pixels disagree with dense reconstruction".into(),
            ));
        }
    }
    let field = (rect.y..rect.y + rect.h)
        .flat_map(|y| field[local(rect.x, y)..][..rect.w].iter().copied())
        .collect();
    Ok(Some(Prepared {
        field,
        dc: core::mem::take(&mut recode.layout_dc),
        levels: recode.restrict_with_frame(rect, state.transform_out),
        bounds,
        pixels,
        bits,
        rate_edits,
        parts,
        site,
        _memory,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    frozen: &Frozen<'_>,
    mut frame: Option<&mut FrameSsim2<'_>>,
    exchange: AdaptiveExchange,
    initial_bits: f64,
    mut existing_cross: Option<CrossSsim2>,
    shared_reference: Option<&super::super::extraslow_terminal::polish::PreparedReference>,
    small_trials: Option<(
        SmallRoster,
        &[super::super::super::adaptive_rdo::layout::TileTrial],
    )>,
) -> Result<bool> {
    let count = frozen.columns * frozen.blocks.1.div_ceil(super::GROUP_DIM_IN_BLOCKS);
    let groups: Vec<_> = (0..count)
        .map(|i| {
            sites::sites(GroupRect::at(i, frozen.columns, frozen.blocks), false).collect::<Vec<_>>()
        })
        .collect();
    let rounds = groups.iter().map(Vec::len).max().unwrap_or(0);
    let rate_memory =
        MemoryBudget::reserve_opt(ctx.encoder.budget.as_ref(), ctx.n_vis as u64 * 48)?;
    let mut rates = crate::parallel::parallel_map(count, |i| {
        check_stop(ctx.stop)?;
        Ok::<_, Error>(GroupRate::new(frozen, state, i))
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let mut bits = initial_bits as f32;
    let use_cross = existing_cross.is_none()
        && std::env::var_os("IMAZEN_JXLRDO_ADAPTIVE_128_METRIC")
            .is_some_and(|arm| arm == "cross-v1");
    let _cross_memory = MemoryBudget::reserve_opt(
        ctx.encoder.budget.as_ref(),
        if use_cross { ctx.n_vis as u64 * 128 } else { 0 },
    )?;
    let mut prepared_cross = use_cross
        .then(|| {
            let pixels = frame.as_deref().expect("frame judge").pixels();
            if let Some(reference) = shared_reference {
                CrossSsim2::new(reference, pixels)
            } else {
                CrossSsim2::new(&probe_reference(ctx)?, pixels)
            }
        })
        .transpose()?;
    let mut cross = existing_cross.as_mut().or(prepared_cross.as_mut());
    let loss = cross.as_deref().map_or_else(
        || {
            exchange
                .loss
                .measure(frame.as_deref().expect("frame or cross judge"))
        },
        |p| f64::from(p.deficit()),
    );
    let mut merit = exchange.merit(loss, f64::from(bits));
    let mut score = ScoreScratch::default();
    let mut checkpoint = Checkpoint::default();
    let mut accepted = 0;
    let mut tried = 0;
    for pass in 0..rounds {
        let active: Vec<(usize, GroupRect)> = groups
            .iter()
            .enumerate()
            .filter_map(|(id, sites)| sites.get(pass).map(|&site| (id, site)))
            .collect();
        if active.is_empty() {
            continue;
        }
        // Wave 1: prepare all four half-variants for all active groups in parallel.
        let half_prepared = {
            let ctx_ref: &Mode2Context<'_> = ctx;
            let state_ref: &FrameState<'_> = state;
            let incumbent = cross.as_deref().map_or_else(
                || frame.as_deref().expect("frame or cross judge").pixels(),
                CrossSsim2::pixels,
            );
            crate::parallel::parallel_map(active.len(), |idx| {
                let (id, site) = active[idx];
                let rate = &rates[id];
                let mut out: [Option<Prepared>; 4] = [None, None, None, None];
                for i in 0..4 {
                    check_stop(ctx_ref.stop)?;
                    let variant = Variant::Half(i);
                    let extent = variant.extent(site);
                    if rate.bpp(extent) > 1.0 {
                        continue;
                    }
                    out[i] = prepare(
                        ctx_ref,
                        state_ref,
                        frozen,
                        rate,
                        site,
                        extent,
                        variant.parts().collect(),
                        incumbent,
                    )?;
                }
                Ok::<_, Error>(out)
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?
        };
        let mut halves_ok = vec![[false; 4]; active.len()];
        let mut bests: Vec<Option<(Prepared, f32)>> = (0..active.len()).map(|_| None).collect();
        let mut followups: Vec<(usize, usize, GroupRect, Vec<Variant>)> = Vec::new();
        for (idx, ((id, site), prepared_halves)) in
            active.iter().copied().zip(half_prepared).enumerate()
        {
            let rate = &rates[id];
            let mut best_merit = merit;
            for (i, candidate) in prepared_halves.into_iter().enumerate() {
                let Some(candidate) = candidate else {
                    continue;
                };
                let loss = quote(
                    ctx,
                    frame.as_deref(),
                    cross.as_deref_mut(),
                    &candidate,
                    &mut score,
                    exchange,
                )?;
                let next = exchange.merit(loss, f64::from(bits + candidate.bits - rate.bits));
                halves_ok[idx][i] = next > merit;
                if next > best_merit + 1e-7 {
                    bests[idx] = Some((candidate, next));
                    best_merit = next;
                }
                tried += 1;
            }
            let h = halves_ok[idx];
            let mut extra = Vec::new();
            if h[0] && h[1] {
                extra.push(Variant::Pair(0));
            }
            if h[2] && h[3] {
                extra.push(Variant::Pair(2));
            }
            if h.into_iter().any(core::convert::identity) {
                extra.push(Variant::Square);
            }
            if !extra.is_empty() {
                followups.push((idx, id, site, extra));
            }
        }
        // Wave 2: prepare unlocked Pair/Square variants across groups in parallel.
        if !followups.is_empty() {
            let followup_prepared = {
                let ctx_ref: &Mode2Context<'_> = ctx;
                let state_ref: &FrameState<'_> = state;
                let incumbent = cross.as_deref().map_or_else(
                    || frame.as_deref().expect("frame or cross judge").pixels(),
                    CrossSsim2::pixels,
                );
                crate::parallel::parallel_map(followups.len(), |fidx| {
                    let (_, id, site, ref variants) = followups[fidx];
                    let rate = &rates[id];
                    let mut out = Vec::with_capacity(variants.len());
                    for &variant in variants {
                        check_stop(ctx_ref.stop)?;
                        let extent = variant.extent(site);
                        if rate.bpp(extent) > 1.0 {
                            continue;
                        }
                        if let Some(candidate) = prepare(
                            ctx_ref,
                            state_ref,
                            frozen,
                            rate,
                            site,
                            extent,
                            variant.parts().collect(),
                            incumbent,
                        )? {
                            out.push(candidate);
                        }
                    }
                    Ok::<_, Error>(out)
                })
                .into_iter()
                .collect::<Result<Vec<_>>>()?
            };
            for ((idx, id, _, _), candidates) in followups.into_iter().zip(followup_prepared) {
                let rate = &rates[id];
                let mut best_merit = bests[idx].as_ref().map_or(merit, |&(_, m)| m);
                for candidate in candidates {
                    let loss = quote(
                        ctx,
                        frame.as_deref(),
                        cross.as_deref_mut(),
                        &candidate,
                        &mut score,
                        exchange,
                    )?;
                    let next = exchange.merit(loss, f64::from(bits + candidate.bits - rate.bits));
                    if next > best_merit + 1e-7 {
                        bests[idx] = Some((candidate, next));
                        best_merit = next;
                    }
                    tried += 1;
                }
            }
        }
        let winners: Vec<(usize, Prepared, f32)> = active
            .into_iter()
            .zip(bests)
            .filter_map(|((id, _), best)| best.map(|(w, m)| (id, w, m)))
            .collect();
        let mut any_committed = false;
        for (id, winner, quoted_merit) in winners {
            let previous = rates[id].bits;
            let next_bits = bits + winner.bits - previous;
            let group_bits = winner.bits;
            let site = winner.site;
            let trace_parts = ctx.trace.then(|| winner.parts.clone());
            if let Some((next_merit, edits)) = try_commit(
                ctx,
                state,
                frame.as_deref_mut(),
                cross.as_deref_mut(),
                winner,
                next_bits,
                merit,
                (!any_committed).then_some(quoted_merit),
                exchange,
                &mut score,
                &mut checkpoint,
            )? {
                if let Some(parts) = trace_parts {
                    eprintln!(
                        "adaptive_source_128_keep x={} y={} parts={:?}",
                        site.x, site.y, parts
                    );
                }
                rates[id].install(frozen, state, group_bits, edits);
                bits = next_bits;
                merit = next_merit;
                accepted += 1;
                any_committed = true;
            }
        }
    }
    if ctx.trace {
        eprintln!(
            "adaptive_source_128 tried={tried} accepted={accepted} bits={initial_bits:.3}->{bits:.3}"
        );
    }
    let small_changed = if let Some((roster, trials)) = small_trials {
        small::apply(
            ctx, state, frozen, frame, exchange, cross, &mut rates, roster, trials,
        )?
    } else {
        false
    };
    drop(prepared_cross);
    drop(existing_cross);
    drop(rates);
    drop(rate_memory);
    let chroma_changed = if study_arm("IMAZEN_JXLRDO_ADAPTIVE_QM")
        .as_deref()
        .is_some_and(|arm| arm == "source-priced-v1")
    {
        chroma::apply(ctx, state, frozen, exchange, shared_reference)?
    } else {
        false
    };
    Ok(accepted != 0 || small_changed || chroma_changed)
}

#[allow(clippy::too_many_arguments)]
fn try_commit(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    frame: Option<&mut FrameSsim2<'_>>,
    cross: Option<&mut CrossSsim2>,
    winner: Prepared,
    next_bits: f32,
    merit: f32,
    first_winner_merit: Option<f32>,
    exchange: AdaptiveExchange,
    scratch: &mut ScoreScratch,
    checkpoint: &mut Checkpoint,
) -> Result<Option<(f32, TokenEdits)>> {
    ctx.budget
        .record_crop_eval(winner.bounds.width() * winner.bounds.height(), None);
    if let Some(cross) = cross {
        if let Some(known_merit) = first_winner_merit {
            // No earlier winner has modified `reference` in this round, so the
            // selection quote already proved `known_merit > merit + 1e-7`.
            cross.install(winner.region(), ctx.stop)?;
            return Ok(Some((known_merit, winner.install(ctx, state)?)));
        }
        let (d, kept) = cross.try_install(winner.region(), ctx.stop, |d| {
            exchange.merit(f64::from(d), f64::from(next_bits)) > merit + 1e-7
        })?;
        if kept {
            let next_merit = exchange.merit(f64::from(d), f64::from(next_bits));
            return Ok(Some((next_merit, winner.install(ctx, state)?)));
        }
        return Ok(None);
    }
    let frame = frame.expect("frame or cross judge");
    let pixels = winner.region();
    let sum = frame.score_region_weighted_sum(pixels, scratch, ctx.stop)?;
    let loss = exchange.loss.map_weighted_sum(sum);
    let next_merit = exchange.merit(loss, f64::from(next_bits));
    if next_merit > merit + 1e-7 {
        frame.apply_quoted_score(pixels, loss, checkpoint, ctx.stop, |f| {
            exchange.loss.measure(f)
        })?;
        frame.keep(checkpoint);
        Ok(Some((next_merit, winner.install(ctx, state)?)))
    } else {
        Ok(None)
    }
}

fn quote(
    ctx: &mut Mode2Context<'_>,
    frame: Option<&FrameSsim2<'_>>,
    cross: Option<&mut CrossSsim2>,
    candidate: &Prepared,
    scratch: &mut ScoreScratch,
    exchange: AdaptiveExchange,
) -> Result<f64> {
    let pixels = candidate.region();
    let loss = if let Some(cross) = cross {
        f64::from(cross.quote(pixels, ctx.stop)?)
    } else {
        let frame = frame.expect("frame or cross judge");
        let sum = frame.score_region_weighted_sum(pixels, scratch, ctx.stop)?;
        exchange.loss.map_weighted_sum(sum)
    };
    ctx.budget
        .record_crop_eval(candidate.bounds.width() * candidate.bounds.height(), None);
    Ok(loss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipes_cover_both_rectangular_orientations_and_the_square() {
        let site = GroupRect {
            x: 16,
            y: 32,
            w: 16,
            h: 16,
        };
        for variant in [Variant::Pair(0), Variant::Pair(2), Variant::Square] {
            let mut coverage = [0; 16 * 16];
            for part in variant.parts() {
                let r = part_rect(site, part);
                for y in r.y - site.y..r.y - site.y + r.h {
                    for x in r.x - site.x..r.x - site.x + r.w {
                        coverage[y * 16 + x] += 1;
                    }
                }
            }
            assert_eq!(coverage, [1; 16 * 16]);
        }
        for (i, (w, h)) in [(8, 16), (8, 16), (16, 8), (16, 8)].into_iter().enumerate() {
            let r = Variant::Half(i).extent(site);
            assert_eq!((r.w, r.h), (w, h));
        }
    }
}
