// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::super::super::super::ac_strategy::{
    NUM_RAW_STRATEGIES, RAW_STRATEGY_AFV0, RAW_STRATEGY_AFV1, RAW_STRATEGY_AFV2, RAW_STRATEGY_AFV3,
    RAW_STRATEGY_DCT4X4, RAW_STRATEGY_DCT4X8, RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT8X4,
    RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT8X32, RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT16X16,
    RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X8, RAW_STRATEGY_DCT32X16, RAW_STRATEGY_DCT32X32,
    STRATEGY_CODE_LUT,
};
use super::super::super::super::adaptive_rdo::layout::TileTrial;
use super::super::super::super::coeff_order::STRATEGY_TO_BUCKET;
use super::super::super::super::quant::matrix_slot_mask;
use super::{
    AcStrategyMap, AdaptiveExchange, COVERED_X, COVERED_Y, Checkpoint, CrossSsim2, FrameSsim2,
    FrameState, Frozen, GroupRate, GroupRect, Mode2Context, Part, Result, ScoreScratch,
    SmallRoster, check_stop, prepare, quote, site_is_closed, try_commit,
};

fn tiling(raw: u8, side: usize) -> Vec<Part> {
    let (w, h) = (COVERED_X[raw as usize], COVERED_Y[raw as usize]);
    (0..side)
        .step_by(h)
        .flat_map(|y| (0..side).step_by(w).map(move |x| (x, y, raw)))
        .collect()
}

fn present(map: &AcStrategyMap) -> [bool; NUM_RAW_STRATEGIES] {
    let mut used = [false; NUM_RAW_STRATEGIES];
    for y in 0..map.ysize_blocks {
        for x in 0..map.xsize_blocks {
            if map.is_first(x, y) {
                used[map.raw_strategy(x, y) as usize] = true;
            }
        }
    }
    let class = |raw: usize| {
        let slot = matrix_slot_mask(raw as u8);
        let order = STRATEGY_TO_BUCKET[STRATEGY_CODE_LUT[raw] as usize];
        (slot, order)
    };
    core::array::from_fn(|raw| {
        used[raw]
            || (class(raw).0 != 0
                && used
                    .iter()
                    .enumerate()
                    .any(|(o, &set)| set && class(o) == class(raw)))
    })
}

#[derive(Clone, Copy)]
struct Site {
    rect: GroupRect,
    proposal: Option<usize>,
}

fn sites(
    group: GroupRect,
    group_id: usize,
    columns: usize,
    aligned32: bool,
    trials: impl Iterator<Item = (usize, GroupRect)>,
) -> Vec<Site> {
    let mut sites = Vec::new();
    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        for dy in (y..group.h.saturating_sub(1)).step_by(2) {
            for dx in (x..group.w.saturating_sub(1)).step_by(2) {
                // An odd origin is legal only inside a single 64px CfL tile.
                if dx % 8 != 7 && dy % 8 != 7 {
                    sites.push(Site {
                        rect: GroupRect {
                            x: group.x + dx,
                            y: group.y + dy,
                            w: 2,
                            h: 2,
                        },
                        proposal: None,
                    });
                }
            }
        }
    }
    if aligned32 {
        for dy in (0..group.h / 4 * 4).step_by(4) {
            for dx in (0..group.w / 4 * 4).step_by(4) {
                sites.push(Site {
                    rect: GroupRect {
                        x: group.x + dx,
                        y: group.y + dy,
                        w: 4,
                        h: 4,
                    },
                    proposal: None,
                });
            }
        }
    }
    let edge = super::super::GROUP_DIM_IN_BLOCKS;
    for (i, rect) in trials {
        if rect.y / edge * columns + rect.x / edge == group_id {
            sites.push(Site {
                rect,
                proposal: Some(i),
            });
        }
    }
    sites
}

fn differs(layout: &AcStrategyMap, rect: GroupRect, parts: &[Part]) -> bool {
    !parts.is_empty()
        && parts.iter().any(|&(dx, dy, raw)| {
            let (x, y) = (rect.x + dx, rect.y + dy);
            !layout.is_first(x, y) || layout.raw_strategy(x, y) != raw
        })
}

fn sharp_edge_1x1_sites(
    ctx: &Mode2Context<'_>,
    layout: &AcStrategyMap,
    group: GroupRect,
) -> Vec<Site> {
    let mut scored: Vec<(f32, GroupRect)> = Vec::new();
    let y_plane = ctx.xyb_y;
    let stride = ctx.padded_width;
    for by in group.y..group.y + group.h {
        let py0 = by * 8;
        let h = (ctx.height.saturating_sub(py0)).min(8);
        if h < 2 {
            continue;
        }
        for bx in group.x..group.x + group.w {
            if !layout.is_first(bx, by)
                || layout.covered_blocks_x(bx, by) != 1
                || layout.covered_blocks_y(bx, by) != 1
            {
                continue;
            }
            let px0 = bx * 8;
            let w = (ctx.width.saturating_sub(px0)).min(8);
            if w < 2 {
                continue;
            }
            let mut max_step = 0.0f32;
            for dy in 0..h {
                let row = (py0 + dy) * stride + px0;
                for dx in 0..w {
                    let v = y_plane[row + dx];
                    if dx + 1 < w {
                        max_step = max_step.max((y_plane[row + dx + 1] - v).abs());
                    }
                    if dy + 1 < h {
                        max_step = max_step.max((y_plane[row + stride + dx] - v).abs());
                    }
                }
            }
            if max_step >= 0.08 {
                scored.push((
                    max_step,
                    GroupRect {
                        x: bx,
                        y: by,
                        w: 1,
                        h: 1,
                    },
                ));
            }
        }
    }
    scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.y.cmp(&b.1.y))
            .then_with(|| a.1.x.cmp(&b.1.x))
    });
    scored.truncate(16);
    scored
        .into_iter()
        .map(|(_, rect)| Site {
            rect,
            proposal: None,
        })
        .collect()
}

pub(super) fn apply(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    frozen: &Frozen<'_>,
    mut frame: Option<&mut FrameSsim2<'_>>,
    exchange: AdaptiveExchange,
    mut cross: Option<&mut CrossSsim2>,
    rates: &mut [GroupRate],
    roster: SmallRoster,
    trials: &[TileTrial],
) -> Result<bool> {
    let used = present(state.ac_strategy);
    let shapes16 = [
        RAW_STRATEGY_DCT8,
        RAW_STRATEGY_DCT16X16,
        RAW_STRATEGY_DCT16X8,
        RAW_STRATEGY_DCT8X16,
    ];
    let shapes32 = [
        RAW_STRATEGY_DCT16X16,
        RAW_STRATEGY_DCT32X32,
        RAW_STRATEGY_DCT32X16,
        RAW_STRATEGY_DCT16X32,
        RAW_STRATEGY_DCT32X8,
        RAW_STRATEGY_DCT8X32,
    ];
    let shapes8 = [
        RAW_STRATEGY_DCT8,
        RAW_STRATEGY_DCT4X4,
        RAW_STRATEGY_DCT4X8,
        RAW_STRATEGY_DCT8X4,
        RAW_STRATEGY_AFV0,
        RAW_STRATEGY_AFV1,
        RAW_STRATEGY_AFV2,
        RAW_STRATEGY_AFV3,
    ];
    let family8: Vec<_> = shapes8
        .into_iter()
        .filter(|&raw| raw == RAW_STRATEGY_DCT8 || used[raw as usize])
        .map(|raw| vec![(0, 0, raw)])
        .collect();
    let family16: Vec<_> = shapes16
        .into_iter()
        .filter(|&raw| raw == RAW_STRATEGY_DCT8 || used[raw as usize])
        .map(|raw| tiling(raw, 2))
        .collect();
    let family32: Vec<_> = shapes32
        .into_iter()
        .filter(|&raw| used[raw as usize])
        .map(|raw| tiling(raw, 4))
        .collect();
    let proposals: Vec<_> = trials
        .iter()
        .map(|trial| {
            let (x, y) = trial.origin;
            trial
                .owners()
                .filter_map(|(bx, by, raw)| used[raw as usize].then_some((bx - x, by - y, raw)))
                .collect::<Vec<_>>()
        })
        .collect();
    // ExtraSlow admits aligned 32px sites when the frame has eligible
    // transforms, and removes out-of-roster DP proposals before numbering
    // rounds. Keep the previous study combinations for reproducibility.
    let aligned32 = match roster {
        SmallRoster::WithoutAligned32 => false,
        SmallRoster::WithAligned32 => true,
        SmallRoster::Source => !family32.is_empty(),
    };
    let strict_proposals = roster != SmallRoster::WithAligned32;
    let rosters: Vec<_> = rates
        .iter()
        .enumerate()
        .map(|(i, rate)| {
            let dp_sites = trials.iter().enumerate().filter_map(|(id, trial)| {
                if strict_proposals && !trial.owners().all(|(_, _, raw)| used[raw as usize]) {
                    return None;
                }
                let (x, y) = trial.origin;
                let (w, h) = trial.shape;
                Some((id, GroupRect { x, y, w, h }))
            });
            let mut group_sites = sites(rate.group, i, frozen.columns, aligned32, dp_sites);
            if family8.len() > 1 && (1.5..=3.0).contains(&state.params.distance) {
                group_sites.extend(sharp_edge_1x1_sites(ctx, state.ac_strategy, rate.group));
            }
            group_sites
        })
        .collect();
    let rounds = rosters.iter().map(Vec::len).max().unwrap_or(0);
    // Reprice the frame at the small-layout boundary using the live
    // tokens retained by the 128-class search.
    let mut adaptive = frozen.prices.empty_adaptive_rate();
    for rate in rates.iter() {
        check_stop(ctx.stop)?;
        frozen
            .prices
            .add_adaptive_tokens(&mut adaptive, rate.live_tokens());
    }
    let mut bits = adaptive.bits();
    let loss = cross.as_deref().map_or_else(
        || {
            exchange
                .loss
                .measure(frame.as_deref().expect("frame or cross judge"))
        },
        |p| f64::from(p.deficit()),
    );
    let mut merit = exchange.merit(loss, f64::from(bits));
    let mut quote_scratch = ScoreScratch::default();
    let mut checkpoint = Checkpoint::default();
    let mut tried = 0;
    let mut accepted = 0;
    for local in 0..rounds {
        let jobs: Vec<(usize, GroupRect, &[Vec<Part>])> = rosters
            .iter()
            .enumerate()
            .filter_map(|(i, cells)| {
                let site = cells.get(local)?;
                let rect = site.rect;
                if !site_is_closed(state.ac_strategy, rect.x, rect.y, rect.w, rect.h) {
                    return None;
                }
                let parts = if let Some(pid) = site.proposal {
                    let full = proposals[pid]
                        .iter()
                        .map(|&(_, _, raw)| COVERED_X[raw as usize] * COVERED_Y[raw as usize])
                        .sum::<usize>();
                    if full != rect.w * rect.h {
                        return None;
                    }
                    core::slice::from_ref(&proposals[pid])
                } else if rect.w == 1 && rect.h == 1 {
                    &family8[..]
                } else if rect.w == 2 {
                    &family16[..]
                } else {
                    &family32[..]
                };
                Some((i, rect, parts))
            })
            .collect();
        if jobs.is_empty() {
            continue;
        }
        // Prepare all candidate variants for every active group in this round
        // in parallel; arbitration below visits groups in deterministic raster
        // order on the single incremental metric state.
        let prepared_groups = {
            let ctx_ref: &Mode2Context<'_> = ctx;
            let state_ref: &FrameState<'_> = state;
            let incumbent = cross.as_deref().map_or_else(
                || frame.as_deref().expect("frame or cross judge").pixels(),
                CrossSsim2::pixels,
            );
            crate::parallel::parallel_map(jobs.len(), |j| {
                let (i, rect, parts_list) = jobs[j];
                let mut candidates = Vec::with_capacity(parts_list.len());
                for parts in parts_list {
                    check_stop(ctx_ref.stop)?;
                    if !differs(state_ref.ac_strategy, rect, parts) {
                        continue;
                    }
                    if let Some(candidate) = prepare(
                        ctx_ref,
                        state_ref,
                        frozen,
                        &rates[i],
                        rect,
                        rect,
                        parts.clone(),
                        incumbent,
                    )? {
                        candidates.push(candidate);
                    }
                }
                Ok::<_, crate::error::Error>(candidates)
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?
        };
        let mut winners = Vec::new();
        for ((i, _, _), candidates) in jobs.into_iter().zip(prepared_groups) {
            let mut best = None;
            let mut best_merit = merit;
            for candidate in candidates {
                let d = quote(
                    ctx,
                    frame.as_deref(),
                    cross.as_deref_mut(),
                    &candidate,
                    &mut quote_scratch,
                    exchange,
                )?;
                let j = exchange.merit(d, f64::from(bits + candidate.bits - rates[i].bits));
                if j > best_merit + 1e-7 {
                    best = Some((candidate, j));
                    best_merit = j;
                }
                tried += 1;
            }
            if let Some((winner, winner_merit)) = best {
                winners.push((i, winner, winner_merit));
            }
        }
        let mut any_committed = false;
        for (i, winner, quoted_merit) in winners {
            let next = bits + winner.bits - rates[i].bits;
            let group_bits = winner.bits;
            if let Some((next_merit, edits)) = try_commit(
                ctx,
                state,
                frame.as_deref_mut(),
                cross.as_deref_mut(),
                winner,
                next,
                merit,
                (!any_committed).then_some(quoted_merit),
                exchange,
                &mut quote_scratch,
                &mut checkpoint,
            )? {
                rates[i].install(frozen, state, group_bits, edits);
                bits = next;
                merit = next_merit;
                accepted += 1;
                any_committed = true;
            }
        }
    }
    if ctx.trace {
        eprintln!(
            "adaptive_source_small rounds={rounds} tried={tried} accepted={accepted} bits={bits:.3}"
        );
    }
    Ok(accepted != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn offset_rounds_admit_exactly_the_closed_grid_origins() {
        let group = GroupRect {
            x: 32,
            y: 32,
            w: 10,
            h: 10,
        };
        let found = sites(group, 3, 2, true, core::iter::empty());
        let quads: Vec<_> = found.iter().filter(|s| s.rect.w == 2).collect();
        assert_eq!(quads.len(), 64);
        assert!(quads.iter().all(|s| s.rect.x % 8 != 7 && s.rect.y % 8 != 7));
        assert_eq!((quads[0].rect.x, quads[0].rect.y), (32, 32));
        assert_eq!((quads[25].rect.x, quads[25].rect.y), (33, 32));
        assert_eq!(found.iter().filter(|s| s.rect.w == 4).count(), 4);
        let source = sites(group, 3, 2, false, core::iter::empty());
        assert_eq!(source.len(), 64);
        assert!(
            source
                .iter()
                .all(|site| site.rect.w == 2 && site.rect.h == 2)
        );
    }

    #[test]
    fn transposes_share_the_settled_matrix_and_scan_class() {
        let mut map = AcStrategyMap::new_dct8(4, 4);
        map.set(0, 0, RAW_STRATEGY_DCT16X8);
        let present = present(&map);
        assert!(present[RAW_STRATEGY_DCT8X16 as usize]);
        assert!(!present[RAW_STRATEGY_DCT16X16 as usize]);
        assert_eq!(tiling(RAW_STRATEGY_DCT32X8, 4).len(), 4);
    }
}
