// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Attribute a measured one-step AC gain to the incumbent's pooled error.
//! The same single-pass tokenizer supplies the price at each transform owner.
//! This only nominates regions. The live frame judge still verifies every move.

use super::super::super::bitstream::tokenize_ac_group_observed;
use super::super::super::ssim2_rdo::Ssim2Scratch;
use super::super::super::transform::GroupTransformResult;
use super::{
    BLOCK_DIM, FrameDctCache, FrameSsim2, FrameState, Frozen, GroupRect, IqaObjective,
    MAX_MOVES_PER_FRAME, MAX_PER_GROUP, MemoryBudget, Mode2Context, Move, MoveKind, RankedMoves,
    Rect, Result, Ssim2Ref, TransformOutput, check_stop, sites, token_prices,
};
#[cfg(feature = "adaptive-rdo-polish")]
use crate::vardct::adaptive_rdo::study_arm;

pub(super) fn enabled() -> bool {
    std::env::var_os("IMAZEN_JXLRDO_QF_NOMINATIONS").is_some_and(|s| s == "measured-v1")
}

type ProbeMetric<'a> = dyn FnMut(super::Region<'_>) -> Result<Option<f32>> + 'a;
#[cfg(feature = "adaptive-rdo-polish")]
type CrossReference = super::super::extraslow_terminal::polish::PreparedReference;
#[cfg(not(feature = "adaptive-rdo-polish"))]
type CrossReference = ();
#[cfg(feature = "adaptive-rdo-polish")]
type CrossSlopes = super::super::extraslow_terminal::CrossSlopes;
#[cfg(not(feature = "adaptive-rdo-polish"))]
type CrossSlopes = ();
#[cfg(feature = "adaptive-rdo-polish")]
type CvProbe = super::super::extraslow_terminal::polish::CvProbe;
#[cfg(not(feature = "adaptive-rdo-polish"))]
type CvProbe = ();

struct Probe {
    loss: f64,
    weighted_sum: f64,
    cross_deficit: Option<f32>,
    #[cfg(feature = "adaptive-rdo-polish")]
    cross_cv_loss: Option<f32>,
    veto_loss: Option<f32>,
    field: Vec<u8>,
    group_owner_bits: Vec<Vec<f64>>,
    tile_loss: Vec<f64>,
    #[cfg(feature = "adaptive-rdo")]
    adaptive_groups: Vec<Option<super::AdaptiveAcRate>>,
}

impl Probe {
    fn bits(&self) -> f64 {
        self.group_owner_bits.iter().flatten().sum()
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn nominate(
    ctx: &mut Mode2Context<'_>,
    state: &FrameState<'_>,
    objective: &IqaObjective,
    reference: &Ssim2Ref,
    frame: &FrameSsim2<'_>,
    frozen: &Frozen<'_>,
    initial_bits: f64,
    groups: usize,
) -> Result<Option<Vec<Vec<Move>>>> {
    let budget = ctx.encoder.budget.as_ref();
    let mass = frame.region_deficit(Rect::full(ctx.width, ctx.height));
    let slope = objective.ssim2_slope;
    if !valid_positive(mass) || !valid_positive(slope) {
        return Ok(None);
    }

    let _working = MemoryBudget::reserve_opt(budget, 64 * ctx.padded_n as u64)?;
    let cache = FrameDctCache::prepare(
        [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b],
        ctx.padded_width,
        frozen.blocks,
        state.ac_strategy,
        ctx.encoder.source_dct(),
        budget,
        ctx.stop,
    )?;
    let mut scratch = Some(
        ctx.ssim2_scratch
            .take()
            .unwrap_or_else(|| Ssim2Scratch::new(ctx.width, ctx.height)),
    );
    let (xb, yb) = frozen.blocks;
    let mut probe = TransformOutput::new_ac_probe(xb, yb, budget)?;
    let result = (|| {
        let plain = evaluate(
            ctx,
            state,
            Some(reference),
            frozen,
            groups,
            false,
            &cache,
            &mut probe,
            &mut scratch,
            None,
            &mut None,
            &mut |_| Ok(None),
        )?;
        let fine = evaluate(
            ctx,
            state,
            Some(reference),
            frozen,
            groups,
            true,
            &cache,
            &mut probe,
            &mut scratch,
            None,
            &mut None,
            &mut |_| Ok(None),
        )?;
        Ok::<_, crate::error::Error>((plain, fine))
    })();
    if let Some(scratch) = scratch {
        ctx.ssim2_scratch = Some(scratch);
    }
    let (plain, fine) = result?;
    let gain = plain.loss - fine.loss;
    let rate_change = fine.bits() - plain.bits();
    if !valid_positive(gain) || !valid_positive(rate_change) {
        if ctx.trace {
            eprintln!(
                "spatial_qf_marginals fallback=nonseparating quality={gain:.8} bits={rate_change:.3}"
            );
        }
        return Ok(None);
    }

    let ranked = rank(
        ctx,
        state,
        frame,
        frozen,
        &plain,
        &fine,
        Ranking {
            gain,
            slope,
            mass,
            reference_bits: initial_bits,
            limit: MAX_MOVES_PER_FRAME,
            min_net: 0.0,
            rate_units: true,
            per_group_limit: MAX_PER_GROUP,
        },
    )?;
    let mut nominations = vec![Vec::new(); groups];
    for movement in ranked {
        nominations[movement.group].push(movement);
    }
    Ok(Some(nominations))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn nominate_adaptive(
    ctx: &mut Mode2Context<'_>,
    state: &FrameState<'_>,
    reference: Option<&Ssim2Ref>,
    frame: Option<&FrameSsim2<'_>>,
    frozen: &Frozen<'_>,
    initial_bits: f64,
    incumbent_ac_bits: f64,
    groups: usize,
    loss: super::AdaptiveLoss,
    shared_cross: Option<&CrossReference>,
) -> Result<(f32, Option<f32>, Option<CrossSlopes>, Vec<Move>)> {
    let mass = frame.map_or(1.0, |f| f.region_deficit(Rect::full(ctx.width, ctx.height)));
    if !valid_positive(mass) {
        return Ok((0.0, None, None, Vec::new()));
    }
    let budget = ctx.encoder.budget.as_ref();
    let _working = MemoryBudget::reserve_opt(budget, 64 * ctx.padded_n as u64)?;
    let cache = FrameDctCache::prepare(
        [ctx.xyb_x, ctx.xyb_y, ctx.xyb_b],
        ctx.padded_width,
        frozen.blocks,
        state.ac_strategy,
        ctx.encoder.source_dct(),
        budget,
        ctx.stop,
    )?;
    let (xb, yb) = frozen.blocks;
    let mut probe = TransformOutput::new_ac_probe(xb, yb, budget)?;
    #[cfg(feature = "adaptive-rdo-cvvdp")]
    let need_frame_cvvdp = frozen.coding.contexts.is_extraslow_price_map() && {
        #[cfg(feature = "adaptive-rdo-polish")]
        {
            !super::super::extraslow_terminal::use_polish()
        }
        #[cfg(not(feature = "adaptive-rdo-polish"))]
        {
            true
        }
    };
    #[cfg(feature = "adaptive-rdo-cvvdp")]
    let mut cvvdp = if need_frame_cvvdp {
        match super::super::extraslow_terminal::FrameCvvdp::new(
            ctx.linear_rgb,
            ctx.width,
            ctx.height,
            budget,
        ) {
            Ok(metric) => Some(metric),
            Err(crate::error::Error::AllocationLimit { .. }) => None,
            Err(error) => return Err(error),
        }
    } else {
        None
    };
    #[cfg(feature = "adaptive-rdo-cvvdp")]
    let mut observe =
        |image: super::Region<'_>| cvvdp.as_mut().map(|metric| metric.loss(image)).transpose();
    #[cfg(not(feature = "adaptive-rdo-cvvdp"))]
    let mut observe = |_: super::Region<'_>| Ok(None);
    #[cfg(feature = "adaptive-rdo-polish")]
    let cross_enabled = frozen.source_tiles
        && super::prefilter_enabled(ctx)
        && study_arm("IMAZEN_JXLRDO_ADAPTIVE_QF_PROBES")
            .as_deref()
            .is_some_and(|arm| arm == "cross-v1");
    #[cfg(feature = "adaptive-rdo-polish")]
    let owned_cross = (cross_enabled && shared_cross.is_none())
        .then(|| super::super::extraslow_terminal::polish::probe_reference(ctx))
        .transpose()?;
    #[cfg(feature = "adaptive-rdo-polish")]
    let cross = if cross_enabled {
        shared_cross.or(owned_cross.as_ref())
    } else {
        None
    };
    #[cfg(not(feature = "adaptive-rdo-polish"))]
    let cross: Option<&CrossReference> = {
        let _ = shared_cross;
        None
    };
    #[cfg(feature = "adaptive-rdo-polish")]
    let mut cross_cv = if cross.is_some()
        && !ctx.encoder.has_custom_rdo_judge()
        && frozen.causal_extraslow
        && frozen.coding.contexts.is_extraslow_price_map()
        && super::super::extraslow_terminal::use_polish()
        && crate::vardct::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive()
            .metric
            .has_veto()
    {
        match super::super::extraslow_terminal::polish::CvProbe::new(ctx, state) {
            Ok(probe) => Some(probe),
            Err(crate::error::Error::AllocationLimit { .. }) => None,
            Err(error) => return Err(error),
        }
    } else {
        None
    };
    #[cfg(not(feature = "adaptive-rdo-polish"))]
    let mut cross_cv: Option<CvProbe> = None;
    let mut scratch = if cross.is_some() {
        None
    } else {
        Some(
            ctx.ssim2_scratch
                .take()
                .unwrap_or_else(|| Ssim2Scratch::new(ctx.width, ctx.height)),
        )
    };
    let result = (|| {
        let plain = evaluate(
            ctx,
            state,
            reference,
            frozen,
            groups,
            false,
            &cache,
            &mut probe,
            &mut scratch,
            cross,
            &mut cross_cv,
            &mut observe,
        )?;
        // Reuse the plain reconstruction inputs and prices in the unmodified
        // groups. The whole-image score still sees cross-group metric effects.
        let coarse = evaluate_alternate_coarse(
            ctx,
            state,
            reference,
            frozen,
            &plain,
            &cache,
            &mut probe,
            &mut scratch,
            cross,
            &mut cross_cv,
            &mut observe,
        )?;
        let fine = evaluate(
            ctx,
            state,
            reference,
            frozen,
            groups,
            true,
            &cache,
            &mut probe,
            &mut scratch,
            cross,
            &mut cross_cv,
            &mut observe,
        )?;
        Ok::<_, crate::error::Error>((plain, coarse, fine))
    })();
    #[cfg(feature = "adaptive-rdo-polish")]
    drop(cross_cv);
    #[cfg(not(feature = "adaptive-rdo-polish"))]
    let _ = cross_cv;
    drop(probe);
    drop(cache);
    if let Some(scratch) = scratch {
        ctx.ssim2_scratch = Some(scratch);
    }
    let (plain, coarse, fine) = result?;
    let legacy_probe_bits = || {
        let plain_bits = (initial_bits + plain.bits() - incumbent_ac_bits).max(1.0);
        [
            plain_bits,
            (plain_bits + fine.bits() - plain.bits()).max(1.0),
            (plain_bits + coarse.bits() - plain.bits()).max(1.0),
        ]
    };
    #[cfg(feature = "adaptive-rdo")]
    let [plain_bits, fine_bits, coarse_bits] = if frozen.causal_extraslow {
        [&plain, &fine, &coarse]
            .map(|probe| frozen.adaptive_bits(probe.adaptive_groups.iter().flatten()))
    } else {
        legacy_probe_bits()
    };
    #[cfg(not(feature = "adaptive-rdo"))]
    let [plain_bits, fine_bits, coarse_bits] = legacy_probe_bits();
    let [plain_loss, fine_loss, coarse_loss] = [&plain, &fine, &coarse].map(|p| {
        p.cross_deficit
            .map_or_else(|| loss.map_weighted_sum(p.weighted_sum), f64::from)
    });
    let (gain, fine_rate, coarse_rate, fine_slope, coarse_slope, slope) = match loss {
        super::AdaptiveLoss::WeightedSum => {
            let gain = plain_loss - fine_loss;
            let fine_rate = 100.0 * (fine_bits / plain_bits).ln();
            let coarse_rate = 100.0 * (plain_bits / coarse_bits).ln();
            let fine_slope = gain / fine_rate;
            let coarse_slope = if coarse_rate > 1e-3 {
                (coarse_loss - plain_loss) / coarse_rate
            } else {
                fine_slope
            };
            let slope = 0.85 * 0.5 * (fine_slope + coarse_slope);
            (
                gain,
                fine_rate,
                coarse_rate,
                fine_slope,
                coarse_slope,
                slope,
            )
        }
        super::AdaptiveLoss::Deficit => {
            let gain = plain_loss as f32 - fine_loss as f32;
            let rate = |bits: f64| 100.0 * (bits as f32 / initial_bits.max(1.0) as f32).ln();
            let fine_rate = rate(fine_bits) - rate(plain_bits);
            let coarse_rate = rate(plain_bits) - rate(coarse_bits);
            let fine_slope = gain / fine_rate;
            let coarse_slope = if coarse_rate > 1e-3 {
                (coarse_loss as f32 - plain_loss as f32) / coarse_rate
            } else {
                fine_slope
            };
            let slope = 0.85 * 0.5 * (fine_slope + coarse_slope);
            let [
                gain,
                fine_rate,
                coarse_rate,
                fine_slope,
                coarse_slope,
                slope,
            ] = [
                gain,
                fine_rate,
                coarse_rate,
                fine_slope,
                coarse_slope,
                slope,
            ]
            .map(f64::from);
            (
                gain,
                fine_rate,
                coarse_rate,
                fine_slope,
                coarse_slope,
                slope,
            )
        }
    };
    if ctx.trace {
        eprintln!(
            "adaptive_qf_slope plain={plain_loss:.9} coarse={coarse_loss:.9} fine={fine_loss:.9} fine_rate={fine_rate:.6} coarse_rate={coarse_rate:.6} fine_slope={fine_slope:.8} coarse_slope={coarse_slope:.8} slope={slope:.8} metric={} coarse_groups={}",
            loss.name(),
            groups.div_ceil(2),
        );
    }
    #[cfg(feature = "adaptive-rdo-polish")]
    let cross_slopes = match (
        plain.cross_deficit,
        fine.cross_deficit,
        coarse.cross_deficit,
        plain.cross_cv_loss,
        fine.cross_cv_loss,
        coarse.cross_cv_loss,
    ) {
        (Some(pd), Some(fd), Some(cd), Some(pc), Some(fc), Some(cc)) => {
            let ref_bits = initial_bits.max(1.0) as f32;
            let rate = |bits: f64| 100.0 * (bits as f32 / ref_bits).ln();
            let fr = rate(fine_bits) - rate(plain_bits);
            let cr = rate(plain_bits) - rate(coarse_bits);
            veto_slope(pd, fd, cd, fr, cr)
                .map(|primary| CrossSlopes::new(primary, veto_slope(pc, fc, cc, fr, cr)))
        }
        _ => None,
    };
    #[cfg(not(feature = "adaptive-rdo-polish"))]
    let cross_slopes: Option<CrossSlopes> = None;
    if fine_rate < 1e-3 || !valid_positive(slope) {
        return Ok((0.0, None, cross_slopes, Vec::new()));
    }
    let sites = xb.div_ceil(super::SITE_BLOCKS) * yb.div_ceil(super::SITE_BLOCKS);
    let limit = (sites * 3 / 10).max(1);
    let nominations = if frozen.source_tiles {
        rank_source_tiles(
            ctx,
            frozen,
            &plain,
            &fine,
            gain as f32,
            slope as f32,
            initial_bits as f32,
        )
    } else {
        rank(
            ctx,
            state,
            frame.expect("frame judge for non-source-tile ranking"),
            frozen,
            &plain,
            &fine,
            Ranking {
                gain,
                slope,
                mass,
                reference_bits: plain_bits,
                limit,
                min_net: 1e-7,
                rate_units: false,
                per_group_limit: limit,
            },
        )?
    };
    let cvvdp_slope = match (plain.veto_loss, fine.veto_loss, coarse.veto_loss) {
        (Some(p), Some(f), Some(c)) => veto_slope(p, f, c, fine_rate as f32, coarse_rate as f32),
        _ => None,
    };
    Ok((slope as f32, cvvdp_slope, cross_slopes, nominations))
}

struct Ranking {
    gain: f64,
    slope: f64,
    mass: f64,
    reference_bits: f64,
    limit: usize,
    min_net: f64,
    rate_units: bool,
    per_group_limit: usize,
}

fn rank(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    frame: &FrameSsim2<'_>,
    frozen: &Frozen<'_>,
    plain: &Probe,
    fine: &Probe,
    ranking: Ranking,
) -> Result<Vec<Move>> {
    let groups = plain.group_owner_bits.len();
    let mut ranked = RankedMoves::new(ranking.limit);
    let mut positive = 0;
    for g in 0..groups {
        check_stop(ctx.stop)?;
        let group = GroupRect::at(g, frozen.columns, frozen.blocks);
        let base_bits = &plain.group_owner_bits[g];
        let fine_bits = &fine.group_owner_bits[g];
        let mut by_group = RankedMoves::new(ranking.per_group_limit);
        for rect in sites(ctx, state, group) {
            let x = rect.x - group.x;
            let y = rect.y - group.y;
            let change = (y..y + rect.h)
                .map(|row| {
                    let range = row * group.w + x..row * group.w + x + rect.w;
                    fine_bits[range.clone()]
                        .iter()
                        .zip(&base_bits[range])
                        .map(|(fine, base)| fine - base)
                        .sum::<f64>()
                })
                .sum::<f64>();
            let pixels = Rect {
                x0: rect.x * BLOCK_DIM,
                y0: rect.y * BLOCK_DIM,
                x1: ((rect.x + rect.w) * BLOCK_DIM).min(ctx.width),
                y1: ((rect.y + rect.h) * BLOCK_DIM).min(ctx.height),
            };
            let benefit = ranking.gain * (frame.region_deficit(pixels) / ranking.mass);
            let rate = 100.0 * change / ranking.reference_bits.max(1.0);
            let net = if ranking.rate_units {
                benefit / ranking.slope - rate
            } else {
                benefit - ranking.slope * rate
            };
            if net.is_finite() && net > ranking.min_net {
                positive += 1;
                by_group.push(
                    net as f32,
                    (
                        net,
                        Move {
                            group: g,
                            rect,
                            kind: MoveKind::Quantizer(1),
                        },
                    ),
                );
            }
        }
        for (net, movement) in by_group.into_rank_order() {
            ranked.push(net as f32, movement);
        }
    }
    let nominations: Vec<_> = ranked.into_rank_order().collect();
    if ctx.trace {
        let count = nominations.len();
        let rate_change = fine.bits() - plain.bits();
        eprintln!(
            "spatial_qf_marginals positive={positive} nominated={count} quality={:.8} bits={rate_change:.3}",
            ranking.gain,
        );
    }
    Ok(nominations)
}

fn source_tiles(blocks: (usize, usize)) -> impl Iterator<Item = GroupRect> {
    let (xb, yb) = blocks;
    let size = super::SITE_BLOCKS;
    (0..yb).step_by(size).flat_map(move |y| {
        (0..xb).step_by(size).map(move |x| GroupRect {
            x,
            y,
            w: size.min(xb - x),
            h: size.min(yb - y),
        })
    })
}

fn source_tile_bits(rect: GroupRect, group: GroupRect, bits: &[f64]) -> f32 {
    let x = rect.x - group.x;
    let y = rect.y - group.y;
    (y..y + rect.h)
        .flat_map(|row| bits[row * group.w + x..][..rect.w].iter())
        .map(|&bits| bits as f32)
        .sum()
}

fn rank_source_tiles(
    ctx: &Mode2Context<'_>,
    frozen: &Frozen<'_>,
    plain: &Probe,
    fine: &Probe,
    deficit_gain: f32,
    slope: f32,
    reference_bits: f32,
) -> Vec<Move> {
    let mass: f64 = plain.tile_loss.iter().sum();
    if !valid_positive(mass) || reference_bits <= 0.0 {
        return Vec::new();
    }
    let tile_count = plain.tile_loss.len();
    let frac = if tile_count > 400 { 0.38 } else { 0.30 };
    let mut ranked = RankedMoves::new(((tile_count as f32 * frac) as usize).max(1));

    // Mean-normalized smooth/chroma + optional salience tile sensitivity weight
    // so smooth gradients, saturated/skin tiles, and salient subjects are
    // prioritized for exact CrossSsim2 + CvvdpVeto arbitration without changing
    // total frame gain mass.
    let mut raw_weights = Vec::with_capacity(tile_count);
    let mut weight_sum = 0.0f64;
    let pw = ctx.padded_width;
    let w = ctx.width;
    let h = ctx.height;
    for rect in source_tiles(frozen.blocks) {
        let x0 = (rect.x * BLOCK_DIM).min(w);
        let y0 = (rect.y * BLOCK_DIM).min(h);
        let x1 = ((rect.x + rect.w) * BLOCK_DIM).min(w);
        let y1 = ((rect.y + rect.h) * BLOCK_DIM).min(h);
        let mut sum_y = 0.0f64;
        let mut sum_y2 = 0.0f64;
        let mut sum_c = 0.0f64;
        let mut samples = 0u32;
        let mut py = y0;
        while py < y1 {
            let row = py * pw;
            let mut px = x0;
            while px < x1 {
                let idx = row + px;
                let yv = f64::from(ctx.xyb_y[idx]);
                let xv = f64::from(ctx.xyb_x[idx]);
                let bv = f64::from(ctx.xyb_b[idx]);
                sum_y += yv;
                sum_y2 += yv * yv;
                sum_c += xv.abs() + 0.35 * (bv - yv).abs();
                samples += 1;
                px += 2;
            }
            py += 2;
        }
        let smooth_chroma = if samples > 0 {
            let inv = 1.0 / f64::from(samples);
            let mean_y = sum_y * inv;
            let var_y = (sum_y2 * inv - mean_y * mean_y).max(0.0);
            let chroma_energy = (sum_c * inv).min(1.0);
            ((1.0 / (1.0 + 45.0 * var_y)) * (1.0 + 1.5 * chroma_energy)) as f32
        } else {
            0.0
        };
        let sal_w = ctx
            .encoder
            .block_salience
            .as_ref()
            .map_or(1.0, |s| s.site_merit_weight(rect.x, rect.y, rect.w, rect.h));
        let rw = (1.0 + 0.22 * smooth_chroma) * sal_w;
        raw_weights.push(rw);
        weight_sum += f64::from(rw);
    }
    let inv_mean_w = if weight_sum > 1e-9 {
        (raw_weights.len() as f64 / weight_sum) as f32
    } else {
        1.0
    };

    for ((rect, loss), rw) in source_tiles(frozen.blocks)
        .zip(&plain.tile_loss)
        .zip(&raw_weights)
    {
        let group_size = super::GROUP_DIM_IN_BLOCKS;
        let i = rect.y / group_size * frozen.columns + rect.x / group_size;
        let group = GroupRect::at(i, frozen.columns, frozen.blocks);
        let a = source_tile_bits(rect, group, &plain.group_owner_bits[i]);
        let b = source_tile_bits(rect, group, &fine.group_owner_bits[i]);
        let gain = ((loss / mass) * f64::from(deficit_gain)) as f32 * (*rw * inv_mean_w);
        let rate = 100.0 * (b - a) / reference_bits;
        let net = gain - slope * rate;
        if net > 1e-7 && net.is_finite() {
            ranked.push(
                net,
                Move {
                    group: i,
                    rect,
                    kind: MoveKind::Quantizer(1),
                },
            );
        }
    }
    ranked.into_rank_order().collect()
}

fn valid_positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

#[allow(clippy::too_many_arguments)]
fn evaluate(
    ctx: &mut Mode2Context<'_>,
    state: &FrameState<'_>,
    reference: Option<&Ssim2Ref>,
    frozen: &Frozen<'_>,
    groups: usize,
    finer: bool,
    cache: &FrameDctCache,
    probe: &mut TransformOutput,
    scratch: &mut Option<Ssim2Scratch>,
    cross: Option<&CrossReference>,
    cross_cv: &mut Option<CvProbe>,
    observe: &mut ProbeMetric<'_>,
) -> Result<Probe> {
    let (xb, yb) = frozen.blocks;
    let mut qf: Vec<u8> = state
        .quant_field
        .iter()
        .map(|q| q.saturating_add(u8::from(finer)))
        .collect();
    ctx.encoder.transform_and_quantize_cached(
        ctx.xyb_x,
        ctx.xyb_y,
        ctx.xyb_b,
        ctx.padded_width,
        xb,
        yb,
        state.params,
        &mut qf,
        state.cfl_map,
        state.ac_strategy,
        probe,
        None,
        Some(cache),
        ctx.stop,
    );
    check_stop(ctx.stop)?;
    measure(
        ctx, state, reference, frozen, qf, probe, scratch, None, groups, !finer, cross, cross_cv,
        observe,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_alternate_coarse(
    ctx: &mut Mode2Context<'_>,
    state: &FrameState<'_>,
    reference: Option<&Ssim2Ref>,
    frozen: &Frozen<'_>,
    plain: &Probe,
    cache: &FrameDctCache,
    probe: &mut TransformOutput,
    scratch: &mut Option<Ssim2Scratch>,
    cross: Option<&CrossReference>,
    cross_cv: &mut Option<CvProbe>,
    observe: &mut ProbeMetric<'_>,
) -> Result<Probe> {
    let (xb, _) = frozen.blocks;
    let groups = plain.group_owner_bits.len();
    let mut qf = plain.field.clone();
    for group in (0..groups).step_by(2) {
        let r = GroupRect::at(group, frozen.columns, frozen.blocks);
        for y in r.y..r.y + r.h {
            let row = y * xb + r.x..y * xb + r.x + r.w;
            for (trial, &incumbent) in qf[row.clone()].iter_mut().zip(&state.quant_field[row]) {
                *trial = incumbent.saturating_sub(1).max(1);
            }
        }
    }

    let recoded = crate::parallel::parallel_map(groups.div_ceil(2), |index| {
        check_stop(ctx.stop)?;
        let r = GroupRect::at(2 * index, frozen.columns, frozen.blocks);
        let mut result = GroupTransformResult::new(r.x, r.y, r.w, r.h);
        ctx.encoder.transform_blocks_into_with_rdoq(
            ctx.xyb_x,
            ctx.xyb_y,
            ctx.xyb_b,
            ctx.padded_width,
            xb,
            state.params,
            &qf,
            state.cfl_map,
            state.ac_strategy,
            r.y,
            r.y + r.h,
            r.x,
            r.x + r.w,
            None,
            &mut result,
            Some(cache),
            None,
        );
        Ok::<_, crate::error::Error>(result)
    });
    for result in recoded {
        let result = result?;
        for &(idx, value) in &result.quant_adjustments {
            qf[idx] = value;
        }
        result.scatter_into(probe, xb);
    }
    check_stop(ctx.stop)?;
    measure(
        ctx,
        state,
        reference,
        frozen,
        qf,
        probe,
        scratch,
        Some(plain),
        groups,
        false,
        cross,
        cross_cv,
        observe,
    )
}

#[allow(clippy::too_many_arguments)]
fn measure(
    ctx: &mut Mode2Context<'_>,
    state: &FrameState<'_>,
    reference: Option<&Ssim2Ref>,
    frozen: &Frozen<'_>,
    qf: Vec<u8>,
    probe: &mut TransformOutput,
    scratch: &mut Option<Ssim2Scratch>,
    plain_odd_groups: Option<&Probe>,
    groups: usize,
    measure_tiles: bool,
    cross: Option<&CrossReference>,
    cross_cv: &mut Option<CvProbe>,
    observe: &mut ProbeMetric<'_>,
) -> Result<Probe> {
    let (xb, yb) = frozen.blocks;
    // Uniform shifts price HF while holding the complete decoded LF grid fixed.
    probe.quant_dc.clone_from(&state.transform_out.quant_dc);
    let prefilter = super::prefilter_enabled(ctx);
    #[cfg(feature = "adaptive-rdo-polish")]
    let ([r, g, b], stride, cross_cv_loss) = if prefilter && cross_cv.is_some() {
        use super::super::extraslow_terminal::polish::{capture, prefilter_rgb};
        let _working =
            MemoryBudget::reserve_opt(ctx.encoder.budget.as_ref(), ctx.n_vis as u64 * 24)?;
        let xyb = capture(ctx, state, frozen.coding, &frozen.prices, &qf, probe)?;
        let cv_loss = cross_cv.as_mut().map(|cv| cv.score_xyb(&xyb)).transpose()?;
        (prefilter_rgb(xyb), ctx.width, cv_loss)
    } else {
        let (rgb, stride) = super::render_probe(ctx, state, frozen, &qf, probe, prefilter)?;
        (rgb, stride, None)
    };
    #[cfg(not(feature = "adaptive-rdo-polish"))]
    let ([r, g, b], stride) = {
        let _ = cross_cv;
        super::render_probe(ctx, state, frozen, &qf, probe, prefilter)?
    };
    let region = super::Region {
        pixels: [&r, &g, &b],
        stride,
        rect: Rect::full(ctx.width, ctx.height),
    };
    #[cfg(feature = "adaptive-rdo-polish")]
    let probe_score = cross
        .map(|cross| compare_cross_probe(cross, region, measure_tiles, frozen.blocks))
        .transpose()?;
    #[cfg(not(feature = "adaptive-rdo-polish"))]
    let probe_score: Option<(f32, Vec<f64>)> = {
        let _ = cross;
        None
    };
    let (loss, weighted_sum, tile_loss, cross_deficit) = if let Some((deficit, tiles)) = probe_score
    {
        (f64::from(deficit), 0.0, tiles, Some(deficit))
    } else if measure_tiles && frozen.source_tiles {
        let reference = reference.expect("SSIM2 reference for native probe");
        let plain = FrameSsim2::new(reference, region, ctx.encoder.budget.as_ref(), ctx.stop)?;
        let tile_loss = source_tiles(frozen.blocks)
            .map(|rect| {
                plain.region_deficit(Rect {
                    x0: rect.x * BLOCK_DIM,
                    y0: rect.y * BLOCK_DIM,
                    x1: ((rect.x + rect.w) * BLOCK_DIM).min(ctx.width),
                    y1: ((rect.y + rect.h) * BLOCK_DIM).min(ctx.height),
                })
            })
            .collect();
        (plain.loss(), plain.weighted_sum(), tile_loss, None)
    } else {
        let reference = reference.expect("SSIM2 reference for native probe");
        let scratch = scratch.get_or_insert_with(|| Ssim2Scratch::new(ctx.width, ctx.height));
        let (score, weighted_sum) = reference.compare_and_block_grad(
            &r,
            &g,
            &b,
            stride,
            xb,
            yb,
            1.0,
            1.0,
            &[],
            &[],
            &mut [],
            &mut [],
            scratch,
        );
        ((100.0 - score).max(0.0), weighted_sum, Vec::new(), None)
    };
    let veto_loss = observe(region)?;
    check_stop(ctx.stop)?;
    ctx.budget.record_full_eval(ctx.n_vis, None);
    let prices = crate::parallel::parallel_map(groups, |group| {
        if group % 2 == 1
            && let Some(plain) = plain_odd_groups
        {
            let bits = plain.group_owner_bits[group].clone();
            #[cfg(feature = "adaptive-rdo")]
            let bits = (bits, plain.adaptive_groups[group].clone());
            return Ok(bits);
        }
        let rect = GroupRect::at(group, frozen.columns, frozen.blocks);
        let mut owner_bits = vec![0.0; rect.w * rect.h];
        let tokens = tokenize_ac_group_observed(
            group,
            xb,
            yb,
            frozen.columns,
            &probe.quant_ac,
            &probe.nzeros,
            &probe.raw_nzeros,
            &qf,
            state.ac_strategy,
            frozen.coding.contexts,
            frozen.coding.orders,
            frozen.coding.used_orders,
            &frozen.config,
            &[1, 0, 2],
            |x, y, tokens| {
                owner_bits[(y - rect.y) * rect.w + x - rect.x] = if frozen.source_tiles {
                    f64::from(
                        tokens
                            .iter()
                            .map(|t| frozen.prices.token_bits(t.context() as usize, t.value))
                            .sum::<f32>(),
                    )
                } else {
                    token_prices(&frozen.prices, tokens)
                };
            },
        );
        if ctx.trace && !frozen.source_tiles {
            let sum = owner_bits.iter().sum::<f64>();
            let group_bits = token_prices(&frozen.prices, &tokens[0]);
            if (sum - group_bits).abs() > 1e-8 * group_bits.max(1.0) {
                return Err(crate::error::Error::InvalidInput(
                    "measured QF owner prices disagree with the complete group token span".into(),
                ));
            }
        }
        #[cfg(feature = "adaptive-rdo")]
        let owner_bits = (
            owner_bits,
            frozen
                .causal_extraslow
                .then(|| frozen.prices.adaptive_rate(&tokens[0])),
        );
        Ok(owner_bits)
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    #[cfg(feature = "adaptive-rdo")]
    let (group_owner_bits, adaptive_groups) = prices.into_iter().unzip();
    #[cfg(not(feature = "adaptive-rdo"))]
    let group_owner_bits = prices;
    check_stop(ctx.stop)?;
    Ok(Probe {
        loss,
        weighted_sum,
        cross_deficit,
        #[cfg(feature = "adaptive-rdo-polish")]
        cross_cv_loss,
        veto_loss,
        field: qf,
        group_owner_bits,
        tile_loss,
        #[cfg(feature = "adaptive-rdo")]
        adaptive_groups,
    })
}

#[cfg(feature = "adaptive-rdo-polish")]
fn compare_cross_probe(
    cross: &CrossReference,
    region: super::Region<'_>,
    measure_tiles: bool,
    blocks: (usize, usize),
) -> Result<(f32, Vec<f64>)> {
    use super::super::extraslow_terminal::polish::{image, invalid};
    let rgb = image(region)?;
    if !measure_tiles {
        return Ok((
            (100.0 - cross.compare(rgb).map_err(invalid)?) as f32,
            Vec::new(),
        ));
    }
    let (score, map) = cross.compare_with_map(rgb).map_err(invalid)?;
    let w = region.rect.width();
    let h = region.rect.height();
    let tile_loss = source_tiles(blocks)
        .map(|r| {
            let x0 = r.x * BLOCK_DIM;
            let x1 = ((r.x + r.w) * BLOCK_DIM).min(w);
            let y0 = r.y * BLOCK_DIM;
            let y1 = ((r.y + r.h) * BLOCK_DIM).min(h);
            (y0..y1)
                .flat_map(|y| map[y * w + x0..y * w + x1].iter())
                .map(|&d| f64::from(d))
                .sum()
        })
        .collect();
    Ok(((100.0 - score) as f32, tile_loss))
}

fn veto_slope(plain: f32, fine: f32, coarse: f32, fine_rate: f32, coarse_rate: f32) -> Option<f32> {
    if fine_rate < 1e-3 {
        return None;
    }
    let fine_slope = (plain - fine) / fine_rate;
    let coarse_slope = if coarse_rate > 1e-3 {
        (coarse - plain) / coarse_rate
    } else {
        fine_slope
    };
    let slope = 0.85 * 0.5 * (fine_slope + coarse_slope);
    (slope.is_finite() && slope > 0.0).then_some(slope)
}

#[cfg(test)]
mod tests {
    use super::{GroupRect, source_tile_bits, source_tiles, veto_slope};

    #[test]
    fn source_tiles_keep_raster_order_partial_edges_and_owner_price_placement() {
        let cells: Vec<_> = source_tiles((6, 5)).collect();
        assert!(cells.iter().map(|r| (r.x, r.y, r.w, r.h)).eq([
            (0, 0, 4, 4),
            (4, 0, 2, 4),
            (0, 4, 4, 1),
            (4, 4, 2, 1)
        ]));
        let group = GroupRect {
            x: 0,
            y: 0,
            w: 6,
            h: 5,
        };
        let mut prices = [0.0; 30];
        prices[3] = 20.0;
        prices[4] = 3.0;
        prices[29] = 7.0;
        assert!(
            cells
                .into_iter()
                .map(|r| source_tile_bits(r, group, &prices))
                .eq([20.0, 3.0, 0.0, 7.0])
        );
    }
    #[test]
    fn only_positive_separated_cvvdp_rates_are_admitted() {
        assert_eq!(veto_slope(3.0, 2.0, 4.0, 1.0, 1.0), Some(0.85));
        assert_eq!(veto_slope(3.0, 2.0, 3.0, 1.0, 0.0), Some(0.85));
        assert_eq!(veto_slope(3.0, 3.0, 3.0, 1.0, 0.0), None);
        assert_eq!(veto_slope(3.0, 4.0, 2.0, 1.0, 1.0), None);
        assert_eq!(veto_slope(3.0, 2.0, 4.0, 0.0, 1.0), None);
    }
}
