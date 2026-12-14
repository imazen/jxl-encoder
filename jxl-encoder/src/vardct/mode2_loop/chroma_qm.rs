// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Stage signaled chroma matrix choices after spatial coefficient refinement.

use super::super::ac_strategy::AcStrategyMap;
use super::super::ac_trellis::chroma::{Channel, FrameSource, GroupCode, GroupLevels, GroupSource};
use super::super::ac_trellis::{AnsCostTable, GroupRect};
use super::super::bitstream::{ProgressivePassConfig, tokenize_ac_group_observed};
use super::super::common::GROUP_DIM_IN_BLOCKS;
use super::super::frame::DistanceParams;
use super::super::rdo_oracle::IqaObjective;
use super::super::transform::TransformOutput;
use super::ac_feedback::{coded_bits, default_rate_lambda, fit_code, token_prices};
use super::crop::{clone_acs, estimate_ac_meta_bits, estimate_cfl_bits};
use super::spatial_qf::AdaptiveExchange;
use super::state::{EntropyCache, FrameState, Mode2Context};
use super::wire_trial::Candidate;
use crate::api::ProgressiveMode;
use crate::budget::MemoryBudget;
use crate::entropy_coding::token::Token;
use crate::error::{Error, Result, check_stop};

pub(in crate::vardct) fn enabled() -> bool {
    std::env::var_os("IMAZEN_JXLRDO_CHROMA_QM").is_some_and(|s| s == "channel-race-v1")
}

pub(super) fn propose(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    spatial: Option<&Candidate>,
    lambdas: Option<&[Option<f32>]>,
) -> Result<Option<Candidate>> {
    if !objective.terms.is_empty()
        || !objective.has_valid_slope()
        || !ctx.budget.can_afford_full_evals(3)
    {
        return Ok(None);
    }
    let entropy = state.take_entropy(ctx)?;
    let result = search(ctx, state, objective, spatial, &entropy, lambdas, None);
    state.put_entropy(entropy);
    match result {
        Err(Error::AllocationLimit { .. }) => Ok(None),
        result => result,
    }
}

pub(super) fn apply_adaptive(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    exchange: AdaptiveExchange,
) -> Result<bool> {
    if !objective.terms.is_empty() || !ctx.budget.can_afford_full_evals(3) {
        return Ok(false);
    }
    let entropy = state.take_entropy(ctx)?;
    let trial = search(ctx, state, objective, None, &entropy, None, Some(exchange));
    state.put_entropy(entropy);
    match trial {
        Ok(Some(candidate)) => {
            *state.params = candidate.params;
            *state.transform_out = candidate.transform;
            state.invalidate_entropy();
            Ok(true)
        }
        Ok(None) | Err(Error::AllocationLimit { .. }) => Ok(false),
        Err(error) => Err(error),
    }
}

struct Frozen<'a> {
    blocks: (usize, usize),
    columns: usize,
    groups: usize,
    layout: &'a AcStrategyMap,
    qf: &'a [u8],
    entropy: &'a EntropyCache,
    config: ProgressivePassConfig,
}

impl Frozen<'_> {
    fn tokens(&self, transform: &TransformOutput, channels: &[usize]) -> Vec<Vec<Token>> {
        let (xb, yb) = self.blocks;
        crate::parallel::parallel_map(self.groups, |group| {
            tokenize_ac_group_observed(
                group,
                xb,
                yb,
                self.columns,
                &transform.quant_ac,
                &transform.nzeros,
                &transform.raw_nzeros,
                self.qf,
                self.layout,
                &self.entropy.bcm,
                self.entropy.custom_orders.as_deref(),
                self.entropy.used_orders,
                &self.config,
                channels,
                |_, _, _| {},
            )
            .pop()
            .expect("single AC pass")
        })
    }

    fn channel_bits(
        &self,
        transform: &TransformOutput,
        channel: Channel,
        prices: &AnsCostTable,
    ) -> f64 {
        self.tokens(transform, &[channel.index()])
            .iter()
            .map(|tokens| token_prices(prices, tokens))
            .sum()
    }
}

struct Score {
    losses: Vec<f64>,
    bits: f64,
}

struct Move {
    params: DistanceParams,
    direction: i32,
    levels: Vec<GroupLevels>,
    score: Score,
    net: f64,
}

fn search(
    ctx: &mut Mode2Context<'_>,
    state: &FrameState<'_>,
    objective: &mut IqaObjective,
    spatial: Option<&Candidate>,
    entropy: &EntropyCache,
    lambdas: Option<&[Option<f32>]>,
    adaptive: Option<AdaptiveExchange>,
) -> Result<Option<Candidate>> {
    let budget = ctx.encoder.budget.as_ref();
    let _working = MemoryBudget::reserve_opt(budget, ctx.padded_n as u64 * 32)?;
    let seed = spatial.map_or(&*state.transform_out, |candidate| &candidate.transform);
    let seed_params = spatial.map_or(&*state.params, |candidate| &candidate.params);
    let (layout, qf) = spatial
        .and_then(|candidate| candidate.layout.as_ref())
        .map_or(
            (&*state.ac_strategy, state.quant_field.as_slice()),
            |(layout, qf)| (layout, qf.as_slice()),
        );
    let blocks @ (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let columns = xb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let frozen = Frozen {
        blocks,
        columns,
        groups: columns * yb.div_ceil(GROUP_DIM_IN_BLOCKS),
        layout,
        qf,
        entropy,
        config: ProgressivePassConfig::from_mode(ProgressiveMode::Single),
    };
    let previous = frozen.tokens(seed, &[1, 0, 2]);
    let slices: Vec<_> = previous.iter().map(Vec::as_slice).collect();
    let model = fit_code(ctx, entropy.into(), &slices);
    let ac_bits = coded_bits(&model, slices.into_iter(), ctx.stop)?;
    let prices = AnsCostTable::from_ans(&model);
    drop(model);
    let total_frozen: f64 = previous
        .iter()
        .map(|tokens| token_prices(&prices, tokens))
        .sum();
    drop(previous);
    if ctx.trace {
        let split: f64 = [0, 1, 2]
            .into_iter()
            .map(|c| {
                frozen
                    .tokens(seed, &[c])
                    .iter()
                    .map(|tokens| token_prices(&prices, tokens))
                    .sum::<f64>()
            })
            .sum();
        if (split - total_frozen).abs() > 1e-8 * total_frozen.max(1.0) {
            return Err(Error::InvalidInput(
                "chroma prices disagree with the complete AC token stream".into(),
            ));
        }
    }
    let mut transform = TransformOutput::new(xb, yb, budget)?;
    transform.quant_ac.clone_from(&seed.quant_ac);
    transform.nzeros.clone_from(&seed.nzeros);
    transform.raw_nzeros.clone_from(&seed.raw_nzeros);
    transform.quant_dc.clone_from(&seed.quant_dc);
    transform.float_dc.clone_from(&seed.float_dc);
    let mut params = seed_params.clone();
    let fixed_bits = entropy
        .dc_emp
        .total_bits_ma_calibrated(&seed.quant_dc, xb, yb)
        + estimate_ac_meta_bits(layout, qf, xb, yb)
        + estimate_cfl_bits(state.cfl_map);
    let prefilter = adaptive.is_some() && super::spatial_qf::prefilter_enabled(ctx);
    let mut current = Score {
        losses: losses(
            ctx, state, objective, &frozen, &params, &transform, &prices, prefilter,
        )?,
        bits: (ac_bits as f64 + fixed_bits).max(1.0),
    };
    let lambda = default_rate_lambda(ctx);
    let strict_weights = ctx.encoder.profile.quant_weights_libjxl;
    let mut accepted = 0;
    for (channel, plane) in [(Channel::X, ctx.xyb_x), (Channel::B, ctx.xyb_b)] {
        if !ctx.budget.can_afford_full_evals(2) {
            break;
        }
        let source = FrameSource {
            plane,
            stride: ctx.padded_width,
            blocks_wide: xb,
            layout,
            qf,
            params: seed_params,
            cfl: state.cfl_map,
            seed,
            source_dct: ctx.encoder.source_dct(),
            strict_weights,
        };
        let residuals = crate::parallel::parallel_map(frozen.groups, |g| {
            GroupSource::prepare(
                &source,
                channel,
                GroupRect::at(g, columns, blocks),
                ctx.stop,
            )
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        let mut direction = adaptive.map(|_| 1);
        let mut channel_accepts = 0;
        let mut tried = 1u8
            .checked_shl(*channel.scale_mut(&mut params))
            .unwrap_or(0);
        loop {
            if adaptive.is_none() && channel_accepts == 2 {
                break;
            }
            let orig = *channel.scale_mut(&mut params);
            let before = frozen.channel_bits(&transform, channel, &prices);
            let mut best: Option<Move> = None;
            for step in [-1, 1] {
                if direction.is_some_and(|d| d != step) {
                    continue;
                }
                let Some(scale) = orig.checked_add_signed(step).filter(|&scale| scale <= 7) else {
                    continue;
                };
                if adaptive.is_some() {
                    let minimum = if channel.index() == 0 { 1 } else { 2 };
                    let bit = 1u8 << scale;
                    if scale < minimum || tried & bit != 0 {
                        continue;
                    }
                    tried |= bit;
                }
                if !ctx.budget.can_afford_full_evals(2) {
                    break;
                }
                check_stop(ctx.stop)?;
                let mut trial_params = params.clone();
                *channel.scale_mut(&mut trial_params) = scale;
                let mut levels = crate::parallel::parallel_map(frozen.groups, |g| {
                    let code = GroupCode {
                        contexts: &entropy.bcm,
                        custom_orders: entropy.custom_orders.as_deref(),
                        used_orders: entropy.used_orders,
                        prices: &prices,
                        knobs: &ctx.knobs,
                        lambda: lambdas.and_then(|l| l[g]).unwrap_or(lambda),
                    };
                    residuals[g].recode(&code, &trial_params, seed, strict_weights, ctx.stop)
                })
                .into_iter()
                .collect::<Result<Vec<_>>>()?;
                swap_levels(&mut levels, &mut transform);
                let after = frozen.channel_bits(&transform, channel, &prices);
                let scored = losses(
                    ctx,
                    state,
                    objective,
                    &frozen,
                    &trial_params,
                    &transform,
                    &prices,
                    prefilter,
                );
                swap_levels(&mut levels, &mut transform);
                let candidate = Score {
                    losses: scored?,
                    bits: (current.bits + after - before).max(1.0),
                };
                let (keep, net) = if let Some(exchange) = adaptive {
                    let baseline = exchange.merit(current.losses[0], current.bits);
                    let next = exchange.merit(candidate.losses[0], candidate.bits);
                    (next > baseline + 1e-6, f64::from(next - baseline))
                } else {
                    let rate = 100.0 * (candidate.bits / current.bits).ln();
                    objective.eval_move(&current.losses, &candidate.losses, rate)
                };
                if ctx.trace {
                    eprintln!(
                        "chroma_qm_trial channel={} scale={orig}->{scale} bits={before:.3}->{after:.3} net={net:.6} eligible={keep}",
                        channel.index()
                    );
                }
                if keep && net > best.as_ref().map_or(0.0, |chosen| chosen.net) {
                    best = Some(Move {
                        params: trial_params,
                        direction: step,
                        levels,
                        score: candidate,
                        net,
                    });
                }
            }
            let Some(mut winner) = best else {
                if adaptive.is_some() && direction == Some(1) {
                    direction = Some(-1);
                    continue;
                }
                break;
            };
            swap_levels(&mut winner.levels, &mut transform);
            params = winner.params;
            current = winner.score;
            direction = Some(winner.direction);
            channel_accepts += 1;
            accepted += 1;
        }
    }
    if ctx.trace {
        if transform.quant_ac[1] != seed.quant_ac[1]
            || transform.nzeros[1] != seed.nzeros[1]
            || transform.raw_nzeros[1] != seed.raw_nzeros[1]
            || transform.quant_dc != seed.quant_dc
        {
            return Err(Error::InvalidInput(
                "chroma trial changed the seed luma or LF grid".into(),
            ));
        }
        eprintln!(
            "chroma_qm_screen spatial_seed={} accepted={accepted} x={}->{} b={}->{} preserved_luma_lf=true",
            spatial.is_some(),
            seed_params.x_qm_scale,
            params.x_qm_scale,
            seed_params.b_qm_scale,
            params.b_qm_scale
        );
    }
    Ok((accepted != 0).then(|| Candidate {
        stage: "chroma_qm",
        name: "channel-race",
        params,
        transform,
        layout: spatial
            .and_then(|seed| seed.layout.as_ref())
            .map(|_| (clone_acs(layout, xb, yb), qf.to_vec())),
        decode_cost: None,
    }))
}

#[allow(clippy::too_many_arguments)]
fn losses(
    ctx: &mut Mode2Context<'_>,
    state: &FrameState<'_>,
    objective: &mut IqaObjective,
    frozen: &Frozen<'_>,
    params: &DistanceParams,
    transform: &TransformOutput,
    prices: &AnsCostTable,
    prefilter: bool,
) -> Result<Vec<f64>> {
    check_stop(ctx.stop)?;
    #[cfg(feature = "adaptive-rdo-polish")]
    if prefilter && let Some(reference) = ctx.ssim2_ref.as_ref() {
        use super::ac_feedback::{AcCoding, group_trellis};
        use super::extraslow_terminal::polish::{capture_with_trellis, prefilter_rgb};
        use crate::vardct::ssim2_rdo::{Ssim2Scratch, ssim2_transform};
        let _working =
            MemoryBudget::reserve_opt(ctx.encoder.budget.as_ref(), ctx.n_vis as u64 * 24)?;
        let coding = AcCoding {
            contexts: &frozen.entropy.bcm,
            orders: frozen.entropy.custom_orders.as_deref(),
            used_orders: frozen.entropy.used_orders,
        };
        let mut trellis = group_trellis(
            ctx,
            state,
            frozen.layout,
            coding,
            prices,
            &ctx.knobs,
            [32; 3],
        );
        trellis.params = params;
        let xyb = capture_with_trellis(ctx, frozen.qf, transform, &trellis)?;
        let [r, g, b] = prefilter_rgb(xyb);
        let scratch = ctx
            .ssim2_scratch
            .get_or_insert_with(|| Ssim2Scratch::new(ctx.width, ctx.height));
        let (_, weighted_sum) = reference.compare_and_block_grad(
            &r,
            &g,
            &b,
            ctx.width,
            frozen.blocks.0,
            frozen.blocks.1,
            1.0,
            1.0,
            &[],
            &[],
            &mut [],
            &mut [],
            scratch,
        );
        ctx.budget.record_full_eval(ctx.n_vis, None);
        check_stop(ctx.stop)?;
        return Ok(vec![f64::from(
            (100.0 - ssim2_transform(weighted_sum)) as f32,
        )]);
    }
    let _ = (prices, prefilter);
    let loss = ctx.score_frame(
        objective,
        params,
        frozen.qf,
        state.cfl_map,
        frozen.layout,
        transform,
        &state.cur_sharp,
        false,
        &mut [],
    )?;
    ctx.budget.record_full_eval(ctx.n_vis, None);
    check_stop(ctx.stop)?;
    Ok(loss)
}

fn swap_levels(levels: &mut [GroupLevels], transform: &mut TransformOutput) {
    for group in levels {
        group.swap_into(transform);
    }
}
