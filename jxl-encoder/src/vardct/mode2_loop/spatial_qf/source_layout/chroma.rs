// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::super::super::super::ac_trellis::chroma::Channel;
use super::super::super::super::bitstream::tokenize_ac_group_observed;
use super::super::super::extraslow_terminal::polish::{PreparedReference, image, invalid};
use super::super::{AdaptiveAcRate, GROUP_DIM_IN_BLOCKS, render_probe};
use super::{
    AdaptiveExchange, FrameState, Frozen, GroupRect, MemoryBudget, Mode2Context, Rect, Region,
    Result, check_stop, group_trellis, probe_reference,
};

fn channel_rate(state: &FrameState<'_>, frozen: &Frozen<'_>, channel: usize) -> AdaptiveAcRate {
    let (xb, yb) = frozen.blocks;
    let groups = frozen.columns * yb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let t = &*state.transform_out;
    let rates = crate::parallel::parallel_map(groups, |group| {
        let tokens = tokenize_ac_group_observed(
            group,
            xb,
            yb,
            frozen.columns,
            &t.quant_ac,
            &t.nzeros,
            &t.raw_nzeros,
            state.quant_field,
            state.ac_strategy,
            frozen.coding.contexts,
            frozen.coding.orders,
            frozen.coding.used_orders,
            &frozen.config,
            &[channel],
            |_, _, _| {},
        );
        frozen.prices.adaptive_rate(&tokens[0])
    });
    let mut rate = frozen.prices.empty_adaptive_rate();
    for group in rates {
        rate.merge(&group);
    }
    rate
}

fn deficit(
    ctx: &mut Mode2Context<'_>,
    state: &FrameState<'_>,
    frozen: &Frozen<'_>,
    reference: &PreparedReference,
) -> Result<f64> {
    let (planes, stride) = render_probe(
        ctx,
        state,
        frozen,
        state.quant_field,
        state.transform_out,
        true,
    )?;
    let input = image(Region {
        pixels: planes.each_ref().map(Vec::as_slice),
        rect: Rect::full(ctx.width, ctx.height),
        stride,
    })?;
    let scalar = reference.compare(input).map_err(invalid)?;
    ctx.budget.record_full_eval(ctx.n_vis, None);
    Ok(f64::from((100.0 - scalar) as f32))
}

pub(super) fn apply(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    frozen: &Frozen<'_>,
    exchange: AdaptiveExchange,
    shared_reference: Option<&PreparedReference>,
) -> Result<bool> {
    let _memory = MemoryBudget::reserve_opt(ctx.encoder.budget.as_ref(), ctx.n_vis as u64 * 96)?;
    let owned_reference = if shared_reference.is_none() {
        Some(probe_reference(ctx)?)
    } else {
        None
    };
    let reference = shared_reference
        .or(owned_reference.as_ref())
        .expect("SSIMULACRA2 reference");
    let mut rates = [0, 1, 2].map(|c| channel_rate(state, frozen, c));
    let mut bits = frozen.adaptive_bits(&rates);
    let mut merit = exchange.merit(deficit(ctx, state, frozen, reference)?, bits);
    let (xb, yb) = frozen.blocks;
    let groups = frozen.columns * yb.div_ceil(GROUP_DIM_IN_BLOCKS);
    let mut accepted = 0;
    for (channel, minimum) in [(Channel::X, 1), (Channel::B, 2)] {
        let c = channel.index();
        let mut tried = 1u8 << *channel.scale_mut(state.params);
        for step in [1, -1] {
            loop {
                check_stop(ctx.stop)?;
                let current = *channel.scale_mut(state.params);
                let Some(next) = current
                    .checked_add_signed(step)
                    .filter(|v| (minimum..=7).contains(v))
                else {
                    break;
                };
                let flag = 1u8 << next;
                if tried & flag != 0 || !ctx.budget.can_afford_full_evals(1) {
                    break;
                }
                tried |= flag;
                let mut params = state.params.clone();
                *channel.scale_mut(&mut params) = next;
                let mut trellis = group_trellis(
                    ctx,
                    state,
                    state.ac_strategy,
                    frozen.coding,
                    &frozen.prices,
                    &ctx.knobs,
                    [32; 3],
                );
                trellis.params = &params;
                let mut levels = crate::parallel::parallel_map(groups, |group| {
                    trellis.repriced_chroma_group(
                        GroupRect::at(group, frozen.columns, frozen.blocks),
                        (ctx.width, ctx.height),
                        |x, y| state.quant_field[y * xb + x],
                        channel,
                        state.transform_out,
                        ctx.stop,
                    )
                })
                .into_iter()
                .collect::<Result<Vec<_>>>()?;
                for group in &mut levels {
                    group.swap_into(state.transform_out);
                }
                core::mem::swap(&mut params, state.params);
                let rate = channel_rate(state, frozen, c);
                let next_bits = frozen.adaptive_bits(
                    rates
                        .iter()
                        .enumerate()
                        .map(|(k, a)| if c == k { &rate } else { a }),
                );
                let score = deficit(ctx, state, frozen, reference);
                let next_merit = score
                    .as_ref()
                    .is_ok_and(|&d| exchange.merit(d, next_bits) > merit + 1e-6);
                if ctx.trace {
                    eprintln!(
                        "adaptive_source_chroma channel={c} scale={current}->{next} bits={bits:.3}->{next_bits:.3} loss={score:?} accepted={next_merit}"
                    );
                }
                if next_merit {
                    merit = exchange.merit(score?, next_bits);
                    bits = next_bits;
                    rates[c] = rate;
                    accepted += 1;
                } else {
                    core::mem::swap(&mut params, state.params);
                    for group in &mut levels {
                        group.swap_into(state.transform_out);
                    }
                    score?;
                    break;
                }
            }
        }
    }
    if accepted != 0 {
        state.invalidate_entropy();
    }
    Ok(accepted != 0)
}
