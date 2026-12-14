// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Adjudicate source-band DC proposals under the active full-frame objective.

use super::super::dc_band_search::{Trial, refine_chroma};
use super::super::rdo_oracle::IqaObjective;
use super::state::{EntropyCache, FrameState, Mode2Context};
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::error::{Error, Result};

pub(super) fn run(
    ctx: &mut Mode2Context<'_>,
    state: &mut FrameState<'_>,
    objective: &mut IqaObjective,
    trial: Trial,
) -> Result<()> {
    let width = ctx.xsize_blocks;
    let height = ctx.ysize_blocks;
    let budget = ctx.encoder.budget.as_ref();
    let samples = ctx
        .num_blocks
        .checked_mul(2)
        .ok_or(Error::DimensionOverflow {
            width,
            height,
            channels: 2,
        })?;
    let _guard = MemoryBudget::reserve_opt(budget, samples as u64 * size_of::<i32>() as u64)?;
    let mut before = vec_with_capacity_fallible(budget.is_some_and(|b| b.is_fallible()), samples)?;
    for channel in [0, 2] {
        for row in &state.transform_out.quant_dc[channel][..height] {
            before.extend_from_slice(&row[..width]);
        }
    }
    let mut params = state.params.clone();
    let outcome = (|| -> Result<_> {
        refine_chroma(
            state.transform_out,
            &mut params,
            width,
            height,
            trial,
            budget,
            ctx.stop,
        )?;
        let current_levels = [0, 2].into_iter().flat_map(|c| {
            state.transform_out.quant_dc[c][..height]
                .iter()
                .flat_map(|row| &row[..width])
        });
        if params.inv_dc_quant == state.params.inv_dc_quant && current_levels.eq(before.iter()) {
            return Ok(None);
        }
        let entropy = EntropyCache::rebuild(
            ctx.encoder,
            state.transform_out,
            state.ac_strategy,
            state.quant_field,
            &params,
            width,
            height,
            &ctx.knobs,
        )?;
        let (losses, mut bits) = ctx.eval_full(
            objective,
            &params,
            state.quant_field,
            state.cfl_map,
            state.ac_strategy,
            state.transform_out,
            &state.cur_sharp,
            &entropy.bcm,
            entropy.custom_orders.as_deref(),
            entropy.used_orders,
            &entropy.ans_cost,
            &entropy.dc_emp,
            false,
            &mut [],
        )?;
        if state.params.dc_quant_custom.is_none() && params.dc_quant_custom.is_some() {
            bits += 48.0; // Three F16 DC values in LFGlobal.
        }
        let cost =
            ctx.estimate_decode_cost(&params, state.ac_strategy, state.epf_sharpness.is_some());
        let rate_delta = 100.0 * (bits.max(1.0) / state.cur_bits.max(1.0)).ln();
        let (accept, net) = objective.eval_move_with_decode(
            &state.cur_losses,
            &losses,
            rate_delta,
            state.cur_decode_cost,
            cost,
        );
        if ctx.trace {
            std::eprintln!(
                "[MODE2:dc-bands] accept={accept} rate={rate_delta:+.2}% net={net:+.2}%",
            );
        }
        Ok(accept.then_some((entropy, losses, bits, cost)))
    })();

    match outcome {
        Ok(Some((entropy, losses, bits, cost))) => {
            *state.params = params;
            state.put_entropy(entropy);
            state.cur_losses = losses;
            state.cur_bits = bits;
            state.cur_decode_cost = cost;
            Ok(())
        }
        rejected => {
            let rows = [0, 2].into_iter().zip(before.chunks_exact(ctx.num_blocks));
            for (channel, levels) in rows {
                for (dst, src) in state.transform_out.quant_dc[channel][..height]
                    .iter_mut()
                    .zip(levels.chunks_exact(width))
                {
                    dst[..width].copy_from_slice(src);
                }
            }
            rejected.map(|_| ())
        }
    }
}
