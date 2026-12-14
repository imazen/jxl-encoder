// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! ExtraSlow's learned DC rounding on the writer's selected Modular tree.

use super::{
    BuiltEntropyCode, LiteralPrices, MemoryBudget, PreparedVarDctFrame, Proposal, Result,
    build_vardct_dc_stream_image, same_literal_tokens,
};
use crate::budget::vec_with_capacity_fallible;
use crate::entropy_coding::ans::ANSHistogramStrategy;
use crate::entropy_coding::encode_ans::refit_literal_distributions;
use crate::entropy_coding::token::Token;
use crate::error::check_stop;
use crate::modular::channel::Channel;
use crate::modular::tree::{Tree, tree_from_wire_tokens};
use crate::modular::tree_learn::{WpCacheMode, collect_residuals_with_tree_offset_with_budget_wp};
use crate::modular::tree_revisit::{TreeRaster, revisit_channel};
use crate::modular::tree_trellis::{Level, search_channel_with_predictor_levels};
use crate::vardct::common::DC_GROUP_DIM_IN_BLOCKS;
use crate::vardct::dc_band_search::compensate_blue_target;
use crate::vardct::mode2_loop::dc_spatial::SelectedModel;
use alloc::sync::Arc;

const ROW_LEVELS: usize = 16;
const MIN_PLANE_GAIN_BITS: f64 = 8.0;

struct Rounds<'a> {
    frame: &'a PreparedVarDctFrame<'a>,
    source: &'a [Vec<f32>; 3],
    tree: &'a Tree,
    model: &'a SelectedModel<'a>,
    prices: LiteralPrices<'a>,
    compensate_blue: bool,
    trace: bool,
    budget: Option<&'a Arc<MemoryBudget>>,
    stop: Option<&'a dyn enough::Stop>,
}

impl Rounds<'_> {
    fn target(&self, channel: usize, index: usize, y: i32, scales: [f32; 3], cfl: f32) -> f32 {
        let target = self.source[channel][index].mul_add(scales[channel], -(y as f32 * cfl));
        if channel == 2 && self.compensate_blue {
            compensate_blue_target(target, y, self.source[1][index], scales[2], scales[1])
        } else {
            target
        }
    }

    fn group(
        &self,
        g: usize,
        previous: &[Channel],
        stock: &Channel,
        channel: usize,
        lambda: f32,
    ) -> Result<Option<TrialPlane>> {
        let width = self.frame.xsize_blocks;
        let x0 = g % self.frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS;
        let y0 = g / self.frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS;
        let stream = (g + 1) as u32;
        let raster = TreeRaster {
            tree: self.tree,
            group_id: stream,
        };
        let params = self.frame.params;
        let scales = params
            .inv_dc_quant
            .map(|scale| scale * params.scale_dc * (1u32 << params.extra_dc_precision) as f32);
        let cfl = params.dc_cfl_factor(channel);
        if stock
            .data()
            .iter()
            .any(|&value| i16::try_from(value).is_err())
        {
            return Ok(None);
        }
        let group_width = stock.width();
        let group_height = stock.height();
        let mut targets = vec_with_capacity_fallible(self.budget.is_some(), stock.data().len())?;
        for y in 0..group_height {
            check_stop(self.stop)?;
            for x in 0..group_width {
                let luma = previous.first().map_or(0, |plane| plane.get(x, y));
                targets.push(self.target(channel, (y0 + y) * width + x0 + x, luma, scales, cfl));
            }
        }
        let target = |x, y| targets[y * group_width + x];
        let mut levels = stock.clone();
        let before = revisit_channel(
            &mut levels,
            previous,
            stream,
            self.tree,
            self.model.wp,
            self.budget,
            self.stop,
            |_, _, original, _| original,
        )?;
        let Some(after) = search_channel_with_predictor_levels::<ROW_LEVELS>(
            &mut levels,
            previous,
            raster,
            self.model.wp,
            self.budget,
            self.stop,
            |x, y, stock| trial_levels(stock, target(x, y)),
            |x, y, stock, pred| offer(stock, target(x, y), pred),
            |token| self.prices.cost(token).map(|bits| lambda * bits),
        )?
        else {
            return Ok(None);
        };

        let mut error = [0.0; 2];
        let mut changed = 0;
        for y in 0..stock.height() {
            for (x, (&old, &new)) in stock.row(y).iter().zip(levels.row(y)).enumerate() {
                let ideal = target(x, y);
                if ideal.is_finite() {
                    error[0] += f64::from(ideal - old as f32).powi(2);
                    error[1] += f64::from(ideal - new as f32).powi(2);
                }
                changed += usize::from(old != new);
            }
        }
        let sum = |tokens: &[Token]| {
            tokens
                .iter()
                .map(|&token| self.prices.cost(token).map_or(f64::INFINITY, f64::from))
                .sum()
        };
        let bits = [sum(&before), sum(&after)];
        Ok(Some(TrialPlane {
            levels,
            before,
            after,
            error,
            bits,
            changed,
        }))
    }
}

struct TrialPlane {
    levels: Channel,
    before: Vec<Token>,
    after: Vec<Token>,
    error: [f64; 2],
    bits: [f64; 2],
    changed: usize,
}

pub(in crate::vardct) fn offer(stock: i32, target: f32, level: i32) -> Option<Level> {
    if !target.is_finite() {
        return (level == stock).then_some(Level {
            value: level,
            distortion: 0.0,
        });
    }
    let limit = (target - stock as f32).abs().max(1.0);
    let value = level.clamp(i16::MIN as i32, i16::MAX as i32);
    let delta = target - value as f32;
    let forced = limit > 2.0 * f32::from(i16::MAX);
    if (forced && level != stock) || delta.abs() > limit {
        return None;
    }
    Some(Level {
        value,
        distortion: if forced { 0.0 } else { delta * delta },
    })
}

pub(in crate::vardct) fn trial_levels(stock: i32, target: f32) -> [Option<Level>; ROW_LEVELS] {
    let mut candidates = [None::<Level>; ROW_LEVELS];
    let mut count = 0;
    for level in [
        stock,
        target.floor() as i32,
        target.ceil() as i32,
        stock.saturating_sub(1),
        stock.saturating_add(1),
    ] {
        let Some(candidate) = offer(stock, target, level) else {
            continue;
        };
        if !candidates[..count]
            .iter()
            .flatten()
            .any(|old| old.value == candidate.value)
        {
            candidates[count] = Some(candidate);
            count += 1;
        }
    }
    candidates
}

#[allow(clippy::too_many_arguments)]
pub(in crate::vardct) fn propose(
    frame: &PreparedVarDctFrame<'_>,
    source: &[Vec<f32>; 3],
    model: &SelectedModel<'_>,
    compensate_blue: bool,
    strategy: ANSHistogramStrategy,
    trace: bool,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<Proposal>> {
    let Some(tree) = tree_from_wire_tokens(model.tree_tokens) else {
        return Ok(None);
    };
    let width = frame.xsize_blocks;
    let height = frame.ysize_blocks;
    if tree
        .iter()
        .any(|node| node.property < 0 && node.multiplier != 1)
        || source.iter().any(|plane| plane.len() != width * height)
    {
        return Ok(None);
    }
    let _working = MemoryBudget::reserve_opt(
        budget,
        width as u64 * height as u64 * 168
            + ((model.code.distributions.len() as u64) << model.code.log_alpha_size) * 128,
    )?;
    #[cfg(not(feature = "adaptive-rdo"))]
    let prices = LiteralPrices::new(model.code);
    #[cfg(feature = "adaptive-rdo")]
    let prices = LiteralPrices::for_adaptive(model.code);
    let rounds = Rounds {
        frame,
        source,
        tree: &tree,
        model,
        prices,
        compensate_blue,
        trace,
        budget,
        stop,
    };
    let n = model.dc_tokens.len();
    let mut images = Vec::with_capacity(n);
    for (g, expected) in model.dc_tokens.iter().enumerate() {
        let image =
            build_vardct_dc_stream_image(frame.quant_dc, g, frame.xsize_dc_groups, width, height)?;
        let recorded = collect_residuals_with_tree_offset_with_budget_wp(
            &image,
            &tree,
            (g + 1) as u32,
            0,
            model.wp,
            budget,
            WpCacheMode::Off,
            stop,
        )?;
        if !same_literal_tokens(&recorded, expected) {
            if trace {
                eprintln!("adaptive_dc_rounding skipped=selected-tree-replay-mismatch");
            }
            return Ok(None);
        }
        images.push(image);
    }

    let mut tokens = vec![Vec::new(); n];
    let mut changed = [0; 3];
    let mut before_sse = [0.0; 3];
    let mut after_sse = [0.0; 3];
    let lambda = 0.04 + (0.15 - 0.04) * (frame.params.distance - 1.0).clamp(0.0, 1.0);
    for (stream_channel, (channel, scale)) in [(1, 0.5), (0, 1.5), (2, 1.0)].into_iter().enumerate()
    {
        check_stop(stop)?;
        let weight = lambda * scale;
        let trials = crate::parallel::parallel_map(n, |g| {
            let (previous, rest) = images[g].channels.split_at(stream_channel);
            rounds.group(g, previous, &rest[0], channel, weight)
        })
        .into_iter()
        .collect::<Result<Option<Vec<_>>>>()?;
        let Some(trials) = trials else {
            if trace {
                eprintln!("adaptive_dc_rounding skipped=unpriced-or-too-many-row-levels");
            }
            return Ok(None);
        };
        let (bits, error) = trials
            .iter()
            .fold(([0.0; 2], [0.0; 2]), |(mut b, mut e), row| {
                for i in 0..2 {
                    b[i] += row.bits[i];
                    e[i] += row.error[i];
                }
                (b, e)
            });
        let keep = bits[1] + MIN_PLANE_GAIN_BITS < bits[0]
            && error[1] + f64::from(weight) * bits[1] < error[0] + f64::from(weight) * bits[0];
        if rounds.trace {
            eprintln!(
                "adaptive_dc_rounding plane={channel} lambda={weight:.6} bits={bits:?} sse={error:?} kept={keep}"
            );
        }
        before_sse[channel] = error[0];
        after_sse[channel] = if keep { error[1] } else { error[0] };
        for (g, trial) in trials.into_iter().enumerate() {
            if keep {
                images[g].channels[stream_channel] = trial.levels;
                tokens[g].extend(trial.after);
                changed[channel] += trial.changed;
            } else {
                tokens[g].extend(trial.before);
            }
        }
    }
    if changed == [0; 3] {
        return Ok(None);
    }
    let mut levels = frame.quant_dc.clone();
    for (g, image) in images.into_iter().enumerate() {
        let checked = collect_residuals_with_tree_offset_with_budget_wp(
            &image,
            &tree,
            (g + 1) as u32,
            0,
            model.wp,
            budget,
            WpCacheMode::Off,
            stop,
        )?;
        if !same_literal_tokens(&checked, &tokens[g]) {
            return Err(crate::error::Error::InvalidInput(
                "ExtraSlow DC candidate disagrees with selected-tree raster replay".into(),
            ));
        }
        let x0 = g % frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS;
        let y0 = g / frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS;
        for (plane, channel) in [1, 0, 2].into_iter().zip(image.channels) {
            for y in 0..channel.height() {
                levels[plane][y + y0][x0..x0 + channel.width()].copy_from_slice(channel.row(y));
            }
        }
    }
    let code = refresh_code(
        model,
        &tokens,
        strategy,
        cfg!(feature = "adaptive-rdo"),
        stop,
    )?;
    Ok(code.map(|code| Proposal {
        tokens,
        code: BuiltEntropyCode::Ans(code),
        levels: Some(levels),
        nodes: tree.len(),
        changed,
        before_sse,
        after_sse,
    }))
}

pub(in crate::vardct) fn refresh_code(
    model: &SelectedModel<'_>,
    tokens: &[Vec<Token>],
    strategy: ANSHistogramStrategy,
    allow_rebuild: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<crate::entropy_coding::encode_ans::OwnedAnsEntropyCode>> {
    let warmed = refit_literal_distributions(
        model.code,
        model.dc_tokens,
        tokens,
        model.metadata,
        strategy,
        stop,
    )?;
    if warmed.is_some() || !allow_rebuild {
        return Ok(warmed);
    }
    // A new symbol can overflow the frozen table. Rebuild the code on
    // the same tree, then let the serialized LF comparison decide.
    check_stop(stop)?;
    use crate::entropy_coding::encode_ans::{
        AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy_stop,
    };
    let streams: Vec<_> = tokens
        .iter()
        .chain(model.metadata)
        .map(Vec::as_slice)
        .collect();
    build_entropy_code_ans_from_token_groups_with_strategy_stop(
        &streams,
        model.code.context_map.len(),
        None,
        AnsBuildOptions {
            enhanced_clustering: true,
            optimize_uint_configs: true,
            total_pixel_hint: None,
            ans_strategy: strategy,
            libjxl_params: model.code.libjxl_log_alpha,
        },
        stop,
    )
    .map(Some)
}
