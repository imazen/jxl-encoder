// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Source-domain chroma DC band search. The result is a DC step and a plane
//! of ordinary VarDCT levels, so the bitstream needs no new transform.

use super::common::DC_GROUP_DIM_IN_BLOCKS;
use super::dc_haar::{BandLattice, MAX_LEVEL, choose_bands};
use super::dc_rate_model::{gradient_bits, weighted_bits};
use super::dc_tree_learn::build_wp_fixed_dc_tree;
use super::frame::DistanceParams;
use super::transform::TransformOutput;
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::error::{Error, Result, check_stop};
use crate::modular::predictor::WeightedPredictorState;
use alloc::sync::Arc;

#[derive(Clone, Copy)]
pub(super) enum Trial {
    Gradient,
    Weighted,
    WeightedLumaCoupled,
    AfterTilesLumaCoupled,
    AfterTilesSource,
    WeightedXStep,
    Mode2LumaCoupled,
}

impl Trial {
    pub(super) fn from_env() -> Option<Self> {
        match std::env::var("IMAZEN_JXLRDO_CHROMA_DC").as_deref() {
            Ok("haar-v1") => Some(Self::Gradient),
            Ok("haar-wp-v1") => Some(Self::Weighted),
            Ok("haar-wp-coupled-v1") => Some(Self::WeightedLumaCoupled),
            Ok("haar-wp-coupled-after-tiles-v1") => Some(Self::AfterTilesLumaCoupled),
            Ok("haar-wp-xstep-v1") => Some(Self::WeightedXStep),
            Ok("haar-wp-mode2-v1") => Some(Self::Mode2LumaCoupled),
            _ => None,
        }
    }

    pub(super) fn use_mode2(self) -> bool {
        matches!(self, Self::Mode2LumaCoupled)
    }

    pub(super) fn after_tiles(self) -> bool {
        matches!(self, Self::AfterTilesLumaCoupled)
    }
}

#[cfg(feature = "ssim2-loop")]
pub(super) mod cfl;
#[cfg(feature = "ssim2-loop")]
pub(super) mod flat;

pub(super) fn compensate_blue_target(
    target: f32,
    y: i32,
    source_y: f32,
    scale_b: f32,
    scale_y: f32,
) -> f32 {
    let y_error = (y as f32 / scale_y) - source_y;
    target + (0.75 * scale_b) * y_error
}

/// Blue target arithmetic from ExtraSlow's signaled Y and B steps.
#[cfg(feature = "ssim2-loop")]
#[derive(Clone, Copy)]
pub(super) struct SourceBlueTarget {
    scale: f32,
    luma_step: f32,
}

#[cfg(feature = "ssim2-loop")]
impl SourceBlueTarget {
    pub(super) fn new(params: &DistanceParams) -> Self {
        let steps = params.dc_quant_custom.unwrap_or(super::quant::DC_QUANT);
        Self {
            scale: params.inv_dc_quant[2]
                * params.scale_dc
                * (1u32 << params.extra_dc_precision) as f32,
            luma_step: steps[1] * params.inv_dc_quant[2],
        }
    }

    pub(super) fn adjust(self, target: f32, luma: i32, source_y: f32) -> f32 {
        let madd = super::adaptive_rdo::madd;
        let error = madd(luma as f32, self.luma_step, -source_y * self.scale);
        madd(0.75, error, target)
    }
}

pub(super) fn refine_chroma(
    transform: &mut TransformOutput,
    params: &mut DistanceParams,
    width: usize,
    height: usize,
    trial_kind: Trial,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    if width < 2 || height < 2 {
        return Ok(());
    }
    let overflow = || Error::DimensionOverflow {
        width,
        height,
        channels: 3,
    };
    let count = width.checked_mul(height).ok_or_else(overflow)?;
    let bytes = (count as u64).checked_mul(12).ok_or_else(overflow)?;
    let _reservation = MemoryBudget::reserve_opt(budget, bytes)?;
    let fallible = budget.is_some_and(|budget| budget.is_fallible());
    let mut targets = vec_with_capacity_fallible(fallible, count)?;
    let mut trial = vec_with_capacity_fallible(fallible, count)?;
    let mut best = vec_with_capacity_fallible(fallible, count)?;
    best.resize(count, 0);
    let mut wp_price = match trial_kind {
        Trial::Gradient | Trial::AfterTilesSource => None,
        Trial::Weighted
        | Trial::WeightedLumaCoupled
        | Trial::AfterTilesLumaCoupled
        | Trial::WeightedXStep
        | Trial::Mode2LumaCoupled => {
            let (tree, contexts) =
                build_wp_fixed_dc_tree(count.checked_mul(3).ok_or_else(overflow)?, 8);
            debug_assert!(contexts <= 34);
            let state = WeightedPredictorState::with_defaults_and_budget(
                width.min(DC_GROUP_DIM_IN_BLOCKS),
                budget,
            )?;
            Some((tree, state))
        }
    };
    let mut price = |levels: &[i32], width| match &mut wp_price {
        Some((tree, state)) => weighted_bits(levels, width, tree, state),
        None => gradient_bits(levels, width),
    };
    let precision = (1u32 << params.extra_dc_precision) as f32;
    let error_ratio = if params.distance >= 3.0 { 1.15 } else { 1.0 };
    let trace = std::env::var_os("IMAZEN_JXLRDO_CHROMA_DC_TRACE").as_deref() == Some("1".as_ref());
    let source_order = matches!(trial_kind, Trial::AfterTilesSource);
    #[cfg(feature = "adaptive-rdo")]
    let mut source_predictor = source_order
        .then(|| {
            WeightedPredictorState::with_defaults_and_budget(
                width.min(DC_GROUP_DIM_IN_BLOCKS),
                budget,
            )
        })
        .transpose()?;
    for channel in [0usize, 2] {
        check_stop(stop)?;
        let mut steps = params.dc_quant_custom.unwrap_or(super::quant::DC_QUANT);
        let stock_step = steps[channel];
        let mut base = stock_step;
        let inv_factor = params.inv_dc_quant[channel] * params.scale_dc * precision;
        let cfl = params.dc_cfl_factor(channel);
        let couple_luma = channel == 2
            && matches!(
                trial_kind,
                Trial::WeightedLumaCoupled
                    | Trial::AfterTilesLumaCoupled
                    | Trial::AfterTilesSource
                    | Trial::WeightedXStep
                    | Trial::Mode2LumaCoupled
            );
        let inv_luma = params.inv_dc_quant[1] * params.scale_dc * precision;
        #[cfg(feature = "ssim2-loop")]
        let source_blue = SourceBlueTarget::new(params);
        targets.clear();
        trial.clear();
        for (y, source) in transform.float_dc[channel][..count]
            .chunks_exact(width)
            .enumerate()
        {
            let row_y = &transform.quant_dc[1][y][..width];
            let row_targets = source.iter().zip(row_y).map(|(&dc, &luma)| {
                let predictor = -(luma as f32) * cfl;
                if source_order {
                    super::adaptive_rdo::madd(dc, inv_factor, predictor)
                } else {
                    dc * inv_factor + predictor
                }
            });
            if couple_luma {
                // Retain the final decoded luma. Redistribute part of its
                // quantization error to blue in the blue lattice's units.
                let row_source_y = &transform.float_dc[1][y * width..(y + 1) * width];
                for ((target, &luma), &source_y) in row_targets.zip(row_y).zip(row_source_y) {
                    #[cfg(feature = "ssim2-loop")]
                    let adjusted = if source_order {
                        source_blue.adjust(target, luma, source_y)
                    } else {
                        compensate_blue_target(target, luma, source_y, inv_factor, inv_luma)
                    };
                    #[cfg(not(feature = "ssim2-loop"))]
                    let adjusted =
                        compensate_blue_target(target, luma, source_y, inv_factor, inv_luma);
                    targets.push(adjusted);
                    if !source_order {
                        trial.push(adjusted.round() as i32);
                    }
                }
                if source_order {
                    trial.extend_from_slice(&transform.quant_dc[channel][y][..width]);
                }
            } else {
                targets.extend(row_targets);
                trial.extend_from_slice(&transform.quant_dc[channel][y][..width]);
            }
        }
        if couple_luma
            && (targets.iter().any(|target| !target.is_finite())
                || trial.iter().any(|level| level.unsigned_abs() > MAX_LEVEL))
        {
            continue;
        }
        if channel == 0
            && matches!(trial_kind, Trial::WeightedXStep)
            && let Some(step) = super::dc_x_step::choose_x_step(
                &targets, width, base, &mut trial, &mut best, &mut price, budget, stop,
            )?
        {
            let scale = (step / base).recip();
            for target in &mut targets {
                *target *= scale;
            }
            core::mem::swap(&mut trial, &mut best);
            base = step;
            if trace {
                std::eprintln!(
                    "dc-x-step channel={channel} stock_step={stock_step} wire_step={base}"
                );
            }
        }
        let fine = crate::f16::f16_roundtrip(base * 64.0)? / 128.0;
        let choice = if fine > 0.0 && fine < base {
            let ratio = fine / base;
            let lattice = if source_order {
                let mut finer_params = params.clone();
                finer_params.inv_dc_quant[channel] = fine.recip();
                BandLattice::Source {
                    ratio,
                    luma: &transform.quant_dc[1],
                    coarse_cfl: cfl,
                    fine_cfl: finer_params.dc_cfl_factor(channel),
                }
            } else {
                BandLattice::Native(ratio)
            };
            choose_bands(
                &targets,
                width,
                lattice,
                error_ratio,
                &mut trial,
                &mut best,
                |levels, width| {
                    #[cfg(feature = "adaptive-rdo")]
                    if let Some(predictor) = &mut source_predictor {
                        return super::dc_rate_model::source_weighted_bits(
                            levels, width, predictor, stop,
                        );
                    }
                    Ok(price(levels, width))
                },
                || check_stop(stop),
                |detail, error, bits| {
                    if trace {
                        std::eprintln!(
                            "dc-band-quote channel={channel} detail={detail:?} error={error:.12} bits={bits:?}"
                        );
                    }
                },
            )?
        } else {
            None
        };
        let (levels, step) = if let Some(choice) = choice {
            if trace {
                std::eprintln!(
                    "dc-band channel={channel} stock_step={base} wire_step={fine} detail={} error={} predicted_bits={}",
                    choice.detail,
                    choice.error,
                    choice.bits,
                );
            }
            (&best, fine)
        } else if (couple_luma && !source_order) || base != stock_step {
            for (level, target) in trial.iter_mut().zip(&targets) {
                *level = target.round() as i32;
            }
            if trace && couple_luma {
                std::eprintln!("dc-luma-coupled channel={channel} wire_step={base}");
            }
            (&trial, base)
        } else {
            continue;
        };
        if step != stock_step {
            steps[channel] = step;
            params.dc_quant_custom = Some(steps);
            params.inv_dc_quant[channel] = 1.0 / step;
        }
        for (row, levels) in transform.quant_dc[channel]
            .iter_mut()
            .zip(levels.chunks_exact(width))
        {
            row[..width].copy_from_slice(levels);
        }
    }
    Ok(())
}
