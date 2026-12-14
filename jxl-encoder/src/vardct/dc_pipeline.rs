// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! VarDCT LF predictor selection, causal rounding and decoded spatial polish.
//! All three passes use the selected Modular tree and the real wire counter.

#![allow(clippy::too_many_arguments)]
use super::bitstream::{PreparedVarDctFrame, build_vardct_dc_stream_image};
use super::encoder::VarDctEncoder;
use super::entropy_code::BuiltEntropyCode;
use super::mode2_loop::dc_spatial::{self, OriginalDc, SelectedModel};
use super::{dc_entropy_refit, dc_leaf_refit};
use crate::budget::MemoryBudget;
use crate::entropy_coding::token::Token;
use crate::error::{Result, check_stop};
use crate::modular::channel::ModularImage;
use crate::modular::predictor::WeightedPredictorParams;
use crate::modular::tree::{Tree, tree_from_wire_tokens};
use crate::modular::tree_learn::{WpCacheMode, collect_residuals_with_tree_offset_with_budget_wp};
#[cfg(feature = "adaptive-rdo-polish")]
use crate::vardct::adaptive_rdo::study_arm;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Trial {
    Base,
    Predictor,
    Rounding,
    Spatial,
    Trellis,
    TrellisRepick,
    TwoPassTrellis,
    AdaptiveControl,
    AdaptiveRounding {
        compensate_blue: bool,
        polish: bool,
        predictor: bool,
    },
}

impl Trial {
    pub(super) fn from_adaptive(policy: super::adaptive_rdo::dc_policy::Policy) -> Self {
        if policy.learned() {
            Self::AdaptiveRounding {
                compensate_blue: policy.chroma_bands(),
                polish: policy.polish(),
                predictor: policy.predictor(),
            }
        } else {
            Self::AdaptiveControl
        }
    }

    pub(super) fn from_env() -> Option<Self> {
        match std::env::var("IMAZEN_JXLRDO_DC_PIPELINE").as_deref() {
            Ok("base-v1") => Some(Self::Base),
            Ok("predictor-v1") => Some(Self::Predictor),
            Ok("round-v1") => Some(Self::Rounding),
            Ok("spatial-v1") => Some(Self::Spatial),
            Ok("row-trellis-v1") => Some(Self::Trellis),
            Ok("row-trellis-repick-v1") => Some(Self::TrellisRepick),
            Ok("two-pass-trellis-v1") => Some(Self::TwoPassTrellis),
            _ => None,
        }
    }
}

pub(super) struct CodedDc {
    pub(super) tree_tokens: Option<Vec<(u32, u32)>>,
    pub(super) tokens: Vec<Vec<Token>>,
    pub(super) code: BuiltEntropyCode<'static>,
    pub(super) wp: WeightedPredictorParams,
    pub(super) levels: Option<super::transform::DcLevels>,
    bits: usize,
}

type Measure<'a> = dyn Fn(
        &[(u32, u32)],
        &BuiltEntropyCode<'_>,
        &[Vec<Token>],
        &WeightedPredictorParams,
    ) -> Result<usize>
    + 'a;

#[allow(clippy::too_many_arguments)]
pub(super) fn refine(
    trial: Trial,
    encoder: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    source_dc: &[Vec<f32>; 3],
    source: &[[f32; 3]],
    original: SelectedModel<'_>,
    old_lf_bits: usize,
    hf_bits: usize,
    measure: &Measure<'_>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<CodedDc>> {
    let trace =
        std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT_TRACE").as_deref() == Some("1".as_ref());
    if trial == Trial::AdaptiveControl {
        return Ok(None);
    }
    if let Trial::AdaptiveRounding {
        compensate_blue,
        polish,
        predictor,
    } = trial
    {
        // As in ExtraSlow, select predictor parameters on the fixed tree
        // before offering new DC levels under that tree and its new code.
        #[cfg(feature = "adaptive-rdo-polish")]
        let source_order = frame.dc_polish_source.is_some()
            && study_arm("IMAZEN_JXLRDO_ADAPTIVE_DC_REFIT").as_deref()
                == Some("source-v1".as_ref());
        #[cfg(not(feature = "adaptive-rdo-polish"))]
        let source_order = false;
        let mut rounded = None;
        if cfg!(feature = "adaptive-rdo") && !source_order {
            rounded = select_leaf_predictors(
                encoder,
                frame,
                &original,
                old_lf_bits,
                measure,
                trace,
                true,
                stop,
            )?;
        }
        if predictor || source_order {
            let model = view(&original, rounded.as_ref());
            let bits = rounded.as_ref().map_or(old_lf_bits, |dc| dc.bits);
            if let Some(mut candidate) = select_predictor(
                encoder,
                frame,
                &model,
                bits,
                measure,
                trace,
                source_order,
                stop,
            )? {
                candidate.tree_tokens = rounded.and_then(|dc| dc.tree_tokens);
                rounded = Some(candidate);
            }
        }
        let before_bits = rounded.as_ref().map_or(old_lf_bits, |dc| dc.bits);
        let model = view(&original, rounded.as_ref());
        if let Some(candidate) = dc_entropy_refit::adaptive::propose(
            frame,
            source_dc,
            &model,
            compensate_blue,
            encoder.profile.ans_histogram_strategy_vardct,
            trace,
            encoder.budget.as_ref(),
            stop,
        )? {
            let bits = measure(
                model.tree_tokens,
                &candidate.code,
                &candidate.tokens,
                model.wp,
            )?;
            let accepted = source_order || full_bytes_saved(before_bits, bits) != 0;
            dc_entropy_refit::Trial::for_pipeline(true).trace_decision(
                &candidate,
                before_bits,
                bits,
                accepted,
            );
            if accepted {
                let wp = *model.wp;
                rounded = Some(CodedDc {
                    tree_tokens: rounded.as_mut().and_then(|dc| dc.tree_tokens.take()),
                    tokens: candidate.tokens,
                    code: candidate.code,
                    wp,
                    levels: candidate.levels,
                    bits,
                });
            }
        }
        #[cfg(feature = "adaptive-rdo-polish")]
        if let Some(source) = frame.dc_polish_source {
            let working = PreparedVarDctFrame {
                quant_dc: rounded
                    .as_ref()
                    .and_then(|dc| dc.levels.as_ref())
                    .unwrap_or(frame.quant_dc),
                ..*frame
            };
            let model = view(&original, rounded.as_ref());
            let proposal = match dc_spatial::source::polish(
                encoder, &working, source_dc, &model, source, stop,
            ) {
                Err(crate::error::Error::AllocationLimit { .. }) => None,
                outcome => outcome?,
            };
            if let Some(candidate) = proposal {
                let bits = measure(
                    model.tree_tokens,
                    &candidate.code,
                    &candidate.tokens,
                    model.wp,
                )?;
                let wp = *model.wp;
                return Ok(Some(CodedDc {
                    tree_tokens: rounded.as_mut().and_then(|dc| dc.tree_tokens.take()),
                    tokens: candidate.tokens,
                    code: candidate.code,
                    wp,
                    levels: Some(candidate.levels),
                    bits,
                }));
            }
            return Ok(rounded);
        }

        if polish {
            let mut candidate = polish_selected(
                encoder,
                frame,
                source_dc,
                source,
                &original,
                rounded.as_ref(),
                old_lf_bits,
                (old_lf_bits + hf_bits).max(1),
                None,
                measure,
                stop,
            )?;
            if let Some(candidate) = candidate.as_mut() {
                candidate.tree_tokens = rounded.as_mut().and_then(|dc| dc.tree_tokens.take());
            }
            return Ok(candidate.or(rounded));
        }
        return Ok(rounded);
    }

    // Incumbent/candidate token buffers, group levels and whole-frame DC planes.
    let _guard = MemoryBudget::reserve_opt(
        encoder.budget.as_ref(),
        frame.xsize_blocks as u64 * frame.ysize_blocks as u64 * 168,
    )?;
    let mut best = select_predictor(
        encoder,
        frame,
        &original,
        old_lf_bits,
        measure,
        trace,
        false,
        stop,
    )?;
    if trial == Trial::Predictor {
        return Ok(best);
    }

    let round = dc_entropy_refit::Trial::for_pipeline(matches!(
        trial,
        Trial::Trellis | Trial::TrellisRepick | Trial::TwoPassTrellis
    ));
    let before_bits = best.as_ref().map_or(old_lf_bits, |c| c.bits);
    let frame_bits = (before_bits + hf_bits).max(1);
    let model = view(&original, best.as_ref());
    let mut native_baseline = None;
    if let Some(candidate) = dc_entropy_refit::propose(
        round,
        frame,
        source_dc,
        model.tree_tokens,
        model.dc_tokens,
        model.metadata,
        model.code,
        model.wp,
        encoder.profile.ans_histogram_strategy_vardct,
        encoder.budget.as_ref(),
        stop,
        true,
    )? {
        let bits = measure(
            model.tree_tokens,
            &candidate.code,
            &candidate.tokens,
            model.wp,
        )?;
        let saved = full_bytes_saved(before_bits, bits);
        let accepted = if let Some(levels) = candidate.levels.as_ref().filter(|_| saved != 0) {
            let (keep, loss) = dc_spatial::accept_rounding(
                encoder, frame, source, levels, saved, frame_bits, trace, stop,
            )?;
            native_baseline = loss;
            keep
        } else {
            false
        };
        round.trace_decision(&candidate, before_bits, bits, accepted);
        if accepted {
            best = Some(CodedDc {
                tree_tokens: None,
                tokens: candidate.tokens,
                code: candidate.code,
                wp: *model.wp,
                levels: candidate.levels,
                bits,
            });
        }
    }
    if trial == Trial::Rounding {
        return Ok(best);
    }

    if let Some(candidate) = polish_selected(
        encoder,
        frame,
        source_dc,
        source,
        &original,
        best.as_ref(),
        before_bits,
        frame_bits,
        native_baseline,
        measure,
        stop,
    )? {
        best = Some(candidate);
    }
    if matches!(trial, Trial::TrellisRepick | Trial::TwoPassTrellis) {
        let model = view(&original, best.as_ref());
        let frame = PreparedVarDctFrame {
            quant_dc: best
                .as_ref()
                .and_then(|b| b.levels.as_ref())
                .unwrap_or(frame.quant_dc),
            ..*frame
        };
        let bits = best.as_ref().map_or(old_lf_bits, |b| b.bits);
        if let Some(mut candidate) =
            select_leaf_predictors(encoder, &frame, &model, bits, measure, trace, false, stop)?
        {
            candidate.levels = best.and_then(|b| b.levels);
            best = Some(candidate);
        }
    }
    Ok(best)
}

#[allow(clippy::too_many_arguments)]
fn polish_selected(
    encoder: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    source_dc: &[Vec<f32>; 3],
    source: &[[f32; 3]],
    original: &SelectedModel<'_>,
    current: Option<&CodedDc>,
    before_bits: usize,
    frame_bits: usize,
    baseline: Option<f64>,
    measure: &Measure<'_>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<CodedDc>> {
    let working = PreparedVarDctFrame {
        quant_dc: current
            .and_then(|dc| dc.levels.as_ref())
            .unwrap_or(frame.quant_dc),
        ..*frame
    };
    let before_polish = current.map_or(before_bits, |dc| dc.bits);
    let model = view(original, current);
    let wp = model.wp;
    let selected_tree = model.tree_tokens;
    let polished = dc_spatial::polish(
        encoder,
        &working,
        source_dc,
        source,
        model,
        frame_bits,
        Some(OriginalDc {
            levels: frame.quant_dc,
            native_loss: baseline.filter(|_| {
                std::env::var_os("IMAZEN_JXLRDO_DC_SCORE")
                    .is_some_and(|arm| arm == "share-baseline-v1")
            }),
        }),
        |code, tokens| {
            let bits = measure(selected_tree, code, tokens, wp)?;
            let saved = full_bytes_saved(before_bits, bits);
            Ok((full_bytes_saved(before_polish, bits) != 0).then_some(saved))
        },
        stop,
    )?;
    polished
        .map(|candidate| {
            let bits = measure(selected_tree, &candidate.code, &candidate.tokens, wp)?;
            Ok(CodedDc {
                tree_tokens: None,
                tokens: candidate.tokens,
                code: candidate.code,
                wp: *wp,
                levels: Some(candidate.levels),
                bits,
            })
        })
        .transpose()
}

fn build_groups(frame: &PreparedVarDctFrame<'_>, n: usize) -> Result<Vec<ModularImage>> {
    (0..n)
        .map(|g| {
            build_vardct_dc_stream_image(
                frame.quant_dc,
                g,
                frame.xsize_dc_groups,
                frame.xsize_blocks,
                frame.ysize_blocks,
            )
        })
        .collect()
}

fn select_leaf_predictors(
    encoder: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    original: &SelectedModel<'_>,
    before_bits: usize,
    measure: &Measure<'_>,
    trace: bool,
    adaptive: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<CodedDc>> {
    let Some(tree) = tree_from_wire_tokens(original.tree_tokens) else {
        return Ok(None);
    };
    let images = build_groups(frame, original.dc_tokens.len())?;
    let Some(fitted) = dc_leaf_refit::repick(
        &tree,
        &images,
        original,
        adaptive,
        encoder.budget.as_ref(),
        stop,
    )?
    else {
        if trace {
            eprintln!("dc_leaf_refit no_candidate");
        }
        return Ok(None);
    };
    let tokens = retokenize(encoder, &images, &fitted.tree, original.wp, stop)?;
    let Some(code) = dc_entropy_refit::adaptive::refresh_code(
        original,
        &tokens,
        encoder.profile.ans_histogram_strategy_vardct,
        adaptive,
        stop,
    )?
    else {
        return Ok(None);
    };
    let code = BuiltEntropyCode::Ans(code);
    let bits = measure(&fitted.wire, &code, &tokens, original.wp)?;
    let accepted = full_bytes_saved(before_bits, bits) != 0;
    if trace {
        eprintln!(
            "dc_leaf_refit changed={} protected={} lf_before={before_bits} lf_after={bits} accepted={accepted}",
            fitted.changed, fitted.protected
        );
    }
    Ok(accepted.then_some(CodedDc {
        tree_tokens: Some(fitted.wire),
        tokens,
        code,
        wp: *original.wp,
        levels: None,
        bits,
    }))
}

fn view<'a>(original: &'a SelectedModel<'_>, chosen: Option<&'a CodedDc>) -> SelectedModel<'a> {
    let (wp, dc_tokens, code) = match chosen {
        Some(CodedDc {
            wp,
            tokens,
            code: BuiltEntropyCode::Ans(code),
            ..
        }) => (wp, tokens.as_slice(), code),
        Some(_) => unreachable!("literal Modular DC pipeline uses ANS"),
        None => (original.wp, original.dc_tokens, original.code),
    };
    SelectedModel {
        tree_tokens: chosen
            .and_then(|dc| dc.tree_tokens.as_deref())
            .unwrap_or(original.tree_tokens),
        metadata: original.metadata,
        wp,
        dc_tokens,
        code,
    }
}

fn full_bytes_saved(before_bits: usize, after_bits: usize) -> usize {
    // The TOC and single-section payload round up independently in the writer.
    // A full-byte reduction remains a reduction at every incoming bit offset.
    before_bits.saturating_sub(after_bits) / 8 * 8
}

fn select_predictor(
    encoder: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    original: &SelectedModel<'_>,
    original_bits: usize,
    measure: &Measure<'_>,
    trace: bool,
    source_order: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<CodedDc>> {
    let Some(tree) = tree_from_wire_tokens(original.tree_tokens) else {
        return Ok(None);
    };
    let images = build_groups(frame, original.dc_tokens.len())?;
    let tokenize = |wp: &WeightedPredictorParams| retokenize(encoder, &images, &tree, wp, stop);
    let replay = tokenize(original.wp)?;
    // Fresh tokenization never emits LZ77 lengths, so whole-token equality
    // also rejects a stored stream that LZ77 has rewritten.
    if !replay
        .iter()
        .zip(original.dc_tokens)
        .all(|(group, stored)| group[..] == stored[..])
    {
        if trace {
            eprintln!("dc_pipeline_predictor skipped=selected-tree-replay-mismatch");
        }
        return Ok(None);
    }
    drop(replay);

    let offer = |wp: WeightedPredictorParams,
                 mode,
                 incumbent: Option<&CodedDc>|
     -> Result<Option<CodedDc>> {
        check_stop(stop)?;
        let model = view(original, incumbent.filter(|_| source_order));
        let best_bits = incumbent.map_or(original_bits, |dc| dc.bits);
        if wp == *model.wp {
            return Ok(None);
        }
        let tokens = tokenize(&wp)?;
        #[cfg(feature = "adaptive-rdo-polish")]
        if source_order {
            let prices = dc_entropy_refit::LiteralPrices::for_adaptive(model.code);
            let payload = |groups: &[Vec<Token>]| {
                groups.iter().flatten().try_fold(0.0, |bits, &token| {
                    prices.cost(token).map(|cost| bits + f64::from(cost))
                })
            };
            if let (Some(before), Some(after)) = (payload(model.dc_tokens), payload(&tokens)) {
                let header_delta =
                    51.0 * (i32::from(!wp.is_default()) - i32::from(!model.wp.is_default())) as f64;
                if after - before + header_delta >= best_bits as f64 * 0.0015 {
                    return Ok(None);
                }
            }
        }
        let Some(code) = dc_entropy_refit::adaptive::refresh_code(
            &model,
            &tokens,
            encoder.profile.ans_histogram_strategy_vardct,
            source_order,
            stop,
        )?
        else {
            if trace {
                eprintln!("dc_pipeline_predictor mode={mode} skipped=literal-alphabet");
            }
            return Ok(None);
        };
        let code = BuiltEntropyCode::Ans(code);
        let bits = measure(original.tree_tokens, &code, &tokens, &wp)?;
        let accepted = full_bytes_saved(best_bits, bits) != 0;
        if trace {
            eprintln!(
                "dc_pipeline_predictor mode={mode} bits={bits} incumbent={best_bits} selected={accepted}"
            );
        }
        Ok(accepted.then_some(CodedDc {
            tree_tokens: None,
            tokens,
            code,
            wp,
            levels: None,
            bits,
        }))
    };
    let mut best = None;
    for mode in 0..(if source_order { 4 } else { 5 }) {
        if let Some(candidate) =
            offer(WeightedPredictorParams::for_mode(mode), mode, best.as_ref())?
        {
            best = Some(candidate);
        }
    }
    #[cfg(feature = "adaptive-rdo-polish")]
    if source_order {
        let start = *view(original, best.as_ref()).wp;
        let fitted = super::adaptive_rdo::dc_price::fit_weighted_predictor(
            &images,
            start,
            encoder.budget.as_ref(),
            stop,
        )?;
        if let Some(candidate) = offer(fitted, 4, best.as_ref())? {
            best = Some(candidate);
        }
    }
    Ok(best)
}

fn retokenize(
    encoder: &VarDctEncoder,
    images: &[ModularImage],
    tree: &Tree,
    wp: &WeightedPredictorParams,
    stop: Option<&dyn enough::Stop>,
) -> Result<Vec<Vec<Token>>> {
    images
        .iter()
        .enumerate()
        .map(|(g, image)| {
            collect_residuals_with_tree_offset_with_budget_wp(
                image,
                tree,
                g as u32 + 1,
                0,
                wp,
                encoder.budget.as_ref(),
                WpCacheMode::Off,
                stop,
            )
        })
        .collect()
}
