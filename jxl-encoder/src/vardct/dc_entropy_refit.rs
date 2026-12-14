// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Revisit quantization on the selected LF tree, then refit its literal counts.

use super::bitstream::{PreparedVarDctFrame, build_vardct_dc_stream_image};
use super::common::DC_GROUP_DIM_IN_BLOCKS;
use super::entropy_code::BuiltEntropyCode;
use crate::budget::MemoryBudget;
use crate::entropy_coding::ans::ANSHistogramStrategy;
use crate::entropy_coding::encode_ans::{OwnedAnsEntropyCode, refit_literal_distributions};
use crate::entropy_coding::hybrid_uint::HybridUintConfig;
use crate::entropy_coding::token::Token;
use crate::error::Result;
use crate::modular::predictor::WeightedPredictorParams;
use crate::modular::tree::tree_from_wire_tokens;
use crate::modular::tree_learn::{WpCacheMode, collect_residuals_with_tree_offset_with_budget_wp};
use crate::modular::tree_revisit::{Prediction, revisit_channel};
#[cfg(feature = "ssim2-loop")]
use crate::modular::{
    tree_revisit::TreeRaster,
    tree_trellis::{Level, search_channel},
};
use alloc::sync::Arc;

#[cfg(feature = "ssim2-loop")]
pub(super) mod adaptive;

#[derive(Clone, Copy)]
pub(super) struct Trial {
    lambda: f32,
    distortion: Distortion,
    trace: bool,
    #[cfg(feature = "ssim2-loop")]
    trellis: bool,
}

#[derive(Clone, Copy)]
enum Distortion {
    Source,
    PreservePolish,
}

impl Trial {
    #[cfg(all(feature = "std", feature = "ssim2-loop"))]
    pub(super) fn for_pipeline(trellis: bool) -> Self {
        Self {
            lambda: 0.10,
            distortion: Distortion::Source,
            trace: std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT_TRACE").as_deref()
                == Some("1".as_ref()),
            trellis,
        }
    }

    #[cfg(feature = "ssim2-loop")]
    pub(super) const fn for_spatial() -> Self {
        Self {
            lambda: 0.30,
            distortion: Distortion::PreservePolish,
            trace: false,
            trellis: false,
        }
    }

    pub(super) fn from_env() -> Option<Self> {
        let (lambda, distortion) = match std::env::var("IMAZEN_JXLRDO_DC_ENTROPY_REFIT").as_deref()
        {
            Ok("gentle-v1") => (0.10, Distortion::Source),
            Ok("balanced-v1") => (0.30, Distortion::Source),
            Ok("strong-v1") => (0.75, Distortion::Source),
            Ok("preserve-polish-v1") => (0.10, Distortion::PreservePolish),
            _ => return None,
        };
        let trace = std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT_TRACE").as_deref()
            == Some("1".as_ref());
        Some(Self {
            lambda,
            distortion,
            trace,
            #[cfg(feature = "ssim2-loop")]
            trellis: false,
        })
    }

    fn candidate_levels(self, stock: i32, target: f32, stock_error: f32) -> [Option<i32>; 3] {
        if !target.is_finite() {
            return [Some(stock), None, None];
        }
        let neighbors = match self.distortion {
            Distortion::Source => [target.floor() as i32, target.ceil() as i32],
            Distortion::PreservePolish => [stock.saturating_sub(1), stock.saturating_add(1)],
        };
        let [lower, upper] = neighbors.map(|level| {
            (level != stock
                && stock.abs_diff(level) <= 2
                && i16::try_from(level).is_ok()
                && (target - level as f32).abs() <= stock_error.abs().max(0.95))
            .then_some(level)
        });
        [Some(stock), lower, upper.filter(|_| upper != lower)]
    }

    fn distortion(self, error: f32, stock_error: f32) -> f32 {
        match self.distortion {
            Distortion::Source => error * error,
            Distortion::PreservePolish => {
                // Charge degradation at the source and motion away from the
                // already polished signal, including the original Y CfL term.
                let movement = error - stock_error;
                0.25 * movement * movement + (error * error - stock_error * stock_error).max(0.0)
            }
        }
    }

    #[cfg(feature = "ssim2-loop")]
    pub(super) fn trellis_levels(
        self,
        stock: i32,
        target: f32,
        stock_error: f32,
    ) -> [Option<Level>; 3] {
        self.candidate_levels(stock, target, stock_error).map(|v| {
            v.map(|value| Level {
                value,
                distortion: if target.is_finite() {
                    self.distortion(target - value as f32, stock_error)
                } else {
                    0.0
                },
            })
        })
    }

    #[cfg(feature = "ssim2-loop")]
    pub(super) fn rate_cost(self, bits: f32) -> f32 {
        self.lambda * bits
    }

    pub(super) fn trace_skip(self, reason: &str) {
        if self.trace {
            eprintln!("dc_entropy_refit skipped={reason}");
        }
    }

    pub(super) fn trace_decision(
        self,
        proposal: &Proposal,
        before: usize,
        after: usize,
        accepted: bool,
    ) {
        if self.trace {
            #[cfg(feature = "ssim2-loop")]
            let trellis = self.trellis;
            #[cfg(not(feature = "ssim2-loop"))]
            let trellis = false;
            eprintln!(
                "dc_entropy_refit trellis={trellis} lambda={} nodes={} changed_xyb={:?} sse_before_xyb={:?} sse_after_xyb={:?} lf_before={} lf_after={} accepted={}",
                self.lambda,
                proposal.nodes,
                proposal.changed,
                proposal.before_sse,
                proposal.after_sse,
                before,
                after,
                accepted,
            );
        }
    }
}

pub(super) struct Proposal {
    pub(super) tokens: Vec<Vec<Token>>,
    pub(super) code: BuiltEntropyCode<'static>,
    #[cfg(feature = "ssim2-loop")]
    pub(super) levels: Option<[Vec<Vec<i32>>; 3]>,
    nodes: usize,
    changed: [usize; 3],
    before_sse: [f64; 3],
    after_sse: [f64; 3],
}

pub(super) struct LiteralPrices<'a> {
    context_map: &'a [u8],
    configs: &'a [HybridUintConfig],
    bits: Vec<f32>,
    alphabet: usize,
    histogram_ends: Vec<usize>,
}

impl<'a> LiteralPrices<'a> {
    pub(super) fn new(code: &'a OwnedAnsEntropyCode) -> Self {
        let alphabet = 1usize << code.log_alpha_size;
        // One normalized count is the price floor for symbols absent from the
        // first fit. The warm fit must assign a real count before writing them.
        let mut bits = Vec::with_capacity(code.distributions.len() * alphabet);
        for dist in &code.distributions {
            let log_total = (dist.total as f32).log2();
            bits.extend((0..alphabet).map(|symbol| {
                let freq = dist.symbols.get(symbol).map_or(1, |s| s.freq.max(1));
                log_total - f32::from(freq).log2()
            }));
        }
        Self {
            context_map: &code.context_map,
            configs: &code.uint_configs,
            bits,
            alphabet,
            histogram_ends: Vec::new(),
        }
    }

    #[cfg(feature = "adaptive-rdo")]
    pub(super) fn for_adaptive(code: &'a OwnedAnsEntropyCode) -> Self {
        use crate::entropy_coding::ans::ANS_LOG_TAB_SIZE;
        use crate::entropy_coding::extraslow_prices::f_log2;

        let alphabet = 1usize << code.log_alpha_size;
        let mut bits = Vec::with_capacity(code.histograms.len() * alphabet);
        let mut histogram_ends = Vec::with_capacity(code.histograms.len());
        for histogram in &code.histograms {
            histogram_ends.push(histogram.alphabet_size.clamp(1, alphabet) - 1);
            bits.extend((0..alphabet).map(|symbol| {
                let frequency = histogram.counts.get(symbol).copied().unwrap_or(0).max(1);
                (f64::from(ANS_LOG_TAB_SIZE) - f_log2(f64::from(frequency))) as f32
            }));
        }
        Self {
            context_map: &code.context_map,
            configs: &code.uint_configs,
            bits,
            alphabet,
            histogram_ends,
        }
    }

    pub(super) fn cost(&self, token: Token) -> Option<f32> {
        let cluster = *self.context_map.get(token.context() as usize)? as usize;
        let config = self.configs.get(cluster).copied().unwrap_or_default();
        let (symbol, _, bypass) = config.encode(token.value);
        let symbol = self
            .histogram_ends
            .get(cluster)
            .map_or(symbol as usize, |&end| (symbol as usize).min(end));
        if symbol >= self.alphabet {
            return None;
        }
        Some(*self.bits.get(cluster * self.alphabet + symbol)? + bypass as f32)
    }
}

#[cfg(all(test, feature = "adaptive-rdo"))]
#[test]
fn adaptive_prices_use_last_normalized_symbol_for_unseen_tail() {
    use crate::entropy_coding::encode_ans::{
        AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy,
    };

    let tokens = [Token::new(0, 0), Token::new(0, 0), Token::new(0, 1)];
    let code = build_entropy_code_ans_from_token_groups_with_strategy(
        &[&tokens],
        1,
        None,
        AnsBuildOptions {
            enhanced_clustering: false,
            optimize_uint_configs: false,
            total_pixel_hint: None,
            ans_strategy: ANSHistogramStrategy::Precise,
            libjxl_params: false,
        },
    );
    let stock = LiteralPrices::new(&code);
    let adaptive = LiteralPrices::for_adaptive(&code);
    let last = Token::new(0, 1);
    let unseen = Token::new(0, 2);
    assert_eq!(adaptive.cost(unseen), adaptive.cost(last));
    assert!(stock.cost(unseen).unwrap() > stock.cost(last).unwrap());
}

pub(super) fn choose_level(
    prices: &LiteralPrices<'_>,
    pred: Prediction,
    stock: i32,
    target: f32,
    stock_error: f32,
    trial: Trial,
) -> i32 {
    if !target.is_finite() {
        return stock;
    }
    let cost = |level: i32| {
        pred.token(level)
            .and_then(|t| prices.cost(t))
            .map_or(f32::INFINITY, |bits| {
                trial.distortion(target - level as f32, stock_error) + trial.lambda * bits
            })
    };
    let mut best = stock;
    let mut best_cost = cost(stock);
    for level in trial
        .candidate_levels(stock, target, stock_error)
        .into_iter()
        .skip(1)
        .flatten()
    {
        let cand = cost(level);
        if cand < best_cost {
            best = level;
            best_cost = cand;
        }
    }
    best
}

fn same_literal_tokens(a: &[Token], b: &[Token]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| !b.is_lz77_length() && a.value == b.value && a.context() == b.context())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn propose(
    trial: Trial,
    frame: &PreparedVarDctFrame<'_>,
    source: &[Vec<f32>; 3],
    tree_tokens: &[(u32, u32)],
    rounds: &[Vec<Token>],
    metadata: &[Vec<Token>],
    code: &OwnedAnsEntropyCode,
    wp: &WeightedPredictorParams,
    strategy: ANSHistogramStrategy,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
    #[cfg(feature = "ssim2-loop")] keep_levels: bool,
) -> Result<Option<Proposal>> {
    let Some(tree) = tree_from_wire_tokens(tree_tokens) else {
        trial.trace_skip("unrecognized-tree");
        return Ok(None);
    };
    if tree
        .iter()
        .any(|node| node.property < 0 && node.multiplier != 1)
    {
        trial.trace_skip("scaled-leaf");
        return Ok(None);
    }

    let width = frame.xsize_blocks;
    let height = frame.ysize_blocks;
    if source.iter().any(|plane| plane.len() != width * height) {
        return Ok(None);
    }
    // Candidate token planes, one stock replay, group samples and ANS tables.
    let bytes = (width * height * 3 * 24) as u64
        + (code.distributions.len() << code.log_alpha_size) as u64 * 128;
    let _reservation = MemoryBudget::reserve_opt(budget, bytes)?;
    let prices = LiteralPrices::new(code);
    let params = frame.params;
    let scales = params
        .inv_dc_quant
        .map(|q| q * params.scale_dc * (1u32 << params.extra_dc_precision) as f32);
    let cfl = params.dc_cfl_factors();
    let mut tokens = Vec::with_capacity(rounds.len());
    let mut changed = [0; 3];
    let mut before_sse = [0.0; 3];
    let mut after_sse = [0.0; 3];
    #[cfg(feature = "ssim2-loop")]
    let mut levels = keep_levels.then(|| frame.quant_dc.clone());

    for (g, original) in rounds.iter().enumerate() {
        let mut image =
            build_vardct_dc_stream_image(frame.quant_dc, g, frame.xsize_dc_groups, width, height)?;
        let stream_id = (g + 1) as u32;
        let replay = collect_residuals_with_tree_offset_with_budget_wp(
            &image,
            &tree,
            stream_id,
            0,
            wp,
            budget,
            WpCacheMode::Off,
            stop,
        )?;
        if !same_literal_tokens(&replay, original) {
            trial.trace_skip("selected-tree-replay-mismatch");
            return Ok(None);
        }
        drop(replay);
        let x0 = g % frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS;
        let y0 = g / frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS;
        let mut group = Vec::with_capacity(original.len());
        for (stream_channel, c) in [1, 0, 2].into_iter().enumerate() {
            let (previous, current) = image.channels.split_at_mut(stream_channel);
            let channel = &mut current[0];
            let luma = previous.first();
            let targets = |x: usize, y: usize, stock: i32| {
                let px = x0 + x;
                let py = y0 + y;
                let wanted = source[c][py * width + px] * scales[c];
                let stock_y = frame.quant_dc[1][py][px] as f32;
                let new_y = luma.map_or(0.0, |p| p.get(x, y) as f32);
                (
                    wanted - new_y * cfl[c],
                    wanted - stock_y * cfl[c] - stock as f32,
                )
            };
            let mut observed = |stock, picked, target: f32, stock_error: f32| {
                changed[c] += usize::from(picked != stock);
                if trial.trace {
                    before_sse[c] += f64::from(stock_error).powi(2);
                    after_sse[c] += f64::from(target - picked as f32).powi(2);
                }
            };
            let mut greedy = |channel: &mut _| {
                revisit_channel(
                    channel,
                    previous,
                    stream_id,
                    &tree,
                    wp,
                    budget,
                    stop,
                    |x, y, stock, pred| {
                        let (target, stock_error) = targets(x, y, stock);
                        let picked = choose_level(&prices, pred, stock, target, stock_error, trial);
                        observed(stock, picked, target, stock_error);
                        picked
                    },
                )
            };
            #[cfg(not(feature = "ssim2-loop"))]
            let new_tokens = greedy(channel)?;
            #[cfg(feature = "ssim2-loop")]
            let new_tokens = if trial.trellis {
                let raster = TreeRaster {
                    tree: &tree,
                    group_id: stream_id,
                };
                let Some(tokens) = search_channel(
                    channel,
                    previous,
                    raster,
                    wp,
                    budget,
                    stop,
                    |x, y, stock| {
                        let (target, stock_error) = targets(x, y, stock);
                        trial.trellis_levels(stock, target, stock_error)
                    },
                    |t| prices.cost(t).map(|bits| trial.rate_cost(bits)),
                )?
                else {
                    trial.trace_skip("no-priced-trellis-path");
                    return Ok(None);
                };
                for y in 0..channel.height() {
                    for (x, &picked) in channel.row(y).iter().enumerate() {
                        let stock = frame.quant_dc[c][y0 + y][x0 + x];
                        let (target, stock_error) = targets(x, y, stock);
                        observed(stock, picked, target, stock_error);
                    }
                }
                tokens
            } else {
                greedy(channel)?
            };
            #[cfg(feature = "ssim2-loop")]
            if let Some(levels) = &mut levels {
                for (y, output) in levels[c]
                    .iter_mut()
                    .skip(y0)
                    .take(channel.height())
                    .enumerate()
                {
                    output[x0..x0 + channel.width()].copy_from_slice(channel.row(y));
                }
            }
            group.extend(new_tokens);
        }
        #[cfg(feature = "ssim2-loop")]
        if trial.trellis && trial.trace {
            let replay = collect_residuals_with_tree_offset_with_budget_wp(
                &image,
                &tree,
                stream_id,
                0,
                wp,
                budget,
                WpCacheMode::Off,
                stop,
            )?;
            if !same_literal_tokens(&replay, &group) {
                return Err(crate::error::Error::InvalidInput(
                    "DC trellis tokens disagree with raster replay".into(),
                ));
            }
            eprintln!("dc_trellis group={g} replay_tokens={}", replay.len());
        }
        tokens.push(group);
    }
    if changed == [0; 3] {
        trial.trace_skip("unchanged");
        return Ok(None);
    }
    let Some(code) = refit_literal_distributions(code, rounds, &tokens, metadata, strategy, stop)?
    else {
        trial.trace_skip("outside-literal-alphabet");
        return Ok(None);
    };
    Ok(Some(Proposal {
        tokens,
        code: BuiltEntropyCode::Ans(code),
        #[cfg(feature = "ssim2-loop")]
        levels,
        nodes: tree.len(),
        changed,
        before_sse,
        after_sse,
    }))
}
