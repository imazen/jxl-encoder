// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Causal chroma rounding before DC tree learning, using frozen WP prices.

use super::bitstream::{PreparedVarDctFrame, build_vardct_dc_stream_image};
use super::common::DC_GROUP_DIM_IN_BLOCKS;
use super::dc_entropy_refit::Trial;
use super::transform::DcLevels;
use crate::budget::MemoryBudget;
use crate::entropy_coding::hybrid_uint::HybridUintConfig;
use crate::entropy_coding::token::Token;
use crate::error::{Result, check_stop};
use crate::modular::predictor::{Predictor, WeightedPredictorParams};
use crate::modular::tree::simple_tree;
use crate::modular::tree_revisit::{TreeRaster, revisit_channel};
use crate::modular::tree_trellis::search_channel;
use alloc::sync::Arc;

pub(super) fn propose(
    frame: &PreparedVarDctFrame<'_>,
    source: &[Vec<f32>; 3],
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<DcLevels>> {
    let width = frame.xsize_blocks;
    let height = frame.ysize_blocks;
    if source.iter().any(|plane| plane.len() != width * height) {
        return Ok(None);
    }
    // The complete optional DC result, plus one group's fixed samples,
    // candidate channel, and up to two live token streams for that channel.
    let group_cells = width.min(DC_GROUP_DIM_IN_BLOCKS) * height.min(DC_GROUP_DIM_IN_BLOCKS);
    let _scratch =
        MemoryBudget::reserve_opt(budget, (width * height * 12 + group_cells * 32) as u64)?;
    let scales = frame
        .params
        .inv_dc_quant
        .map(|q| q * frame.params.scale_dc * (1u32 << frame.params.extra_dc_precision) as f32);
    let cfl = frame.params.dc_cfl_factors();
    let trial = Trial::for_pipeline(true);
    let tree = simple_tree(Predictor::Weighted);
    let wp = WeightedPredictorParams::default();
    let mut output = None;
    let mut changed = [0usize; 3];
    let trace =
        std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT_TRACE").as_deref() == Some("1".as_ref());
    for g in 0..frame.num_dc_groups {
        check_stop(stop)?;
        let image =
            build_vardct_dc_stream_image(frame.quant_dc, g, frame.xsize_dc_groups, width, height)?;
        let x0 = g % frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS;
        let y0 = g / frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS;
        for (c, stream_channel) in [(0, 1), (2, 2)] {
            let stock = &image.channels[stream_channel];
            let mut candidate = stock.clone();
            let id = g as u32 + 1;
            let y = &image.channels[0];
            let target = |x: usize, row: usize| {
                source[c][(y0 + row) * width + x0 + x] * scales[c] - y.get(x, row) as f32 * cfl[c]
            };
            let initial = revisit_channel(
                &mut candidate,
                &[],
                id,
                &tree,
                &wp,
                budget,
                stop,
                |_, _, sample, _| sample,
            )?;
            let prices = Prices::new(&initial);
            let Some(tokens) = search_channel(
                &mut candidate,
                &[],
                TreeRaster {
                    tree: &tree,
                    group_id: id,
                },
                &wp,
                budget,
                stop,
                |x, y, stock| {
                    let want = target(x, y);
                    trial.trellis_levels(stock, want, want - stock as f32)
                },
                |t| Some(trial.rate_cost(prices.bits(t))),
            )?
            else {
                continue;
            };
            let rate = |stream: &[Token]| {
                stream
                    .iter()
                    .map(|&t| f64::from(prices.bits(t)))
                    .sum::<f64>()
            };
            let before_bits = rate(&initial);
            let after_bits = rate(&tokens);
            if after_bits >= before_bits {
                continue;
            }
            let mut extra_error = 0.0;
            let mut edits = 0;
            for row in 0..stock.height() {
                for (x, (&a, &b)) in stock.row(row).iter().zip(candidate.row(row)).enumerate() {
                    if a != b {
                        let want = f64::from(target(x, row));
                        extra_error +=
                            (want - f64::from(b)).powi(2) - (want - f64::from(a)).powi(2);
                        edits += 1;
                    }
                }
            }
            if edits == 0
                || extra_error > f64::from(trial.rate_cost((before_bits - after_bits) as f32))
            {
                continue;
            }
            let levels = output.get_or_insert_with(|| frame.quant_dc.clone());
            for row in 0..candidate.height() {
                levels[c][y0 + row][x0..x0 + candidate.width()].copy_from_slice(candidate.row(row));
            }
            changed[c] += edits;
        }
    }
    if trace {
        eprintln!("dc_chroma_seed changed_xyb={changed:?}");
    }
    Ok(output)
}

struct Prices {
    code: HybridUintConfig,
    costs: [f32; 128],
}

impl Prices {
    fn new(tokens: &[Token]) -> Self {
        let code = HybridUintConfig::default_config();
        // An unseen symbol has one virtual observation, so a new legal
        // residual has a finite price during the trellis search.
        let mut counts = [1u32; 128];
        for token in tokens {
            let (sym, _, _) = code.encode(token.value);
            counts[sym as usize] += 1;
        }
        let total = ((tokens.len() + counts.len()) as f32).log2();
        let costs = counts.map(|n| total - (n as f32).log2());
        Self { code, costs }
    }

    fn bits(&self, token: Token) -> f32 {
        let (sym, _, bypass) = self.code.encode(token.value);
        self.costs[sym as usize] + bypass as f32
    }
}
