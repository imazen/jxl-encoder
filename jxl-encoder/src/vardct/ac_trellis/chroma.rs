// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Requantize one channel against the incumbent's decoded luma.

use super::super::quant::dequant_matrix_lj;
use super::super::quantize::adjust_quant_bias_lj;
use super::super::tuning_policy::qm_scale_mul;
use super::{
    AcStrategyMap, AnsCostTable, BLOCK_DIM, CflMap, DCT_BLOCK_SIZE, DistanceParams, GroupRect,
    Ssim2TuneKnobs, TILE_DIM_IN_BLOCKS, TransformOutput, TrellisBlockScratch, adjust_quant_bias,
    gather_coefficients, get_coeff_order, get_custom_order, predict_from_top_and_left,
    quant_weights_for, scatter_and_count_nz, trellis_optimize_channel, ytob_ratio, ytox_ratio,
};
use crate::error::{Result, check_stop};

#[derive(Clone, Copy)]
pub(in crate::vardct) enum Channel {
    X,
    B,
}

impl Channel {
    pub(in crate::vardct) fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::B => 2,
        }
    }

    pub(in crate::vardct) fn scale_mut(self, params: &mut DistanceParams) -> &mut u32 {
        match self {
            Self::X => &mut params.x_qm_scale,
            Self::B => &mut params.b_qm_scale,
        }
    }
}

pub(in crate::vardct) struct FrameSource<'a> {
    pub(in crate::vardct) plane: &'a [f32],
    pub(in crate::vardct) stride: usize,
    pub(in crate::vardct) blocks_wide: usize,
    pub(in crate::vardct) layout: &'a AcStrategyMap,
    pub(in crate::vardct) qf: &'a [u8],
    pub(in crate::vardct) params: &'a DistanceParams,
    pub(in crate::vardct) cfl: &'a CflMap,
    pub(in crate::vardct) seed: &'a TransformOutput,
    pub(in crate::vardct) source_dct: crate::vardct::transform::SourceDct,
    pub(in crate::vardct) strict_weights: bool,
}

struct Block {
    position: (usize, usize),
    covered: (usize, usize),
    raw: u8,
    strategy: u8,
    qf: u8,
    offset: usize,
}

impl Block {
    fn normalized(&self) -> (usize, usize) {
        (
            self.covered.0.max(self.covered.1),
            self.covered.0.min(self.covered.1),
        )
    }
}

pub(in crate::vardct) struct GroupSource {
    channel: Channel,
    rect: GroupRect,
    owners: Vec<Block>,
    residuals: Vec<f32>,
}

pub(in crate::vardct) struct GroupCode<'a> {
    pub(in crate::vardct) contexts: &'a super::super::ac_context::BlockCtxMap,
    pub(in crate::vardct) custom_orders: Option<&'a [Vec<Vec<u32>>]>,
    pub(in crate::vardct) used_orders: u32,
    pub(in crate::vardct) prices: &'a AnsCostTable,
    pub(in crate::vardct) knobs: &'a Ssim2TuneKnobs,
    pub(in crate::vardct) lambda: f32,
}

impl GroupSource {
    pub(in crate::vardct) fn prepare(
        frame: &FrameSource<'_>,
        channel: Channel,
        rect: GroupRect,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        let GroupRect { x, y, w, h } = rect;
        let mut owners = Vec::new();
        let mut residuals = vec![0.0; w * h * DCT_BLOCK_SIZE];
        let mut luma = vec![0; residuals.len().min(128 * 128)];
        let mut offset = 0;
        for by in y..y + h {
            check_stop(stop)?;
            for bx in x..x + w {
                if !frame.layout.is_first(bx, by) {
                    continue;
                }
                let block = Block {
                    position: (bx, by),
                    covered: (
                        frame.layout.covered_blocks_x(bx, by),
                        frame.layout.covered_blocks_y(bx, by),
                    ),
                    raw: frame.layout.raw_strategy(bx, by),
                    strategy: frame.layout.strategy_code(bx, by),
                    qf: frame.qf[by * frame.blocks_wide + bx],
                    offset,
                };
                let (cx, cy) = block.normalized();
                let width = cx * BLOCK_DIM;
                let size = cx * cy * DCT_BLOCK_SIZE;
                let residual = &mut residuals[offset..offset + size];
                frame
                    .source_dct
                    .apply(frame.plane, frame.stride, bx, by, block.raw, residual);
                gather_coefficients(
                    width,
                    block.covered.1 > block.covered.0,
                    &mut luma[..size],
                    |dx, dy| &frame.seed.quant_ac[1][by + dy][bx + dx],
                );
                let (tx, ty) = (bx / TILE_DIM_IN_BLOCKS, by / TILE_DIM_IN_BLOCKS);
                let cfl = match channel {
                    Channel::X => ytox_ratio(frame.cfl.ytox_at(tx, ty)),
                    Channel::B => ytob_ratio(frame.cfl.ytob_at(tx, ty)),
                };
                let weights = weights(frame.params, block.raw, 1, frame.strict_weights);
                let qf = f32::from(block.qf);
                let inv_qac = 1.0 / (frame.params.scale * qf);
                let strict_scale = frame.params.inv_scale / qf;
                for (row, residual) in residual.chunks_exact_mut(width).enumerate() {
                    let start = if row < cy { cx } else { 0 };
                    for x in start..width {
                        let index = row * width + x;
                        let q = luma[index];
                        let weight = weights[index];
                        let dy = if frame.strict_weights {
                            adjust_quant_bias_lj(q, 1) * (weight * strict_scale)
                        } else {
                            adjust_quant_bias(q, 1) * weight * inv_qac
                        };
                        residual[x] -= cfl * dy;
                    }
                }
                owners.push(block);
                offset += size;
            }
        }
        debug_assert_eq!(offset, residuals.len());
        Ok(Self {
            channel,
            rect,
            owners,
            residuals,
        })
    }

    pub(in crate::vardct) fn recode(
        &self,
        code: &GroupCode<'_>,
        params: &DistanceParams,
        seed: &TransformOutput,
        strict_weights: bool,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<GroupLevels> {
        let GroupRect { x, y, w, h } = self.rect;
        let c = self.channel.index();
        let scale = match self.channel {
            Channel::X => params.x_qm_scale,
            Channel::B => params.b_qm_scale,
        };
        let mut levels = GroupLevels {
            rect: self.rect,
            channel: self.channel,
            ac: vec![[0; DCT_BLOCK_SIZE]; w * h],
            nz: vec![0; w * h],
            raw_nz: vec![0; w * h],
        };
        let mut flat = vec![0; self.residuals.len().min(128 * 128)];
        let mut scratch = TrellisBlockScratch::new();
        let mut nz_scratch = vec![0; 16 * w + 16];
        for block in &self.owners {
            check_stop(stop)?;
            let (bx, by) = block.position;
            let (lx, ly) = (bx - x, by - y);
            let (cx, cy) = block.normalized();
            let (width, height) = (cx * BLOCK_DIM, cy * BLOCK_DIM);
            let size = width * height;
            let transposed = block.covered.1 > block.covered.0;
            let order = code
                .custom_orders
                .and_then(|o| get_custom_order(o, code.used_orders, block.strategy, c))
                .unwrap_or_else(|| get_coeff_order(block.strategy));
            let row = &levels.nz[ly * w..(ly + 1) * w];
            let top = ly.checked_sub(1).map(|ty| &levels.nz[ty * w..(ty + 1) * w]);
            let predicted = predict_from_top_and_left(top, row, lx, 32);
            let context = code
                .contexts
                .block_context(c, block.strategy, u32::from(block.qf));
            let qac = params.scale * f32::from(block.qf) * qm_scale_mul(scale);
            trellis_optimize_channel(
                &self.residuals[block.offset..block.offset + size],
                weights(params, block.raw, c, strict_weights),
                qac,
                c,
                block.raw,
                width,
                height,
                order,
                context,
                code.contexts.num_ctxs,
                predicted,
                code.prices,
                code.lambda,
                code.knobs,
                &mut flat[..size],
                &mut scratch,
            );
            // LLF is supplied by the DC grid. Keep the stored slots as well.
            for row in 0..cy {
                for col in 0..cx {
                    let (dx, dy) = if transposed {
                        (row / BLOCK_DIM, col / BLOCK_DIM)
                    } else {
                        (col / BLOCK_DIM, row / BLOCK_DIM)
                    };
                    flat[row * width + col] = seed.quant_ac[c][by + dy][bx + dx]
                        [(row % BLOCK_DIM) * BLOCK_DIM + col % BLOCK_DIM];
                }
            }
            scatter_and_count_nz(
                &flat[..size],
                block.covered.0,
                block.covered.1,
                cx,
                cy,
                width,
                height,
                transposed,
                lx,
                ly,
                w,
                &mut levels.ac,
                &mut levels.nz,
                &mut levels.raw_nz,
                &mut nz_scratch,
            );
        }
        Ok(levels)
    }
}

fn weights(params: &DistanceParams, raw: u8, channel: usize, strict: bool) -> &[f32] {
    if strict {
        dequant_matrix_lj(raw as usize, channel)
    } else {
        quant_weights_for(params.custom_dequant.as_deref(), raw as usize, channel)
    }
}

pub(in crate::vardct) struct GroupLevels {
    pub(super) rect: GroupRect,
    pub(super) channel: Channel,
    pub(super) ac: Vec<[i32; DCT_BLOCK_SIZE]>,
    pub(super) nz: Vec<u8>,
    pub(super) raw_nz: Vec<u16>,
}

impl GroupLevels {
    pub(in crate::vardct) fn swap_into(&mut self, frame: &mut TransformOutput) {
        let GroupRect { x, y, w, h } = self.rect;
        let c = self.channel.index();
        for row in 0..h {
            let local = row * w..(row + 1) * w;
            let whole = x..x + w;
            frame.quant_ac[c][y + row][whole.clone()].swap_with_slice(&mut self.ac[local.clone()]);
            frame.nzeros[c][y + row][whole.clone()].swap_with_slice(&mut self.nz[local.clone()]);
            frame.raw_nzeros[c][y + row][whole].swap_with_slice(&mut self.raw_nz[local]);
        }
    }
}
