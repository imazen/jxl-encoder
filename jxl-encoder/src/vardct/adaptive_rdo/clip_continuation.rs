// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! A saturated pixel can be moved past the display limit. Feed the clipped
//! part of a plain-quantized transform back into the Y and B source samples.

use super::{ac_quant, inverse::inverse};
use crate::vardct::ac_strategy::{COVERED_X, COVERED_Y};
use crate::vardct::common::{BLOCK_DIM, DCT_BLOCK_SIZE};
use crate::vardct::frame::DistanceParams;
use crate::vardct::quant::{dequant_weights_for, quant_weights_for};
use crate::vardct::quantize::adjust_quant_bias;
use crate::vardct::transform::{SourceDct, TransformOutput};

// Scalar Spec-matrix RGB-to-XYB of black and white in the pinned source.
const BLACK: f32 = f32::from_bits(0x3280_0000);
const WHITE: f32 = f32::from_bits(0x3f58_6625);
const Y_TOLERANCE: f32 = 0.002;
const MIN_SATURATED_SHARE: f32 = 0.02;
const MAX_COVERED_BLOCKS: usize = 16;
const ITERATIONS: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Limit {
    Black,
    White,
    None,
}

/// Reusable buffers for continuing one owner at a time.
#[derive(Default)]
pub(in crate::vardct) struct ClipScratch {
    footprint: Footprint,
    round: Round,
    /// Continued target minus source, per footprint sample; shared by Y and B.
    shift: Vec<f32>,
    /// One plane's footprint plus `shift`, ready for its forward transform.
    shifted: Vec<f32>,
}

/// The owner's visible luma footprint, in raster order.
#[derive(Default)]
struct Footprint {
    /// Saturation class of every sample.
    limits: Vec<Limit>,
    /// The samples as given.
    source: Vec<f32>,
    /// The samples with clipped excess pushed past the limit.
    target: Vec<f32>,
}

/// Buffers of one forward, quantize and inverse round.
#[derive(Default)]
struct Round {
    coefficients: Vec<f32>,
    levels: Vec<i32>,
    pixels: Vec<f32>,
}

pub(in crate::vardct) struct Block<'a> {
    pub origin: (usize, usize),
    pub raw: u8,
    pub quant: u8,
    pub params: &'a DistanceParams,
}

impl ClipScratch {
    /// Classify the full footprint using the same edge extension as the DCT.
    /// This changes the quantizer target. The metric still uses the original
    /// visible source pixels as its reference.
    pub(in crate::vardct) fn prepare(
        &mut self,
        block: &Block<'_>,
        luma: &[f32],
        stride: usize,
    ) -> bool {
        let (bx, by) = block.origin;
        let w = COVERED_X[block.raw as usize];
        let h = COVERED_Y[block.raw as usize];
        if w * h > MAX_COVERED_BLOCKS {
            return false;
        }
        let (width, height) = (w * BLOCK_DIM, h * BLOCK_DIM);
        let start = (by * stride + bx) * BLOCK_DIM;
        let samples = &luma[start..];
        let len = w * h * DCT_BLOCK_SIZE;
        self.footprint.limits.clear();
        let mut count = [0usize; 3];
        for row in samples.chunks(stride).take(height) {
            for &v in &row[..width] {
                let limit = if v >= WHITE - Y_TOLERANCE {
                    Limit::White
                } else if v <= BLACK + Y_TOLERANCE {
                    Limit::Black
                } else {
                    Limit::None
                };
                count[limit as usize] += 1;
                self.footprint.limits.push(limit);
            }
        }
        let saturated = count[Limit::Black as usize] + count[Limit::White as usize];
        if count[Limit::Black as usize] == len
            || count[Limit::White as usize] == len
            || (saturated as f32) < MIN_SATURATED_SHARE * len as f32
        {
            return false;
        }

        self.footprint.source.clear();
        for row in samples.chunks(stride).take(height) {
            self.footprint.source.extend_from_slice(&row[..width]);
        }
        self.footprint.target.clone_from(&self.footprint.source);
        self.round.coefficients.resize(len, 0.0);
        self.round.levels.resize(len, 0);
        self.round.pixels.resize(len, 0.0);
        let custom = block.params.custom_dequant.as_deref();
        let weights = quant_weights_for(custom, block.raw as usize, 1);
        let inverse_weights = dequant_weights_for(custom, block.raw as usize, 1);
        let scale = block.params.scale * f32::from(block.quant);
        let inv_qac = scale.recip();
        let (cx, cy) = (w.max(h), w.min(h));
        let pitch = cx * BLOCK_DIM;
        let thresholds = ac_quant::thresholds(1, cx, cy, block.params.distance, 1.0);
        for _ in 0..ITERATIONS {
            SourceDct::ADAPTIVE.apply(
                &self.footprint.target,
                width,
                0,
                0,
                block.raw,
                &mut self.round.coefficients,
            );
            ac_quant::quantize(
                &self.round.coefficients,
                &inverse_weights[..len],
                (cx, cy),
                scale,
                &thresholds,
                &mut self.round.levels,
            );
            for (i, ((coeff, &weight), &level)) in self
                .round
                .coefficients
                .iter_mut()
                .zip(weights)
                .zip(&self.round.levels)
                .enumerate()
            {
                if i / pitch >= cy || i % pitch >= cx {
                    *coeff = adjust_quant_bias(level, 1) * weight * inv_qac;
                }
            }
            inverse(
                block.raw,
                (width, height),
                &self.round.coefficients,
                &mut self.round.pixels,
            );
            for ((target, &pixel), &limit) in self
                .footprint
                .target
                .iter_mut()
                .zip(&self.round.pixels)
                .zip(&self.footprint.limits)
            {
                match limit {
                    Limit::None => {}
                    Limit::Black => *target = pixel.min(BLACK),
                    Limit::White => *target = pixel.max(WHITE),
                }
            }
        }
        self.shift.clear();
        self.shift.extend(
            self.footprint
                .target
                .iter()
                .zip(&self.footprint.source)
                .map(|(&t, &s)| t - s),
        );
        self.shift.iter().any(|&delta| delta != 0.0)
    }

    /// Prepare the LF lattice of a field edit that changed the target.
    /// Reuse the X source DC and the settled coefficient payload.
    pub(in crate::vardct) fn prepare_dc(
        &mut self,
        block: &Block<'_>,
        previous_quant: u8,
        source: [&[f32]; 2],
        stride: usize,
        dc_stride: usize,
        strict_dc: bool,
        out: &TransformOutput,
    ) -> Option<DcEdit> {
        let continued = self.prepare(block, source[0], stride);
        if !continued {
            let previous = Block {
                quant: previous_quant,
                ..*block
            };
            if !self.prepare(&previous, source[0], stride) {
                return None;
            }
        }

        let (bx, by) = block.origin;
        let w = COVERED_X[block.raw as usize];
        let h = COVERED_Y[block.raw as usize];
        let mut coefficients = [0.0; MAX_COVERED_BLOCKS * DCT_BLOCK_SIZE];
        let [luma, blue] = source.map(|plane| {
            if continued {
                self.apply(block, plane, stride, &mut coefficients);
            } else {
                SourceDct::ADAPTIVE.apply(plane, stride, bx, by, block.raw, &mut coefficients);
            }
            let mut cells = [0.0; MAX_COVERED_BLOCKS];
            super::llf::cells_from_llf(block.raw, &coefficients, strict_dc, &mut cells);
            cells
        });

        let quantizer = super::llf::SourceDcQuantizer::new(block.params);
        let mut dc = [[0.0; MAX_COVERED_BLOCKS], luma, blue];
        let mut levels = [[0; MAX_COVERED_BLOCKS]; 3];
        for dy in 0..h {
            let y = by + dy;
            for dx in 0..w {
                let x = bx + dx;
                let pos = y * dc_stride + x;
                let i = dy * w + dx;
                dc[0][i] = out.float_dc[0][pos];
                for (plane, level) in levels
                    .iter_mut()
                    .zip(quantizer.quantize([dc[0][i], dc[1][i], dc[2][i]]))
                {
                    plane[i] = level;
                }
            }
        }
        Some(DcEdit {
            x: bx,
            y: by,
            w,
            h,
            dc,
            levels,
        })
    }

    /// Apply the same shift to Y and B before their forward transforms.
    pub(in crate::vardct) fn apply(
        &mut self,
        block: &Block<'_>,
        plane: &[f32],
        stride: usize,
        coefficients: &mut [f32],
    ) {
        let (bx, by) = block.origin;
        let width = COVERED_X[block.raw as usize] * BLOCK_DIM;
        let height = COVERED_Y[block.raw as usize] * BLOCK_DIM;
        let start = (by * stride + bx) * BLOCK_DIM;
        self.shifted.clear();
        for (row, offsets) in plane[start..]
            .chunks(stride)
            .take(height)
            .zip(self.shift.chunks_exact(width))
        {
            self.shifted
                .extend(row[..width].iter().zip(offsets).map(|(&v, &d)| v + d));
        }
        SourceDct::ADAPTIVE.apply(&self.shifted, width, 0, 0, block.raw, coefficients);
    }
}

/// The alternate DC grid of one owner, kept beside its accepted AC edit.
pub(in crate::vardct) struct DcEdit {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    dc: [[f32; MAX_COVERED_BLOCKS]; 3],
    levels: [[i32; MAX_COVERED_BLOCKS]; 3],
}

impl DcEdit {
    pub(in crate::vardct) fn swap_into(&mut self, out: &mut TransformOutput, stride: usize) {
        for c in 0..3 {
            for dy in 0..self.h {
                let y = self.y + dy;
                let row = dy * self.w..(dy + 1) * self.w;
                out.quant_dc[c][y][self.x..][..self.w]
                    .swap_with_slice(&mut self.levels[c][row.clone()]);
                out.float_dc[c][y * stride + self.x..][..self.w]
                    .swap_with_slice(&mut self.dc[c][row]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vardct::ac_strategy::{RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT128X64};

    #[test]
    fn continuation_moves_only_saturated_samples_past_the_limit() {
        let params = DistanceParams::compute(2.0);
        let block = Block {
            origin: (1, 0),
            raw: RAW_STRATEGY_DCT8,
            quant: 8,
            params: &params,
        };
        let mut image = [0.3; 16 * 8];
        for row in image.as_chunks_mut::<16>().0 {
            row[8..11].fill(BLACK);
            row[12..].fill(WHITE);
        }
        let mut clip = ClipScratch::default();
        assert!(clip.prepare(&block, &image, 16));
        for row in clip.shift.as_chunks::<8>().0 {
            assert!(row[..3].iter().all(|&delta| delta <= 0.0));
            assert_eq!(row[3].to_bits(), 0);
            assert!(row[4..].iter().all(|&delta| delta >= 0.0));
        }
        assert!(!clip.prepare(&block, &[WHITE; 16 * 8], 16));
        assert!(!clip.prepare(&block, &[0.3; 16 * 8], 16));
        let large = Block {
            raw: RAW_STRATEGY_DCT128X64,
            ..block
        };
        assert!(!clip.prepare(&large, &[], 0));
    }
}
