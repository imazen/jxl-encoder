// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use crate::vardct::ac_strategy::{
    RAW_STRATEGY_AFV0, RAW_STRATEGY_AFV3, RAW_STRATEGY_DCT4X4, RAW_STRATEGY_DCT4X8,
    RAW_STRATEGY_DCT8X4,
};
use crate::vardct::ac_trellis::extraslow::Owner;
use crate::vardct::adaptive_rdo::inverse::{inverse, small_inverse};
use crate::vardct::adaptive_rdo::rdoq::polish::Move;
use crate::vardct::common::BLOCK_DIM;
use crate::vardct::quantize::adjust_quant_bias;

#[derive(Default)]
pub(super) struct InverseScratch {
    coeff: Vec<f32>,
    pixels: Vec<f32>,
}

impl InverseScratch {
    pub(super) fn pixels(&self) -> &[f32] {
        &self.pixels
    }

    /// Full-transform DCTs include both 128-class rectangular orientations.
    /// Their input uses the larger dimension as the packed coefficient stride.
    fn inverse(&mut self, raw: u8, size: (usize, usize)) {
        let n = size.0 * size.1;
        let src = &self.coeff[..n];
        let dst = &mut self.pixels[..n];
        inverse(raw, size, src, dst);
    }

    fn reset(&mut self, n: usize) {
        self.coeff.resize(n, 0.0);
        self.pixels.resize(n, 0.0);
        self.coeff.fill(0.0);
    }

    /// Inverse error only. LLF travels separately and is absent here.
    pub(super) fn capture(
        &mut self,
        owner: &Owner<'_>,
        channel: usize,
        source: &[f32],
        levels: &[i32],
    ) -> &[f32] {
        let size = (owner.rect.w * BLOCK_DIM, owner.rect.h * BLOCK_DIM);
        let n = owner.size();
        self.reset(n);
        let (weights, q_scaled) = owner.dequantization(channel);
        let scale = q_scaled.recip();
        let stride = owner.cx * BLOCK_DIM;
        for (i, ((out, &level), &original)) in
            self.coeff.iter_mut().zip(levels).zip(source).enumerate()
        {
            if i / stride >= owner.cy || i % stride >= owner.cx {
                let bias = adjust_quant_bias(level, channel);
                let decoded = if channel == 1 {
                    (bias * weights[i]) * scale
                } else {
                    bias * (weights[i] * scale)
                };
                *out = decoded - original;
            }
        }
        self.inverse(owner.raw(), size);
        self.coeff.fill(0.0);
        &self.pixels[..n]
    }

    pub(super) fn impulse(&mut self, owner: &Owner<'_>, change: Move) -> &[f32] {
        let to = adjust_quant_bias(change.to, change.channel);
        let from = adjust_quant_bias(change.from, change.channel);
        let value = (to - from) / owner.scaled_inverse_weight(change.channel, change.index);
        self.impulse_for(
            owner.raw(),
            (owner.rect.w * BLOCK_DIM, owner.rect.h * BLOCK_DIM),
            change.index,
            value,
        )
    }

    pub(super) fn impulse_for(
        &mut self,
        raw: u8,
        size: (usize, usize),
        index: usize,
        value: f32,
    ) -> &[f32] {
        let n = size.0 * size.1;
        self.coeff.resize(n, 0.0);
        self.pixels.resize(n, 0.0);
        // The AC position is never zero, so the first product of a sparse
        // matrix walk is +0. This also preserves its zero sign.
        if matches!(
            raw,
            RAW_STRATEGY_DCT4X4 | RAW_STRATEGY_DCT4X8 | RAW_STRATEGY_DCT8X4 | RAW_STRATEGY_AFV0
                ..=RAW_STRATEGY_AFV3
        ) && index != 0
        {
            for (pixel, row) in self
                .pixels
                .iter_mut()
                .zip(small_inverse(raw).chunks_exact(n))
            {
                *pixel = 0.0 + row[index] * value;
            }
        } else {
            self.coeff[index] = value;
            self.inverse(raw, size);
            self.coeff[index] = 0.0;
        }
        &self.pixels[..n]
    }
}

const INVERSE: [[f32; 3]; 3] = [
    [11.031567, -9.866944, -0.16462299],
    [-3.2541473, 4.4187703, -0.16462299],
    [-3.6588514, 2.712923, 1.9459282],
];

/// ExtraSlow's RGB metric staging. Keep the reference arithmetic separate from
/// the format decoder's inverse matrix and intensity normalization.
pub(in crate::vardct::mode2_loop) fn to_linear([x, y, b]: [&[f32]; 3], [r, g, z]: [&mut [f32]; 3]) {
    for (((((&x, &y), &b), r), g), z) in x.iter().zip(y).zip(b).zip(r).zip(g).zip(z) {
        [*r, *g, *z] = linear_pixel(x, y, b);
    }
}

pub(in crate::vardct::mode2_loop) fn to_linear_in_place([x, y, b]: [&mut [f32]; 3]) {
    for ((x, y), b) in x.iter_mut().zip(y).zip(b) {
        [*x, *y, *b] = linear_pixel(*x, *y, *b);
    }
}

#[inline]
fn linear_pixel(x: f32, y: f32, b: f32) -> [f32; 3] {
    let cube = |t: f32| {
        let c = t - (-0.155_954_2);
        c * c * c - 0.003_793_073_4
    };
    let [m0, m1, m2] = [cube(y + x), cube(y - x), cube(b)];
    INVERSE.map(|[a, b, c]| {
        if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
            a.mul_add(m0, b.mul_add(m1, c * m2))
        } else {
            a * m0 + (b * m1 + c * m2)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vardct::ac_strategy::{
        RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT128X128,
    };

    #[test]
    fn reused_planes_preserve_metric_input_bits() {
        let signal = [[0.0, -0.07, 0.31], [0.0, 0.2, 0.64], [-0.0, 0.21, 0.76]];
        let mut expected = [[0.0; 3]; 3];
        to_linear(
            signal.each_ref().map(|plane| &plane[..]),
            expected.each_mut().map(|plane| &mut plane[..]),
        );
        let mut actual = signal;
        to_linear_in_place(actual.each_mut().map(|plane| &mut plane[..]));
        assert_eq!(
            actual.map(|v| v.map(f32::to_bits)),
            expected.map(|v| v.map(f32::to_bits))
        );
    }

    #[test]
    fn coefficient_impulse_preserves_the_full_inverse_bits() {
        let mut scratch = InverseScratch::default();
        for (raw, size) in [
            (RAW_STRATEGY_DCT8, (8, 8)),
            (RAW_STRATEGY_DCT4X4, (8, 8)),
            (RAW_STRATEGY_AFV0, (8, 8)),
            (RAW_STRATEGY_DCT128X128, (128, 128)),
            (RAW_STRATEGY_DCT64X128, (128, 64)),
            (RAW_STRATEGY_DCT128X64, (64, 128)),
        ] {
            let n = size.0 * size.1;
            for index in [17, n / 2 + 3, n - 1] {
                for value in [-0.0057, 0.0063] {
                    scratch.reset(n);
                    scratch.coeff[index] = value;
                    scratch.inverse(raw, size);
                    let expected = scratch.pixels.clone();
                    scratch.coeff[index] = 0.0;
                    let actual = scratch.impulse_for(raw, size, index, value);
                    assert!(
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "raw {raw}, size {size:?}, coefficient {index}"
                    );
                }
            }
        }
    }
}
