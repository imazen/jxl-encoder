// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Coefficient-domain ExtraSlow transform decision before reconstruction.

use alloc::vec;
use alloc::vec::Vec;

use super::super::ac_strategy::{COVERED_X, COVERED_Y, apply_idct_for_strategy};
use super::super::chroma_from_luma::{CflMap, ytob_ratio, ytox_ratio};
use super::super::coeff_order::natural_coeff_order_lut;
use super::super::frame::DistanceParams;
use super::super::quant::{dequant_weights_for, quant_weights_for};
use super::super::transform::SourceDct;
use super::Opsin;
use super::ac_quant::{level as coefficient_level, thresholds};
use super::layout::Quote;
use super::madd;
use super::reconstruction::{self, Recon};

pub(super) const RATE_LAMBDA: f32 = 0.080_867_17;
const METADATA_BITS: f32 = 4.0;
const CHANNEL_WEIGHT: [f32; 3] = [0.30, 1.0, 0.28];
const BIAS_ONE: [f32; 3] = [1.0 - 0.054_650_075, 1.0 - 0.070_054_5, 1.0 - 0.049_935_103];
const BIAS_NUMERATOR: f32 = 0.145;

pub(super) struct Costs<'a> {
    pub(super) image: Opsin<'a>,
    pub(super) params: &'a DistanceParams,
    pub(in crate::vardct::adaptive_rdo) cfl: &'a CflMap,
    scan: [alloc::vec::Vec<u32>; 8],
    qm: [f32; 3],
    magnitude: [f32; 1024],
    levels: [[f32; 16]; 3],
    // One transform evaluation at a time. These sit outside the RDO writer.
    coeffs: [[f32; 4096]; 3],
    quantized: [i32; 4096],
    luma_error: Vec<f32>,
    chroma_error: Vec<f32>,
    pixels: Vec<f32>,
}

impl<'a> Costs<'a> {
    pub(super) fn new(image: Opsin<'a>, params: &'a DistanceParams, cfl: &'a CflMap) -> Self {
        use super::super::tuning_policy::qm_scale_mul;

        Self {
            image,
            params,
            cfl,
            scan: [
                (1, 1),
                (2, 1),
                (2, 2),
                (4, 2),
                (4, 4),
                (8, 4),
                (8, 8),
                (4, 1),
            ]
            .map(|(cx, cy)| natural_coeff_order_lut(cx, cy)),
            qm: [
                qm_scale_mul(params.x_qm_scale),
                1.0,
                qm_scale_mul(params.b_qm_scale),
            ],
            magnitude: core::array::from_fn(|i| jxl_simd::fast_log2f(1.0 + i as f32)),
            levels: BIAS_ONE.map(|one| {
                core::array::from_fn(|level| match level {
                    0 => 0.0,
                    1 => one,
                    _ => level as f32 - BIAS_NUMERATOR / level as f32,
                })
            }),
            coeffs: [[0.0; 4096]; 3],
            quantized: [0; 4096],
            luma_error: vec![0.0; 4096],
            chroma_error: vec![0.0; 4096],
            pixels: vec![0.0; 4096],
        }
    }

    fn gather(&mut self, bx: usize, by: usize, strategy: u8) -> ((usize, usize), [f32; 3]) {
        let (cx, cy) = coefficient_shape(strategy);
        let area = cx * cy * 64;
        for (c, coeff) in self.coeffs.iter_mut().enumerate() {
            SourceDct::ADAPTIVE.apply(
                self.image.plane(c),
                self.image.stride(),
                bx,
                by,
                strategy,
                coeff,
            );
        }
        let [x, y, b] = &mut self.coeffs;
        let tiles = super::super::common::TILE_DIM_IN_BLOCKS;
        let (tx, ty) = (bx / tiles, by / tiles);
        let (rx, rb) = (
            ytox_ratio(self.cfl.ytox_at(tx, ty)),
            ytob_ratio(self.cfl.ytob_at(tx, ty)),
        );
        subtract_cfl_pair(&mut x[..area], &y[..area], &mut b[..area], rx, rb);
        ((cx, cy), [rx, 1.0, rb])
    }

    fn prepare(
        &mut self,
        bx: usize,
        by: usize,
        strategy: u8,
        raw: u8,
        rebase: bool,
    ) -> (usize, usize) {
        let ((cx, cy), [rx, _, rb]) = self.gather(bx, by, strategy);
        let area = cx * cy * 64;
        let [x, y, b] = &mut self.coeffs;
        if rebase {
            let custom = self.params.custom_dequant.as_deref();
            let inverse = dequant_weights_for(custom, strategy as usize, 1);
            let matrix = quant_weights_for(custom, strategy as usize, 1);
            let qac = self.params.scale * f32::from(raw);
            let inv_qac = qac.recip();
            let thresholds = thresholds(1, cx, cy, self.params.distance, 1.0);
            rebase_luma_error(
                &mut x[..area],
                &y[..area],
                &mut b[..area],
                &inverse[..area],
                &matrix[..area],
                cx,
                cy,
                qac,
                inv_qac,
                thresholds,
                self.levels[1][1],
                rx,
                rb,
            );
        }
        (cx, cy)
    }

    pub(in crate::vardct::adaptive_rdo) fn levels(
        &mut self,
        bx: usize,
        by: usize,
        strategy: u8,
        raw: u8,
        out: &mut [i32],
    ) {
        let (cx, cy) = self.prepare(bx, by, strategy, raw, true);
        let width = cx * 8;
        let height = cy * 8;
        let area = width * height;
        let half_x = cx * 4;
        let half_y = cy * 4;
        let custom = self.params.custom_dequant.as_deref();
        for (c, levels) in out.chunks_exact_mut(area).enumerate() {
            let inverse = dequant_weights_for(custom, strategy as usize, c);
            let thresholds = thresholds(c, cx, cy, self.params.distance, self.qm[c]);
            let scale = self.params.scale * f32::from(raw) * self.qm[c];
            let coeffs = &self.coeffs[c][..area];
            for v in 0..height {
                let row = v * width;
                let u_start = if v < cy {
                    levels[row..row + cx].fill(0);
                    cx
                } else {
                    0
                };
                let v_idx = 2 * usize::from(v >= half_y);
                for u in u_start..width {
                    let i = row + u;
                    let threshold = thresholds[v_idx + usize::from(u >= half_x)];
                    let a = inverse[i] * scale * coeffs[i];
                    levels[i] = coefficient_level(a, threshold) as i32;
                }
            }
        }
    }

    pub(super) fn evaluate(
        &mut self,
        bx: usize,
        by: usize,
        strategy: u8,
        raw: u8,
        quote: Option<Quote<'_>>,
    ) -> f32 {
        let (cx, cy) = self.prepare(bx, by, strategy, raw, quote.is_some());
        let area = cx * cy * 64;
        let scan = &self.scan[scan_slot(cx, cy)];
        let mut distortion = 0.0;
        let mut bits = 0.0;
        let qac = self.params.scale * f32::from(raw);
        let custom = self.params.custom_dequant.as_deref();
        for (c, &channel_weight) in CHANNEL_WEIGHT.iter().enumerate() {
            let level_output = quote.map(|_| &mut self.quantized[..area]);
            let (error, rate) = channel_cost(
                &self.coeffs[c][..area],
                dequant_weights_for(custom, strategy as usize, c),
                cx,
                cy,
                qac * self.qm[c],
                thresholds(c, cx, cy, self.params.distance, self.qm[c]),
                self.levels[c][1],
                &self.magnitude,
                scan,
                level_output,
            );
            distortion += channel_weight * error;
            bits += if let Some(quote) = quote {
                quote.channel(c, &self.quantized[..area], cx * cy)
            } else {
                rate
            };
        }
        if let Some(quote) = quote {
            bits = quote.scale_bits(bits);
        }

        let width = COVERED_X[strategy as usize] * 8;
        let height = COVERED_Y[strategy as usize] * 8;
        let visible =
            (self.image.width - bx * 8).min(width) * (self.image.height - by * 8).min(height);
        madd(
            RATE_LAMBDA,
            bits + METADATA_BITS,
            distortion * (visible as f32 / area as f32),
        )
    }
    pub(super) fn reconstruction_with_error(
        &mut self,
        bx: usize,
        by: usize,
        strategy: u8,
        raw: u8,
        quote: Option<Quote<'_>>,
        error: Option<[&mut [f32]; 3]>,
    ) -> Recon {
        let (shape, factors) = self.gather(bx, by, strategy);
        self.reconstruction_prepared((bx, by), strategy, raw, quote, shape, factors, error)
    }

    pub(super) fn reconstruction_arms<'b>(
        &mut self,
        (bx, by): (usize, usize),
        strategy: u8,
        candidates: &[u8],
        mut quote: impl FnMut(u8) -> Option<Quote<'b>>,
        output: &mut [(u8, f32)],
    ) {
        let (shape, factors) = self.gather(bx, by, strategy);
        for (&raw, dst) in candidates.iter().zip(output) {
            let score = self.reconstruction_prepared(
                (bx, by),
                strategy,
                raw,
                quote(raw),
                shape,
                factors,
                None,
            );
            *dst = (raw, score.refinement_cost(self.params.distance));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruction_prepared(
        &mut self,
        (bx, by): (usize, usize),
        strategy: u8,
        raw: u8,
        quote: Option<Quote<'_>>,
        (cx, cy): (usize, usize),
        factors: [f32; 3],
        mut output_error: Option<[&mut [f32]; 3]>,
    ) -> Recon {
        let width = cx * 8;
        let area = width * cy * 8;
        let pixel_width = COVERED_X[strategy as usize] * 8;
        let pixel_height = COVERED_Y[strategy as usize] * 8;
        let scan = &self.scan[scan_slot(cx, cy)];
        let custom = self.params.custom_dequant.as_deref();
        let qac = self.params.scale * f32::from(raw);
        let mut terms = [0.0; 3];
        let mut rates = [0.0; 3];

        for c in [1, 0, 2] {
            let inverse = dequant_weights_for(custom, strategy as usize, c);
            let matrix = quant_weights_for(custom, strategy as usize, c);
            let scale = qac * self.qm[c];
            let inv_scale = scale.recip();
            let thresholds = thresholds(c, cx, cy, self.params.distance, self.qm[c]);
            let (nonzero, last, magnitude) = if c == 1 {
                quantize_recon_channel(
                    &self.coeffs[1][..area],
                    None,
                    0.0,
                    &inverse[..area],
                    &matrix[..area],
                    cx,
                    cy,
                    scale,
                    inv_scale,
                    thresholds,
                    self.levels[1][1],
                    &self.magnitude,
                    scan,
                    quote.is_none(),
                    &mut self.luma_error[..area],
                    &mut self.quantized[..area],
                )
            } else {
                quantize_recon_channel(
                    &self.coeffs[c][..area],
                    Some(&self.luma_error[..area]),
                    factors[c],
                    &inverse[..area],
                    &matrix[..area],
                    cx,
                    cy,
                    scale,
                    inv_scale,
                    thresholds,
                    self.levels[c][1],
                    &self.magnitude,
                    scan,
                    quote.is_none(),
                    &mut self.chroma_error[..area],
                    &mut self.quantized[..area],
                )
            };
            let error_slice = if c == 1 {
                &self.luma_error[..area]
            } else {
                &self.chroma_error[..area]
            };
            inverse_reconstruction(strategy, error_slice, &mut self.pixels[..area]);
            if let Some(output) = &mut output_error {
                output[c].copy_from_slice(&self.pixels[..area]);
            }
            terms[c] = CHANNEL_WEIGHT[c]
                * reconstruction::deficit(
                    self.image,
                    c,
                    bx * 8,
                    by * 8,
                    pixel_width,
                    pixel_height,
                    &self.pixels[..area],
                );
            rates[c] = if let Some(q) = quote {
                q.channel(c, &self.quantized[..area], cx * cy)
            } else {
                let zeros = (last + 1).saturating_sub(cx * cy + nonzero);
                nonzero as f32 * 1.6
                    + sum_lanes(magnitude)
                    + 0.4 * (1.0 + nonzero as f32).log2()
                    + 0.5 * zeros as f32
            };
        }
        let rate = rates[0] + rates[1] + rates[2];
        Recon {
            distortion: terms.into_iter().sum(),
            rate: quote.map_or(rate, |q| q.scale_bits(rate)),
        }
    }
}

fn scan_slot(cx: usize, cy: usize) -> usize {
    match (cx, cy) {
        (1, 1) => 0,
        (2, 1) => 1,
        (2, 2) => 2,
        (4, 2) => 3,
        (4, 4) => 4,
        (8, 4) => 5,
        (8, 8) => 6,
        (4, 1) => 7,
        _ => unreachable!("unsupported layout candidate"),
    }
}

#[inline]
fn sum_lanes(a: [f32; 8]) -> f32 {
    ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
}

fn coefficient_shape(strategy: u8) -> (usize, usize) {
    let w = COVERED_X[strategy as usize];
    let h = COVERED_Y[strategy as usize];
    (w.max(h), w.min(h))
}

#[archmage::attune(_*, dispatch)]
fn subtract_cfl_pair(x: &mut [f32], y: &[f32], b: &mut [f32], rx: f32, rb: f32) {
    let neg_rx = -rx;
    let neg_rb = -rb;
    for i in 0..y.len() {
        let yi = y[i];
        x[i] = neg_rx.mul_add(yi, x[i]);
        b[i] = neg_rb.mul_add(yi, b[i]);
    }
}

#[inline(always)]
fn biased_level_fast(q: f32, bias_one: f32) -> f32 {
    let abs_q = q.abs();
    let safe_q = if abs_q < 2.0 { 1.0 } else { q };
    let high = q - BIAS_NUMERATOR / safe_q;
    if abs_q == 0.0 {
        0.0
    } else if abs_q == 1.0 {
        bias_one.copysign(q)
    } else {
        high
    }
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*, dispatch)]
fn rebase_luma_error(
    x: &mut [f32],
    y: &[f32],
    b: &mut [f32],
    inverse: &[f32],
    matrix: &[f32],
    cx: usize,
    cy: usize,
    qac: f32,
    inv_qac: f32,
    thresholds: [f32; 4],
    bias_one: f32,
    rx: f32,
    rb: f32,
) {
    let width = cx * 8;
    let height = cy * 8;
    let half_x = cx * 4;
    let half_y = cy * 4;
    for v in 0..height {
        let u_start = if v < cy { cx } else { 0 };
        let v_idx = 2 * usize::from(v >= half_y);
        let t0 = thresholds[v_idx];
        let t1 = thresholds[v_idx + 1];
        let row = v * width;
        for (range, threshold) in [(u_start..half_x, t0), (half_x..width, t1)] {
            for u in range {
                let i = row + u;
                let a = inverse[i] * qac * y[i];
                let q = coefficient_level(a, threshold);
                let error = (a - biased_level_fast(q, bias_one)) * (matrix[i] * inv_qac);
                x[i] = rx.mul_add(error, x[i]);
                b[i] = rb.mul_add(error, b[i]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*, dispatch)]
fn quantize_recon_channel(
    coeffs: &[f32],
    lift: Option<&[f32]>,
    factor: f32,
    inverse: &[f32],
    matrix: &[f32],
    cx: usize,
    cy: usize,
    scale: f32,
    inv_scale: f32,
    thresholds: [f32; 4],
    bias_one: f32,
    magnitude_lut: &[f32; 1024],
    scan: &[u32],
    track_rate: bool,
    error: &mut [f32],
    quantized: &mut [i32],
) -> (usize, usize, [f32; 8]) {
    let width = cx * 8;
    let height = cy * 8;
    let half_x = cx * 4;
    let half_y = cy * 4;
    let mut nonzero = 0usize;
    let mut last = 0usize;
    let mut magnitude = [0.0f32; 8];
    if !track_rate {
        // Pure SIMD path (no rate tracking): split each row at `half_x` so
        // `threshold` is loop-invariant and `biased_level_fast` vectorizes
        // cleanly without branches or table lookups.
        if let Some(lift) = lift {
            for v in 0..height {
                let row = v * width;
                let u_start = if v < cy {
                    error[row..row + cx].fill(0.0);
                    quantized[row..row + cx].fill(0);
                    cx
                } else {
                    0
                };
                let v_idx = 2 * usize::from(v >= half_y);
                let t0 = thresholds[v_idx];
                let t1 = thresholds[v_idx + 1];
                for (range, threshold) in [(u_start..half_x, t0), (half_x..width, t1)] {
                    for u in range {
                        let i = row + u;
                        let coeff = factor.mul_add(lift[i], coeffs[i]);
                        let a = inverse[i] * scale * coeff;
                        let q = coefficient_level(a, threshold);
                        error[i] = (a - biased_level_fast(q, bias_one)) * (matrix[i] * inv_scale);
                        quantized[i] = q as i32;
                    }
                }
            }
        } else {
            for v in 0..height {
                let row = v * width;
                let u_start = if v < cy {
                    error[row..row + cx].fill(0.0);
                    quantized[row..row + cx].fill(0);
                    cx
                } else {
                    0
                };
                let v_idx = 2 * usize::from(v >= half_y);
                let t0 = thresholds[v_idx];
                let t1 = thresholds[v_idx + 1];
                for (range, threshold) in [(u_start..half_x, t0), (half_x..width, t1)] {
                    for u in range {
                        let i = row + u;
                        let a = inverse[i] * scale * coeffs[i];
                        let q = coefficient_level(a, threshold);
                        error[i] = (a - biased_level_fast(q, bias_one)) * (matrix[i] * inv_scale);
                        quantized[i] = q as i32;
                    }
                }
            }
        }
        return (0, 0, magnitude);
    }

    // Rate-tracked path: run the vectorizable quantization pass first, then
    // scan quantized levels for the sparse nonzero rate terms.
    if let Some(lift) = lift {
        for v in 0..height {
            let row = v * width;
            let u_start = if v < cy {
                error[row..row + cx].fill(0.0);
                quantized[row..row + cx].fill(0);
                cx
            } else {
                0
            };
            let v_idx = 2 * usize::from(v >= half_y);
            let t0 = thresholds[v_idx];
            let t1 = thresholds[v_idx + 1];
            for (range, threshold) in [(u_start..half_x, t0), (half_x..width, t1)] {
                for u in range {
                    let i = row + u;
                    let coeff = factor.mul_add(lift[i], coeffs[i]);
                    let a = inverse[i] * scale * coeff;
                    let q = coefficient_level(a, threshold);
                    error[i] = (a - biased_level_fast(q, bias_one)) * (matrix[i] * inv_scale);
                    quantized[i] = q as i32;
                }
            }
        }
    } else {
        for v in 0..height {
            let row = v * width;
            let u_start = if v < cy {
                error[row..row + cx].fill(0.0);
                quantized[row..row + cx].fill(0);
                cx
            } else {
                0
            };
            let v_idx = 2 * usize::from(v >= half_y);
            let t0 = thresholds[v_idx];
            let t1 = thresholds[v_idx + 1];
            for (range, threshold) in [(u_start..half_x, t0), (half_x..width, t1)] {
                for u in range {
                    let i = row + u;
                    let a = inverse[i] * scale * coeffs[i];
                    let q = coefficient_level(a, threshold);
                    error[i] = (a - biased_level_fast(q, bias_one)) * (matrix[i] * inv_scale);
                    quantized[i] = q as i32;
                }
            }
        }
    }
    for v in 0..height {
        let row = v * width;
        let u_start = if v < cy { cx } else { 0 };
        for u in u_start..width {
            let i = row + u;
            let q = quantized[i];
            if q != 0 {
                nonzero += 1;
                last = last.max(scan[i] as usize);
                let abs_q = q.unsigned_abs() as usize;
                magnitude[u & 7] += magnitude_lut
                    .get(abs_q)
                    .copied()
                    .unwrap_or_else(|| jxl_simd::fast_log2f(1.0 + abs_q as f32));
            }
        }
    }
    (nonzero, last, magnitude)
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*, dispatch)]
fn channel_cost(
    coeffs: &[f32],
    inverse: &[f32],
    cx: usize,
    cy: usize,
    scale: f32,
    thresholds: [f32; 4],
    bias_one: f32,
    magnitude: &[f32; 1024],
    scan: &[u32],
    out: Option<&mut [i32]>,
) -> (f32, f32) {
    let width = cx * 8;
    let height = cy * 8;
    let half_x = cx * 4;
    let half_y = cy * 4;
    let mut error = [0.0f32; 8];
    let mut rate = [0.0f32; 8];
    let mut nonzero = 0;
    let mut last = 0;
    if let Some(out) = out {
        for v in 0..height {
            let row = v * width;
            let u_start = if v < cy {
                out[row..row + cx].fill(0);
                cx
            } else {
                0
            };
            let v_idx = 2 * usize::from(v >= half_y);
            let t0 = thresholds[v_idx];
            let t1 = thresholds[v_idx + 1];
            for (range, threshold) in [(u_start..half_x, t0), (half_x..width, t1)] {
                for u in range {
                    let i = row + u;
                    let a = inverse[i] * scale * coeffs[i];
                    let q = coefficient_level(a, threshold);
                    let residual = a - biased_level_fast(q, bias_one);
                    error[u & 7] += residual * residual;
                    out[i] = q as i32;
                }
            }
        }
        return (sum_lanes(error), 0.0);
    }
    for v in 0..height {
        let row = v * width;
        let u_start = if v < cy { cx } else { 0 };
        let v_idx = 2 * usize::from(v >= half_y);
        let t0 = thresholds[v_idx];
        let t1 = thresholds[v_idx + 1];
        for (range, threshold) in [(u_start..half_x, t0), (half_x..width, t1)] {
            for u in range {
                let i = row + u;
                let a = inverse[i] * scale * coeffs[i];
                let q = coefficient_level(a, threshold);
                let residual = a - biased_level_fast(q, bias_one);
                error[u & 7] += residual * residual;
                let quant = q.abs() as usize;
                if quant != 0 {
                    nonzero += 1;
                    rate[u & 7] += magnitude
                        .get(quant)
                        .copied()
                        .unwrap_or_else(|| jxl_simd::fast_log2f(1.0 + q.abs()));
                    last = last.max(scan[i] as usize);
                }
            }
        }
    }
    let zeros = (last + 1).saturating_sub(cx * cy + nonzero);
    let bits = nonzero as f32 * 1.6
        + sum_lanes(rate)
        + 0.4 * (1.0 + nonzero as f32).log2()
        + 0.5 * zeros as f32;
    (sum_lanes(error), bits)
}

fn inverse_reconstruction(strategy: u8, coefficients: &[f32], output: &mut [f32]) {
    apply_idct_for_strategy(strategy, coefficients, output, false);
}
