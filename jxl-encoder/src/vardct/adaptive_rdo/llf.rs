// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use crate::vardct::ac_strategy::*;
#[cfg(feature = "adaptive-rdo-polish")]
use crate::vardct::common::{BLOCK_DIM, DCT_BLOCK_SIZE};
use crate::vardct::dct::*;
use crate::vardct::frame::DistanceParams;

/// Round source DC in writer order, using integer luma for the chroma predictor.
pub(in crate::vardct) struct SourceDcQuantizer {
    scales: [f32; 3],
    cfl: [f32; 3],
}

impl SourceDcQuantizer {
    pub(in crate::vardct) fn new(params: &DistanceParams) -> Self {
        let dc_mul = (1u32 << params.extra_dc_precision) as f32;
        Self {
            scales: params.inv_dc_quant.map(|q| q * params.scale_dc * dc_mul),
            cfl: params.dc_cfl_factors(),
        }
    }

    pub(in crate::vardct) fn quantize(&self, source: [f32; 3]) -> [i32; 3] {
        let y = (source[1] * self.scales[1]).round() as i32;
        let chroma =
            |c: usize| (source[c] * self.scales[c] - y as f32 * self.cfl[c]).round() as i32;
        [chroma(0), y, chroma(2)]
    }
}

pub(in crate::vardct) fn cells_from_llf(
    raw: u8,
    coeffs: &[f32],
    strict_dc: bool,
    cells: &mut [f32],
) {
    match raw {
        RAW_STRATEGY_DCT8 | RAW_STRATEGY_IDENTITY | RAW_STRATEGY_DCT2X2 => cells[0] = coeffs[0],
        RAW_STRATEGY_AFV0..=RAW_STRATEGY_AFV3 => {
            cells[0] = crate::vardct::afv::dc_from_afv(coeffs.first_chunk::<64>().unwrap());
        }
        RAW_STRATEGY_DCT4X4 => cells[0] = dc_from_dct_4x4_full(coeffs.first_chunk::<64>().unwrap()),
        RAW_STRATEGY_DCT4X8 => cells[0] = dc_from_dct_4x8_full(coeffs.first_chunk::<64>().unwrap()),
        RAW_STRATEGY_DCT8X4 => cells[0] = dc_from_dct_8x4_full(coeffs.first_chunk::<64>().unwrap()),
        RAW_STRATEGY_DCT16X8 => {
            cells[..2].copy_from_slice(&dc_from_dct_16x8(coeffs.first_chunk::<128>().unwrap()));
        }
        RAW_STRATEGY_DCT8X16 => {
            cells[..2].copy_from_slice(&dc_from_dct_8x16(coeffs.first_chunk::<128>().unwrap()));
        }
        RAW_STRATEGY_DCT16X16 => {
            cells[..4].copy_from_slice(&dc_from_dct_16x16(coeffs.first_chunk::<256>().unwrap()));
        }
        RAW_STRATEGY_DCT32X8 => {
            cells[..4].copy_from_slice(&dc_from_dct_32x8(coeffs.first_chunk::<256>().unwrap()));
        }
        RAW_STRATEGY_DCT8X32 => {
            cells[..4].copy_from_slice(&dc_from_dct_8x32(coeffs.first_chunk::<256>().unwrap()));
        }
        RAW_STRATEGY_DCT32X16 => {
            cells[..8].copy_from_slice(&dc_from_dct_32x16(coeffs.first_chunk::<512>().unwrap()));
        }
        RAW_STRATEGY_DCT16X32 => {
            cells[..8].copy_from_slice(&dc_from_dct_16x32(coeffs.first_chunk::<512>().unwrap()));
        }
        RAW_STRATEGY_DCT32X32 => {
            let coefficients = coeffs.first_chunk::<1024>().unwrap();
            let grid = if strict_dc {
                dc_from_dct_32x32_lj(coefficients)
            } else {
                dc_from_dct_32x32(coefficients)
            };
            cells[..16].copy_from_slice(&grid);
        }
        RAW_STRATEGY_DCT64X64 => cells[..64].copy_from_slice(&dc_from_dct_64x64(coeffs)),
        RAW_STRATEGY_DCT64X32 => cells[..32].copy_from_slice(&dc_from_dct_64x32(coeffs)),
        RAW_STRATEGY_DCT32X64 => cells[..32].copy_from_slice(&dc_from_dct_32x64(coeffs)),
        RAW_STRATEGY_DCT128X128 => cells[..256].copy_from_slice(&dc_from_dct_128x128(coeffs)),
        RAW_STRATEGY_DCT128X64 => cells[..128].copy_from_slice(&dc_from_dct_128x64(coeffs)),
        RAW_STRATEGY_DCT64X128 => cells[..128].copy_from_slice(&dc_from_dct_64x128(coeffs)),
        _ => unreachable!("unsupported DC transform"),
    }
}

#[cfg(feature = "adaptive-rdo-polish")]
pub(in crate::vardct) struct Projection {
    raw: u8,
    blocks: (usize, usize),
    columns: Vec<f32>,
}

#[cfg(feature = "adaptive-rdo-polish")]
impl Projection {
    pub(in crate::vardct) fn new(raw: u8) -> Self {
        let blocks = (COVERED_X[raw as usize], COVERED_Y[raw as usize]);
        let n = blocks.0 * blocks.1;
        let cx = blocks.0.max(blocks.1);
        let mut matrix = vec![0.0; n * n];
        let mut coeffs = vec![0.0; n * DCT_BLOCK_SIZE];
        let mut cells = vec![0.0; n];
        for j in 0..n {
            let at = j / cx * cx * BLOCK_DIM + j % cx;
            coeffs[at] = 1.0;
            // Single-block transforms take their block mean from slot zero.
            if n == 1 {
                cells[0] = coeffs[0];
            } else {
                cells_from_llf(raw, &coeffs, false, &mut cells);
            }
            coeffs[at] = 0.0;
            for (i, &value) in cells.iter().enumerate() {
                matrix[i * n + j] = value;
            }
        }
        let rows = invert(&mut matrix, n);
        let columns = (0..n * n).map(|i| rows[(i % n) * n + i / n]).collect();
        Self {
            raw,
            blocks,
            columns,
        }
    }

    /// Read each DC cell once in source order when forming one LLF vector.
    pub(in crate::vardct) fn render(&self, cells: &[f32], coeffs: &mut [f32], pixels: &mut [f32]) {
        let (w, h) = self.blocks;
        let cx = w.max(h);
        let n = w * h;
        let len = n * DCT_BLOCK_SIZE;
        assert_eq!(n, cells.len());
        if self.raw == RAW_STRATEGY_DCT8 {
            pixels[..len].fill(cells[0]);
            return;
        }
        coeffs[..len].fill(0.0);
        for j in 0..n {
            let sum = cells.iter().enumerate().fold(-0.0, |sum, (k, &value)| {
                self.columns[k * n + j].mul_add(value, sum)
            });
            coeffs[j / cx * cx * BLOCK_DIM + j % cx] = sum;
        }
        super::inverse::inverse(
            self.raw,
            (w * BLOCK_DIM, h * BLOCK_DIM),
            &coeffs[..len],
            &mut pixels[..len],
        );
    }
}

#[cfg(feature = "adaptive-rdo-polish")]
fn invert(matrix: &mut [f32], n: usize) -> Vec<f32> {
    let mut inverse = vec![0.0; n * n];
    for i in 0..n {
        inverse[i * n + i] = 1.0;
    }
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&a, &b| {
                matrix[a * n + col]
                    .abs()
                    .total_cmp(&matrix[b * n + col].abs())
            })
            .expect("projection pivot");
        for k in 0..n {
            matrix.swap(col * n + k, pivot * n + k);
            inverse.swap(col * n + k, pivot * n + k);
        }
        let reciprocal = matrix[col * n + col].recip();
        for k in 0..n {
            matrix[col * n + k] *= reciprocal;
            inverse[col * n + k] *= reciprocal;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = matrix[row * n + col];
            if factor == 0.0 {
                continue;
            }
            for k in 0..n {
                matrix[row * n + k] -= factor * matrix[col * n + k];
                inverse[row * n + k] -= factor * inverse[col * n + k];
            }
        }
    }
    inverse
}

#[cfg(all(test, feature = "adaptive-rdo-polish"))]
#[test]
fn source_llf_projection_preserves_each_cell_in_both_128_rectangles() {
    for raw in [
        RAW_STRATEGY_DCT128X64,
        RAW_STRATEGY_DCT64X128,
        RAW_STRATEGY_DCT128X128,
    ] {
        let projection = Projection::new(raw);
        let (w, h) = projection.blocks;
        let n = w * h;
        let mut input = vec![0.0; n];
        let mut output = vec![0.0; n];
        let mut coeffs = vec![0.0; n * DCT_BLOCK_SIZE];
        let mut pixels = coeffs.clone();
        for slot in [0, w - 1, n / 2, n - 1] {
            input[slot] = 0.25;
            projection.render(&input, &mut coeffs, &mut pixels);
            cells_from_llf(raw, &coeffs, false, &mut output);
            for (&a, &b) in input.iter().zip(&output) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "strategy {raw}, cell {slot}, {a} != {b}"
                );
            }
            input[slot] = 0.0;
        }
    }
}
