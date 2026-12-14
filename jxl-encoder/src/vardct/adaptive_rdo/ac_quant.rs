// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use crate::vardct::common::BLOCK_DIM;

#[inline(always)]
pub(in crate::vardct) fn round_ties_away(value: f32) -> f32 {
    // 0x3eff_ffff = 0.5 - 2^-25 (largest f32 strictly less than 0.5).
    // Bit-exact with `f32::round` for every finite f32 (including -0.0),
    // lowering to vector `vaddps` + `vroundps(..., TO_ZERO)` with zero libm calls.
    (value.abs() + f32::from_bits(0x3eff_ffff))
        .trunc()
        .copysign(value)
}

#[inline(always)]
pub(in crate::vardct) fn level(value: f32, threshold: f32) -> f32 {
    if value.abs() >= threshold {
        round_ties_away(value)
    } else {
        0.0
    }
}

#[archmage::attune(_*, dispatch)]
pub(in crate::vardct) fn quantize(
    coeffs: &[f32],
    inverse_weights: &[f32],
    (cx, cy): (usize, usize),
    scale: f32,
    thresholds: &[f32; 4],
    output: &mut [i32],
) {
    let (width, height) = (cx * BLOCK_DIM, cy * BLOCK_DIM);
    debug_assert_eq!(coeffs.len(), width * height);
    debug_assert_eq!(inverse_weights.len(), coeffs.len());
    debug_assert_eq!(output.len(), coeffs.len());
    let lx = width / 2;
    let half_y = height / 2;
    for (y, row) in output.chunks_exact_mut(width).enumerate() {
        let offset = y * width;
        let [low, high] = if y < half_y {
            [thresholds[0], thresholds[1]]
        } else {
            [thresholds[2], thresholds[3]]
        };
        let (left, right) = row.split_at_mut(lx);
        let inv_left = &inverse_weights[offset..offset + lx];
        let coeff_left = &coeffs[offset..offset + lx];
        for i in 0..lx {
            left[i] = level((inv_left[i] * scale) * coeff_left[i], low) as i32;
        }
        let inv_right = &inverse_weights[offset + lx..offset + width];
        let coeff_right = &coeffs[offset + lx..offset + width];
        for i in 0..width - lx {
            right[i] = level((inv_right[i] * scale) * coeff_right[i], high) as i32;
        }
        if y < cy {
            row[..cx].fill(0);
        }
    }
}

pub(in crate::vardct) fn thresholds(
    channel: usize,
    cx: usize,
    cy: usize,
    distance: f32,
    qm: f32,
) -> [f32; 4] {
    let mut normal = [0.58, 0.635, 0.66, 0.7];
    if channel == 0 {
        let rise = ((distance - 0.5) / 0.25).clamp(0.0, 1.0);
        let fall = ((2.0 - distance) / 0.5).clamp(0.0, 1.0);
        let window = rise.min(fall);
        normal[0] += window * (0.5 - normal[0]);
        for t in &mut normal[1..] {
            *t += (1.0 - window) * 0.08;
        }
    } else if channel == 2 {
        normal[1..].fill(if qm > 1.0 { 0.65 } else { 0.75 });
    }
    if cx > 1 || cy > 1 {
        let delta = (0.003 * cx as f32 * cy as f32).min(if channel == 0 { 0.12 } else { 0.08 });
        for t in &mut normal {
            *t -= delta;
        }
    }
    let high_quality = if channel == 1 {
        [0.50, 0.51, 0.52, 0.54]
    } else {
        normal
    };
    let fraction = ((distance - 0.1) / 0.9).clamp(0.0, 1.0);
    core::array::from_fn(|i| high_quality[i] + fraction * (normal[i] - high_quality[i]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_rdo_leaf_levels_use_sign_aware_half_rounding_and_quadrants() {
        let mut input = [0.0; 64];
        input[0] = 250.0;
        input[1] = 2.5;
        input[2] = -2.5;
        input[4] = -0.635;
        input[5] = 0.61;
        input[32] = -0.66;
        input[35] = 0.65;
        input[36] = 0.70;
        input[37] = -0.69;
        let mut out = [i32::MAX; 64];
        quantize(
            &input,
            &[1.0; 64],
            (1, 1),
            1.0,
            &[0.58, 0.635, 0.66, 0.70],
            &mut out,
        );
        assert_eq!([out[0], out[1], out[2], out[4], out[5]], [0, 3, -3, -1, 0]);
        assert_eq!(out[32..38], [-1, 0, 0, 0, 1, 0]);
    }

    #[test]
    fn round_ties_away_matches_f32_round_bits() {
        let edges = [
            0.0f32,
            -0.0,
            f32::from_bits(0x3eff_fffe),
            f32::from_bits(0x3eff_ffff),
            0.5,
            f32::from_bits(0x3f00_0001),
            1.5,
            2.5,
            3.5,
            1023.5,
            1024.5,
            4_194_303.5,
            4_194_304.0,
            4_194_304.5,
            8_388_607.0,
            8_388_607.5,
            8_388_608.0,
            8_388_609.0,
            1e12,
        ];
        for &v in &edges {
            for x in [v, -v] {
                assert_eq!(
                    round_ties_away(x).to_bits(),
                    x.round().to_bits(),
                    "mismatch at {x} ({:#010x})",
                    x.to_bits()
                );
            }
        }
        // Dense sweep around every half-integer in [-1024, 1024].
        for k in -1024i32..=1024 {
            let half = k as f32 + 0.5;
            for delta in [-2i32, -1, 0, 1, 2] {
                let x = f32::from_bits(half.to_bits().wrapping_add_signed(delta));
                assert_eq!(
                    round_ties_away(x).to_bits(),
                    x.round().to_bits(),
                    "dense mismatch at {x} ({:#010x})",
                    x.to_bits()
                );
            }
        }
    }
}
