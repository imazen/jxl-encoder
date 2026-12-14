// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Quantization-error reconstruction for the ExtraSlow layout shortlist.

use super::Opsin;
use super::madd;

const RD_LAMBDA: f32 = 0.080_867_17;
pub(super) const METADATA_BITS: f32 = 2.646_574;

#[derive(Clone, Copy)]
pub(super) struct Recon {
    pub(super) distortion: f32,
    pub(super) rate: f32,
}

impl Recon {
    pub(super) fn cost(self, distance: f32) -> f32 {
        madd(lambda(distance), self.rate + METADATA_BITS, self.distortion)
    }

    pub(super) fn refinement_cost(self, distance: f32) -> f32 {
        madd(lambda(distance), self.rate, self.distortion)
    }

    pub(super) fn fine_cost(self, distance: f32, learned: bool) -> f32 {
        let (lambda, charge) = self.admission_charge(distance, learned);
        madd(lambda, charge, self.cost(distance))
    }

    pub(super) fn leaf_cost(self, distance: f32) -> f32 {
        madd(lambda(distance), self.rate + 4.0, self.distortion)
    }

    pub(super) fn fine_leaf_cost(self, distance: f32, learned: bool) -> f32 {
        let (lambda, charge) = self.admission_charge(distance, learned);
        madd(lambda, charge, self.leaf_cost(distance))
    }

    fn admission_charge(self, distance: f32, learned: bool) -> (f32, f32) {
        if learned {
            (lambda(distance), (self.rate * 0.1).min(24.0))
        } else {
            (lambda(distance).max(RD_LAMBDA), 24.0)
        }
    }
}

pub(super) fn lambda(distance: f32) -> f32 {
    let ramp = ((distance - 1.0) * (1.0 / 3.0)).clamp(0.0, 1.0);
    let scale = if distance > 1.0 && distance < 2.0 {
        madd((distance - 1.0).powf(1.33), (1.0 / 3.0) * 9.75, 0.25)
    } else {
        madd(ramp, 9.75, 0.25)
    };
    RD_LAMBDA * scale
}

#[inline]
fn horizontal_sum(values: [f32; 8]) -> f32 {
    let a: [f32; 4] = core::array::from_fn(|i| values[i] + values[i + 4]);
    (a[0] + a[1]) + (a[2] + a[3])
}

/// Windowed SSIM with the same eight-column reduction as the AVX2 reference on
/// full windows, and only the visible samples in cropped edge windows.
#[allow(clippy::too_many_arguments)]
pub(super) fn deficit(
    image: Opsin<'_>,
    c: usize,
    px: usize,
    py: usize,
    w: usize,
    h: usize,
    error: &[f32],
) -> f32 {
    let visible_w = w.min(image.width - px);
    let visible_h = h.min(image.height - py);
    deficit_rows(
        image.plane(c),
        image.stride(),
        px,
        py,
        visible_w,
        visible_h,
        w,
        error,
    )
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*, dispatch)]
fn deficit_rows(
    plane: &[f32],
    stride: usize,
    px: usize,
    py: usize,
    visible_w: usize,
    visible_h: usize,
    w: usize,
    error: &[f32],
) -> f32 {
    const C1: f32 = 1e-4;
    const C2: f32 = 9e-4;
    let mut result = 0.0;
    for y in (0..visible_h).step_by(8) {
        let bh = 8.min(visible_h - y);
        for x in (0..visible_w).step_by(8) {
            let bw = 8.min(visible_w - x);
            let origin = plane[(py + y) * stride + px + x];
            let other_origin = origin - error[y * w + x];
            let (mut sum_a, mut sum_b) = ([0.0f32; 8], [0.0f32; 8]);
            if bw == 8 {
                for row in y..y + bh {
                    let orig_off = (py + row) * stride + px + x;
                    let err_off = row * w + x;
                    let original: &[f32; 8] = plane[orig_off..orig_off + 8].try_into().unwrap();
                    let err: &[f32; 8] = error[err_off..err_off + 8].try_into().unwrap();
                    for lane in 0..8 {
                        let pixel = original[lane];
                        let other = pixel - err[lane];
                        sum_a[lane] += pixel - origin;
                        sum_b[lane] += other - other_origin;
                    }
                }
            } else {
                for row in y..y + bh {
                    let orig_off = (py + row) * stride + px + x;
                    let err_off = row * w + x;
                    let original = &plane[orig_off..orig_off + bw];
                    let err = &error[err_off..err_off + bw];
                    for lane in 0..bw {
                        let pixel = original[lane];
                        let other = pixel - err[lane];
                        sum_a[lane] += pixel - origin;
                        sum_b[lane] += other - other_origin;
                    }
                }
            }
            let count = (bh * bw) as f32;
            let scale = count.recip();
            let mean_a = origin + horizontal_sum(sum_a) * scale;
            let mean_b = other_origin + horizontal_sum(sum_b) * scale;
            let (mut var_a, mut var_b, mut cov) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
            if bw == 8 {
                for row in y..y + bh {
                    let orig_off = (py + row) * stride + px + x;
                    let err_off = row * w + x;
                    let original: &[f32; 8] = plane[orig_off..orig_off + 8].try_into().unwrap();
                    let err: &[f32; 8] = error[err_off..err_off + 8].try_into().unwrap();
                    for lane in 0..8 {
                        let pixel = original[lane];
                        let other = pixel - err[lane];
                        let a = pixel - mean_a;
                        let b = other - mean_b;
                        var_a[lane] = a.mul_add(a, var_a[lane]);
                        var_b[lane] = b.mul_add(b, var_b[lane]);
                        cov[lane] = a.mul_add(b, cov[lane]);
                    }
                }
            } else {
                for row in y..y + bh {
                    let orig_off = (py + row) * stride + px + x;
                    let err_off = row * w + x;
                    let original = &plane[orig_off..orig_off + bw];
                    let err = &error[err_off..err_off + bw];
                    for lane in 0..bw {
                        let pixel = original[lane];
                        let other = pixel - err[lane];
                        let a = pixel - mean_a;
                        let b = other - mean_b;
                        var_a[lane] = a.mul_add(a, var_a[lane]);
                        var_b[lane] = b.mul_add(b, var_b[lane]);
                        cov[lane] = a.mul_add(b, cov[lane]);
                    }
                }
            }
            let var_a = horizontal_sum(var_a) * scale;
            let var_b = horizontal_sum(var_b) * scale;
            let covariance = horizontal_sum(cov) * scale;
            let luminance = (2.0 * mean_a * mean_b + C1) / (mean_a * mean_a + mean_b * mean_b + C1);
            let structure = (2.0 * covariance + C2) / (var_a + var_b + C2);
            result += (1.0 - luminance * structure) * count;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attuned_deficit_matches_scalar_bits() {
        let stride = 24;
        let height = 19;
        let plane: alloc::vec::Vec<f32> = (0..stride * height)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01)
            .collect();
        let error: alloc::vec::Vec<f32> = (0..16 * 16)
            .map(|i| ((i * 19 % 53) as f32 - 26.0) * 0.002)
            .collect();
        for (px, py, vw, vh) in [(0, 0, 16, 16), (8, 8, 13, 11), (16, 16, 5, 3)] {
            let attuned = deficit_rows(&plane, stride, px, py, vw, vh, 16, &error);
            let scalar = deficit_rows_scalar(&plane, stride, px, py, vw, vh, 16, &error);
            assert_eq!(attuned.to_bits(), scalar.to_bits());
        }
    }
}
