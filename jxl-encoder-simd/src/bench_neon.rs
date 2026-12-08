// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Narrow, token-free NEON kernel hooks for `benches/kernel_tiers.rs`.
//!
//! `#[doc(hidden)]` — exists solely so the NEON-vs-scalar benchmark harness can
//! time the 17 hand-written NEON kernels directly inside an `#[attune(neon)]` /
//! `#[target_feature(enable = "neon")]` context without re-exporting archmage
//! tokens or token-taking kernel families from the public crate root.

#![allow(clippy::too_many_arguments)]

#[archmage::attune(neon)]
pub fn compute_mask1x1_neon(xyb_y: &[f32], width: usize, height: usize, output: &mut [f32]) {
    let token = archmage::NeonToken::from_context();
    crate::mask1x1::compute_mask1x1_neon(token, xyb_y, width, height, output);
}

#[archmage::attune(neon)]
pub fn dct_8x8_neon(input: &[f32; 64], output: &mut [f32; 64]) {
    let token = archmage::NeonToken::from_context();
    crate::dct8::dct_8x8_neon(token, input, output);
}

#[archmage::attune(neon)]
pub fn idct_8x8_neon(input: &[f32; 64], output: &mut [f32; 64]) {
    let token = archmage::NeonToken::from_context();
    crate::dct8::idct_8x8_neon(token, input, output);
}

#[archmage::attune(neon)]
pub fn dct_16x16_neon(input: &[f32; 256], output: &mut [f32; 256]) {
    let token = archmage::NeonToken::from_context();
    crate::dct16::dct_16x16_neon(token, input, output);
}

#[archmage::attune(neon)]
pub fn dct_16x8_neon(input: &[f32; 128], output: &mut [f32; 128]) {
    let token = archmage::NeonToken::from_context();
    crate::dct16::dct_16x8_neon(token, input, output);
}

#[archmage::attune(neon)]
pub fn dct_8x16_neon(input: &[f32; 128], output: &mut [f32; 128]) {
    let token = archmage::NeonToken::from_context();
    crate::dct16::dct_8x16_neon(token, input, output);
}

#[archmage::attune(neon)]
pub fn idct_16x16_neon(input: &[f32; 256], output: &mut [f32; 256]) {
    let token = archmage::NeonToken::from_context();
    crate::idct16::idct_16x16_neon(token, input, output);
}

#[archmage::attune(neon)]
pub fn idct_16x8_neon(input: &[f32; 128], output: &mut [f32; 128]) {
    let token = archmage::NeonToken::from_context();
    crate::idct16::idct_16x8_neon(token, input, output);
}

#[archmage::attune(neon)]
pub fn idct_8x16_neon(input: &[f32; 128], output: &mut [f32; 128]) {
    let token = archmage::NeonToken::from_context();
    crate::idct16::idct_8x16_neon(token, input, output);
}

#[archmage::attune(neon)]
pub fn dequant_dct8_neon(
    quant_ac_x: &[i32; 64],
    quant_ac_y: &[i32; 64],
    quant_ac_b: &[i32; 64],
    weights_x: &[f32; 64],
    weights_y: &[f32; 64],
    weights_b: &[f32; 64],
    qac_qm: [f32; 3],
    x_factor: f32,
    b_factor: f32,
    output_x: &mut [f32; 64],
    output_y: &mut [f32; 64],
    output_b: &mut [f32; 64],
) {
    let token = archmage::NeonToken::from_context();
    crate::dequant::dequant_dct8_neon(
        token, quant_ac_x, quant_ac_y, quant_ac_b, weights_x, weights_y, weights_b, qac_qm,
        x_factor, b_factor, output_x, output_y, output_b,
    );
}

#[archmage::attune(neon)]
pub fn epf_step1_neon(
    in_x: &[f32],
    in_y: &[f32],
    in_b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    width: usize,
    height: usize,
    in_stride: usize,
    pad: usize,
    sigma_scale: f32,
    border_sigma_mul: f32,
) {
    let token = archmage::NeonToken::from_context();
    crate::epf::epf_step1_neon(
        token,
        in_x,
        in_y,
        in_b,
        out_x,
        out_y,
        out_b,
        inv_sigma,
        xsize_blocks,
        width,
        height,
        in_stride,
        pad,
        sigma_scale,
        border_sigma_mul,
    );
}

#[archmage::attune(neon)]
pub fn epf_step2_neon(
    in_x: &[f32],
    in_y: &[f32],
    in_b: &[f32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
    inv_sigma: &[f32],
    xsize_blocks: usize,
    width: usize,
    height: usize,
    in_stride: usize,
    pad: usize,
    sigma_scale: f32,
    border_sigma_mul: f32,
) {
    let token = archmage::NeonToken::from_context();
    crate::epf::epf_step2_neon(
        token,
        in_x,
        in_y,
        in_b,
        out_x,
        out_y,
        out_b,
        inv_sigma,
        xsize_blocks,
        width,
        height,
        in_stride,
        pad,
        sigma_scale,
        border_sigma_mul,
    );
}

#[archmage::attune(neon)]
pub fn gab_smooth_neon(
    output: &mut [f32],
    input: &[f32],
    width: usize,
    height: usize,
    w_center: f32,
    w1: f32,
    w2: f32,
) {
    let token = archmage::NeonToken::from_context();
    crate::gab::gab_smooth_neon(token, output, input, width, height, w_center, w1, w2);
}

#[archmage::attune(neon)]
pub fn is_finite_plane_neon(plane: &[f32]) -> bool {
    let token = archmage::NeonToken::from_context();
    crate::sanitize::is_finite_plane_neon(token, plane)
}

#[archmage::attune(neon)]
pub fn quantize_dct8_neon(
    dct_coeffs: &[f32; 64],
    weights: &[f32; 64],
    qac_qm: f32,
    thresholds: &[f32; 4],
    output: &mut [i32; 64],
) {
    let token = archmage::NeonToken::from_context();
    crate::quantize::quantize_dct8_neon(token, dct_coeffs, weights, qac_qm, thresholds, output);
}

#[archmage::attune(neon)]
pub fn sanitize_finite_neon(plane: &mut [f32]) -> bool {
    let token = archmage::NeonToken::from_context();
    crate::sanitize::sanitize_finite_neon(token, plane)
}

#[archmage::attune(neon)]
pub fn shannon_entropy_neon(counts: &[i32], total_count: usize) -> f32 {
    let token = archmage::NeonToken::from_context();
    crate::entropy::shannon_entropy_impl_neon(token, counts, total_count)
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use archmage::SimdToken;

    #[archmage::arcane]
    fn check_all_17_hooks(t: archmage::NeonToken) {
        // 1. compute_mask1x1_neon (non-multiple-of-4 width for tail coverage)
        let (w, h) = (19usize, 7usize);
        let plane: Vec<f32> = (0..w * h)
            .map(|i| 0.05 + ((i * 37 + 11) % 211) as f32 / 300.0)
            .collect();
        let (mut a, mut b) = (vec![0.0f32; w * h], vec![0.0f32; w * h]);
        compute_mask1x1_neon(&plane, w, h, &mut a);
        crate::mask1x1::compute_mask1x1_neon(t, &plane, w, h, &mut b);
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 2-9. DCT/IDCT hooks
        let in64: [f32; 64] = core::array::from_fn(|i| (i as f32 - 31.5) * 0.05);
        let in128: [f32; 128] = core::array::from_fn(|i| (i as f32 - 63.5) * 0.03);
        let in256: [f32; 256] = core::array::from_fn(|i| (i as f32 - 127.5) * 0.02);

        let (mut o1, mut o2) = ([0.0f32; 64], [0.0f32; 64]);
        dct_8x8_neon(&in64, &mut o1);
        crate::dct8::dct_8x8_neon(t, &in64, &mut o2);
        assert_eq!(o1.map(f32::to_bits), o2.map(f32::to_bits));

        idct_8x8_neon(&in64, &mut o1);
        crate::dct8::idct_8x8_neon(t, &in64, &mut o2);
        assert_eq!(o1.map(f32::to_bits), o2.map(f32::to_bits));

        let (mut o1, mut o2) = ([0.0f32; 256], [0.0f32; 256]);
        dct_16x16_neon(&in256, &mut o1);
        crate::dct16::dct_16x16_neon(t, &in256, &mut o2);
        assert_eq!(o1.map(f32::to_bits), o2.map(f32::to_bits));

        idct_16x16_neon(&in256, &mut o1);
        crate::idct16::idct_16x16_neon(t, &in256, &mut o2);
        assert_eq!(o1.map(f32::to_bits), o2.map(f32::to_bits));

        let (mut o1, mut o2) = ([0.0f32; 128], [0.0f32; 128]);
        dct_16x8_neon(&in128, &mut o1);
        crate::dct16::dct_16x8_neon(t, &in128, &mut o2);
        assert_eq!(o1.map(f32::to_bits), o2.map(f32::to_bits));

        dct_8x16_neon(&in128, &mut o1);
        crate::dct16::dct_8x16_neon(t, &in128, &mut o2);
        assert_eq!(o1.map(f32::to_bits), o2.map(f32::to_bits));

        idct_16x8_neon(&in128, &mut o1);
        crate::idct16::idct_16x8_neon(t, &in128, &mut o2);
        assert_eq!(o1.map(f32::to_bits), o2.map(f32::to_bits));

        idct_8x16_neon(&in128, &mut o1);
        crate::idct16::idct_8x16_neon(t, &in128, &mut o2);
        assert_eq!(o1.map(f32::to_bits), o2.map(f32::to_bits));

        // 10. dequant_dct8_neon
        let q: [i32; 64] = core::array::from_fn(|i| (i as i32 % 17) - 8);
        let wt: [f32; 64] = core::array::from_fn(|i| 1.0 + i as f32 * 0.01);
        let (mut ax, mut ay, mut ab) = ([0.0f32; 64], [0.0f32; 64], [0.0f32; 64]);
        let (mut bx, mut by, mut bb) = ([0.0f32; 64], [0.0f32; 64], [0.0f32; 64]);
        dequant_dct8_neon(
            &q,
            &q,
            &q,
            &wt,
            &wt,
            &wt,
            [1.0, 1.0, 1.0],
            0.5,
            0.5,
            &mut ax,
            &mut ay,
            &mut ab,
        );
        crate::dequant::dequant_dct8_neon(
            t,
            &q,
            &q,
            &q,
            &wt,
            &wt,
            &wt,
            [1.0, 1.0, 1.0],
            0.5,
            0.5,
            &mut bx,
            &mut by,
            &mut bb,
        );
        assert_eq!(ax.map(f32::to_bits), bx.map(f32::to_bits));
        assert_eq!(ay.map(f32::to_bits), by.map(f32::to_bits));
        assert_eq!(ab.map(f32::to_bits), bb.map(f32::to_bits));

        // 11-12. epf_step1_neon & epf_step2_neon
        let (xb, yb) = (2usize, 2usize);
        let (ew, eh, pad) = (xb * 8, yb * 8, 2usize);
        let stride = ew + 2 * pad;
        let px = crate::epf::pad_plane(&vec![0.1f32; ew * eh], ew, eh, pad);
        let py = crate::epf::pad_plane(&vec![0.4f32; ew * eh], ew, eh, pad);
        let pb = crate::epf::pad_plane(&vec![0.3f32; ew * eh], ew, eh, pad);
        let isg = vec![0.7f32; xb * yb];
        let (mut ax, mut ay, mut ab) = (
            vec![0.0f32; ew * eh],
            vec![0.0f32; ew * eh],
            vec![0.0f32; ew * eh],
        );
        let (mut bx, mut by, mut bb) = (
            vec![0.0f32; ew * eh],
            vec![0.0f32; ew * eh],
            vec![0.0f32; ew * eh],
        );
        epf_step1_neon(
            &px,
            &py,
            &pb,
            &mut ax,
            &mut ay,
            &mut ab,
            &isg,
            xb,
            ew,
            eh,
            stride,
            pad,
            1.65,
            2.0 / 3.0,
        );
        crate::epf::epf_step1_neon(
            t,
            &px,
            &py,
            &pb,
            &mut bx,
            &mut by,
            &mut bb,
            &isg,
            xb,
            ew,
            eh,
            stride,
            pad,
            1.65,
            2.0 / 3.0,
        );
        assert_eq!(
            ax.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bx.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            ay.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            by.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            ab.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        epf_step2_neon(
            &px,
            &py,
            &pb,
            &mut ax,
            &mut ay,
            &mut ab,
            &isg,
            xb,
            ew,
            eh,
            stride,
            pad,
            1.65,
            2.0 / 3.0,
        );
        crate::epf::epf_step2_neon(
            t,
            &px,
            &py,
            &pb,
            &mut bx,
            &mut by,
            &mut bb,
            &isg,
            xb,
            ew,
            eh,
            stride,
            pad,
            1.65,
            2.0 / 3.0,
        );
        assert_eq!(
            ax.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bx.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            ay.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            by.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            ab.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 13. gab_smooth_neon
        let (mut g1, mut g2) = (vec![0.0f32; w * h], vec![0.0f32; w * h]);
        gab_smooth_neon(&mut g1, &plane, w, h, 0.7, 0.15, 0.05);
        crate::gab::gab_smooth_neon(t, &mut g2, &plane, w, h, 0.7, 0.15, 0.05);
        assert_eq!(
            g1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            g2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 14. is_finite_plane_neon (odd tail length)
        let mut fin = vec![1.0f32; 19];
        assert_eq!(
            is_finite_plane_neon(&fin),
            crate::sanitize::is_finite_plane_neon(t, &fin)
        );
        fin[18] = f32::NAN;
        assert_eq!(
            is_finite_plane_neon(&fin),
            crate::sanitize::is_finite_plane_neon(t, &fin)
        );

        // 15. quantize_dct8_neon
        let (mut q1, mut q2) = ([0i32; 64], [0i32; 64]);
        let th = [0.6f32; 4];
        quantize_dct8_neon(&in64, &wt, 1.0, &th, &mut q1);
        crate::quantize::quantize_dct8_neon(t, &in64, &wt, 1.0, &th, &mut q2);
        assert_eq!(q1, q2);

        // 16. sanitize_finite_neon
        let mut s1 = fin.clone();
        let mut s2 = fin;
        assert_eq!(
            sanitize_finite_neon(&mut s1),
            crate::sanitize::sanitize_finite_neon(t, &mut s2)
        );
        assert_eq!(
            s1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 17. shannon_entropy_neon
        let counts: Vec<i32> = (0..37).map(|i| (i * 13) % 29).collect();
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        assert_eq!(
            shannon_entropy_neon(&counts, total).to_bits(),
            crate::entropy::shannon_entropy_impl_neon(t, &counts, total).to_bits(),
        );
    }

    #[test]
    fn bench_neon_hooks_match_private_kernels_bit_for_bit() {
        let _lock = archmage::testing::lock_token_testing();
        let t = archmage::NeonToken::summon().expect("aarch64 requires NEON");
        check_all_17_hooks(t);
    }
}
