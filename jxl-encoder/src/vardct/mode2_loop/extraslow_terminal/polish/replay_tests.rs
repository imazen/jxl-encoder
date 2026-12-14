// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::*;
use crate::vardct::ac_strategy::{
    RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT128X128,
};
use crate::vardct::encoder::VarDctEncoder;
use crate::vardct::quantize::adjust_quant_bias;

#[test]
fn cross_quote_preserves_settled_pixels_and_loss() {
    let full = Rect::full(33, 29);
    let source = core::array::from_fn(|c| {
        (0..full.width() * full.height())
            .map(|pos| ((pos + 19 * c) % 97) as f32 / 128.0)
            .collect::<Vec<_>>()
    });
    let mut expected = source.clone();
    let reference = PreparedReference::new(image(region(&source, full)).unwrap()).unwrap();
    let mut judge = CrossSsim2::new(&reference, region(&source, full)).unwrap();
    for (x0, y0, value) in [(8, 5, 0.0), (13, 9, 0.7)] {
        let rect = Rect {
            x0,
            y0,
            x1: x0 + 8,
            y1: y0 + 8,
        };
        let pixels = core::array::from_fn(|_| vec![value; 64]);
        let edit = region(&pixels, rect);
        let before = judge.deficit().to_bits();
        let quoted = judge.quote(edit, None).unwrap();
        assert_eq!(judge.deficit().to_bits(), before);
        for (actual, prior) in judge.pixels().pixels.iter().zip(&expected) {
            assert!(
                actual
                    .iter()
                    .zip(prior)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        judge.install(edit, None).unwrap();
        edit.copy_into(&mut expected, full.width());
        assert_eq!(judge.deficit().to_bits(), quoted.to_bits());
        for (actual, exp) in judge.pixels().pixels.iter().zip(&expected) {
            assert_eq!(*actual, exp.as_slice());
        }
    }
}

#[test]
fn extraslow_common_input_impulses_match_reference() {
    let (w, h) = (145usize, 139usize);
    let mut source = core::array::from_fn::<_, 3, _>(|_| vec![0.0; w * h]);
    let mut recon = source.clone();
    let dw = w.div_ceil(8);
    let mut dc = core::array::from_fn(|_| vec![0.0; dw * h.div_ceil(8)]);
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                let v =
                    [0.015f32, 0.35, 0.36][c] + ((x * 23 + y * 17 + c * 29) % 67) as f32 * 0.00037;
                source[c][y * w + x] = v;
                recon[c][y * w + x] = v + (((x * 3 + y * 5 + c * 7) % 19) as f32 - 9.0) * 0.00053;
            }
        }
        for (i, q) in dc[c].iter_mut().enumerate() {
            *q = ((i * 7 + c * 3) % 11) as f32 * 0.00011 - 0.00055;
        }
    }
    let full = Rect::full(w, h);
    let source = linear_window(source.each_ref().map(Vec::as_slice), w, full, None).unwrap();
    let frame = CrossFrame {
        xyb: recon,
        dc,
        dc_width: dw,
        _memory: MemoryBudget::reserve_opt(None, 0).unwrap(),
    };
    let baseline = linear_window(frame.xyb.each_ref().map(Vec::as_slice), w, full, None).unwrap();
    let cv = linear_window(
        frame.xyb.each_ref().map(Vec::as_slice),
        w,
        full,
        Some((&frame.dc, dw)),
    )
    .unwrap();
    let reference = PreparedReference::new(image(region(&source, full)).unwrap()).unwrap();
    let full_ss_base = (100.0
        - reference
            .incremental(image(region(&baseline, full)).unwrap())
            .unwrap()
            .score()) as f32;
    // Independently verify every vetoed trial against full-frame cvvdp 0.1.0
    // (`FrameWorkspace::compare`) so any keep-decision near the 0.0 boundary is
    // anchored directly to published cvvdp 0.1.0 deterministic f64 pooling.
    let cv_full_ref = cvvdp::incremental::IncrementalRef::from_preset(
        active_display_preset(),
        cv_image(&source, full).unwrap(),
    )
    .unwrap();
    let mut cv_full_ws = cvvdp::incremental::FrameWorkspace::new();
    let cv_base_dist = cv_full_ws
        .compare(&cv_full_ref, cv_image(&cv, full).unwrap())
        .unwrap()
        .distortion as f32;
    let mut expected = EXPECTED.into_iter();
    for (raw, pw, ph) in [
        (RAW_STRATEGY_DCT8, 8usize, 8usize),
        (RAW_STRATEGY_DCT128X128, 128, 128),
        (RAW_STRATEGY_DCT64X128, 128, 64),
        (RAW_STRATEGY_DCT128X64, 64, 128),
    ] {
        let size = pw * ph;
        let rect = Rect {
            x0: 8,
            y0: 8,
            x1: 8 + pw,
            y1: 8 + ph,
        };
        for (channel, index, from, to, bits) in [
            (1, size - 1, 0, 1, 0.125f32),
            (0, size / 2 + 3, -2, -1, -0.125),
            (2, size - 3, 1, 0, -2.0),
            (1, size - 1, 0, 1, -1.0),
        ] {
            let state = reference
                .incremental(image(region(&baseline, full)).unwrap())
                .unwrap();
            let primary = CrossRanker {
                metric: CrossSsim2::from_state(state, w, h),
                rate_weight: 0.004,
            };
            let veto_rate_weight = 0.00004f32;
            let veto = ActiveVeto::new_planar(
                region(&source, full),
                region(&cv, full),
                Some(veto_rate_weight),
            )
            .unwrap();
            let orig_owner_xyb: Planes = core::array::from_fn(|c| {
                (8..8 + ph)
                    .flat_map(|y| &frame.xyb[c][y * w + 8..y * w + 8 + pw])
                    .copied()
                    .collect()
            });
            let mut judge = CrossJudge {
                source: &frame,
                metrics: GroupJudge::new(
                    full,
                    ActiveCrossRanker::Native(primary),
                    Some(ActiveGroupVeto::Native(veto)),
                ),
                xyb: orig_owner_xyb.clone(),
                linear: Default::default(),
                corrected: Default::default(),
                correction_row: Default::default(),
                preview: Default::default(),
                capture: None,
                inverse: InverseScratch::default(),
                owner_rect: rect,
                area_budget: false,
                step: None,
                may_have_negative_zero: [true; 3],
            };
            let value = (adjust_quant_bias(to, channel) - adjust_quant_bias(from, channel)) / 128.0;
            let impulse = judge.inverse.impulse_for(raw, (pw, ph), index, value);
            let impulse_l2: f64 = impulse.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let mut roundtrip_coeffs = vec![0.0f32; size];
            VarDctEncoder::apply_dct(impulse, pw, 0, 0, raw, &mut roundtrip_coeffs, false);
            let impulse_vec = impulse.to_vec();
            let cfl = [0.5, 1.0, -0.25];
            judge.apply_cached_impulse(channel, cfl, pw, 1.0);
            judge.render(false);
            let ss = judge
                .metrics
                .delta(region(&judge.linear, rect), bits, None)
                .unwrap();
            // Independently cross-check incremental CrossSsim2 delta against a fresh
            // full-frame fast-ssim2 0.10.0 pyramid evaluation on the exact native-IDCT pixels.
            let mut full_ss_cand = baseline.clone();
            region(&judge.linear, rect).copy_into(&mut full_ss_cand, w);
            let full_ss_after = (100.0
                - reference
                    .incremental(image(region(&full_ss_cand, full)).unwrap())
                    .unwrap()
                    .score()) as f32;
            let full_ss_obj = (full_ss_after - full_ss_base) + 0.004 * bits;
            assert!(
                (ss - full_ss_obj).abs() <= 5e-5,
                "incremental vs full-frame fast-ssim2 0.10.0 drift: inc {ss}, full {full_ss_obj} on ({pw}, {ph}, {channel}, {index}, {from}, {to})"
            );
            judge.apply_cached_impulse(channel, cfl, pw, -1.0);
            let keep = if ss < ACCEPT {
                judge.apply_cached_impulse(channel, cfl, pw, 1.0);
                judge.render(false);
                judge.render(true);
                // Direct full-frame cvvdp 0.1.0 cross-check for every vetoed move.
                let mut full_cv_cand = cv.clone();
                region(&judge.corrected, rect).copy_into(&mut full_cv_cand, w);
                let full_after_dist = cv_full_ws
                    .compare(&cv_full_ref, cv_image(&full_cv_cand, full).unwrap())
                    .unwrap()
                    .distortion as f32;
                let full_cv_obj = full_after_dist - cv_base_dist + veto_rate_weight * bits;
                let keep = judge
                    .metrics
                    .accept_distinct(
                        region(&judge.linear, rect),
                        region(&judge.corrected, rect),
                        bits,
                        None,
                    )
                    .unwrap();
                // Incremental CvvdpVeto decision MUST match full-frame cvvdp 0.1.0!
                assert_eq!(
                    keep,
                    full_cv_obj < 0.0,
                    "incremental vs full-frame cvvdp 0.1.0 decision mismatch (full_obj={full_cv_obj:+.9e}) for ({pw}, {ph}, {channel}, {index}, {from}, {to})"
                );
                judge.apply_cached_impulse(channel, cfl, pw, -1.0);
                if keep {
                    judge.apply_cached_impulse(channel, cfl, pw, 1.0);
                }
                keep
            } else {
                false
            };
            let (ss_bits, vetted, expected_keep) = expected.next().unwrap();
            let case = (pw, ph, channel, index, from, to);
            assert!(
                impulse_l2.is_finite() && impulse_l2 > 0.0,
                "inverse impulse {case:?}"
            );
            // Exact mathematical Kronecker-delta roundtrip through native forward DCT.
            for (k, &coeff) in roundtrip_coeffs.iter().enumerate() {
                let target = if k == index { value } else { 0.0 };
                let err = (coeff - target).abs();
                assert!(
                    err <= 1e-5,
                    "forward-inverse DCT impulse error {err:e} at coeff {k} (target {target}) for {case:?}"
                );
            }
            assert!(ss.is_finite(), "primary score finite {case:?}");
            assert_eq!(
                judge.metrics.veto_trials(),
                (vetted, usize::from(vetted != 0 && !keep)),
                "CVVDP trials {case:?}"
            );
            if !keep {
                // Rollback invariance across every architecture: rejected move restores XYB.
                for c in 0..3 {
                    let max_err = judge.xyb[c]
                        .iter()
                        .zip(&orig_owner_xyb[c])
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err <= 1e-6,
                        "rollback drift {max_err} on {case:?} ch={c}"
                    );
                }
            } else {
                // Committed move applies impulse (with cfl coupling on Y channel).
                for c in 0..3 {
                    let scale = if channel == 1 {
                        cfl[c]
                    } else if channel == c {
                        1.0
                    } else {
                        0.0
                    };
                    let max_err = judge.xyb[c]
                        .iter()
                        .zip(&orig_owner_xyb[c])
                        .zip(&impulse_vec)
                        .map(|((&got, &orig), &d)| (got - (orig + d * scale)).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err <= 1e-5,
                        "commit delta drift {max_err} on {case:?} ch={c}"
                    );
                }
            }
            let ref_ss = f32::from_bits(ss_bits);
            // Cross-check against the historical Stage-2 table (0..100 SSIM2 points):
            // 2e-4 SSIM2 points on 8x8 blocks, and 3e-3 SSIM2 points (0.003% of scale)
            // on 8,192..16,384-pixel 128-class transforms where native apply_idct_for_strategy
            // differs in f32 7-stage butterfly association order from the removed kernel.
            let tol = if size <= 64 { 2e-4 } else { 3e-3 };
            assert!(
                (ss - ref_ss).abs() <= tol,
                "primary score drift: got {ss}, ref {ref_ss} (tol {tol}) on {case:?}"
            );
            assert_eq!(
                ss < ACCEPT,
                ref_ss < ACCEPT,
                "primary gate mismatch on {case:?}"
            );
            assert_eq!(keep, expected_keep, "move decision {case:?}");
        }
    }
    assert!(expected.next().is_none());
}

// Reference behavior, one proposal per fresh metric state:
// (primary objective bits, CVVDP trial count, move decision).
const EXPECTED: [(u32, usize, bool); 16] = [
    (1064103701, 0, false),
    (3132582200, 1, false),
    (3154271855, 1, true),
    (1064028203, 0, false),
    (1090584281, 0, false),
    (1029955766, 0, false),
    (3128731376, 1, false),
    (1090579563, 0, false),
    (1087933515, 0, false),
    (1026659254, 0, false),
    (1000721186, 0, false),
    (1087924077, 0, false),
    (1087969779, 0, false),
    (1020158317, 0, false),
    (1005464354, 0, false),
    (1087960341, 0, false),
];
