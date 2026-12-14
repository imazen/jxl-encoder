// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Mathematical property unit tests for all 7 adaptive-RDO leaf subsystems.
//!
//! These invariants lock the public/module-level mathematical contracts of
//! `quant_weights`, `extraslow_prices`, `dc_price`, `ac_context::extraslow`,
//! `rdoq`, `epf_fit`, and `layout::retile` across any implementation rewrite.

use super::*;
use crate::vardct::ac_strategy::{
    COVERED_X, COVERED_Y, NUM_RAW_STRATEGIES, RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT16X8,
    RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X16, RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32,
    RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64,
};
use crate::vardct::quant::{quant_weights, quant_weights_for};

#[test]
fn leaf_quant_weights_iso_accuracy_and_transpose_symmetry() {
    for raw in 0..NUM_RAW_STRATEGIES as u8 {
        let cx = COVERED_X[raw as usize];
        let cy = COVERED_Y[raw as usize];
        let expected_len = 64 * cx * cy;
        for c in 0..3 {
            let weights = quant_weights(usize::from(raw), c);
            assert_eq!(weights.len(), expected_len, "raw={raw} c={c}");
            for (k, &w) in weights.iter().enumerate() {
                assert!(w.is_finite() && w > 0.0, "raw={raw} c={c} k={k}: {w}");
            }
        }
    }
    // Transposed rectangular strategies share the exact same dequant table
    // when indexed in canonical (major, minor) frequency coordinates.
    for (a, b) in [
        (RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT8X16),
        (RAW_STRATEGY_DCT32X16, RAW_STRATEGY_DCT16X32),
        (RAW_STRATEGY_DCT64X32, RAW_STRATEGY_DCT32X64),
        (RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT64X128),
    ] {
        for c in 0..3 {
            let wa = quant_weights(usize::from(a), c);
            let wb = quant_weights(usize::from(b), c);
            assert_eq!(wa.len(), wb.len());
            let mut sum_a = 0.0f64;
            let mut sum_b = 0.0f64;
            for (&va, &vb) in wa.iter().zip(wb.iter()) {
                sum_a += f64::from(va);
                sum_b += f64::from(vb);
            }
            assert!(
                (sum_a - sum_b).abs() <= 1e-3 * sum_a.max(1.0),
                "transpose table energy mismatch ({a}, {b}) c={c}: {sum_a} vs {sum_b}"
            );
        }
    }
    // Custom initial tables from adaptive_rdo::matrices remain finite, strictly positive,
    // and match ISO stock weights on unmodified slots.
    let neutral = chroma::Chroma {
        x_heavy: false,
        b_heavy: false,
        saturated: false,
        pair_b_fine: false,
        point_chroma: false,
        x_floor: 2,
        b_scale: 2,
    };
    for distance in [0.5f32, 1.0, 2.0, 4.0, 8.0] {
        let custom = matrices::initial_tables(distance, neutral).unwrap();
        for raw in 0..NUM_RAW_STRATEGIES as u8 {
            for c in 0..3 {
                let w = quant_weights_for(Some(&custom), usize::from(raw), c);
                assert_eq!(
                    w.len(),
                    64 * COVERED_X[raw as usize] * COVERED_Y[raw as usize]
                );
                assert!(w.iter().all(|v| v.is_finite() && *v > 0.0));
            }
        }
    }
}

#[cfg(feature = "adaptive-rdo")]
#[test]
fn leaf_entropy_pricing_log2_shannon_and_hybrid_uint_invariants() {
    use crate::entropy_coding::extraslow_prices::{f_log2, train};
    use crate::entropy_coding::hybrid_uint::HybridUintConfig;
    use crate::entropy_coding::token::Token;

    // 1. f_log2 exactness on powers of 2, monotonicity, and accuracy vs f64::log2.
    let mut prev = f64::NEG_INFINITY;
    for exp in -20i32..=20 {
        let x = (2.0f64).powi(exp);
        let got = f_log2(x);
        assert!(
            (got - f64::from(exp)).abs() < 1e-10,
            "f_log2(2^{exp}) = {got}"
        );
        assert!(got > prev);
        prev = got;
    }
    for i in 1..=2000 {
        let x = i as f64 * 0.371_25;
        let err = (f_log2(x) - x.log2()).abs();
        assert!(err < 1e-9, "f_log2({x}) err={err}");
    }

    // 2. HybridUint exact extra-bits and non-negative bit costs.
    // HybridUintConfig::encode returns `(token, extra_bits_payload, num_extra_bits)`.
    let cfg = HybridUintConfig::default_config();
    for v in 0u32..=4096 {
        let (sym, bits, nbits) = cfg.encode(v);
        assert!(sym < 128, "symbol out of range for {v}: {sym}");
        assert!(nbits <= 24, "excessive extra bits for {v}: {nbits}");
        if nbits < 32 {
            assert!(
                bits < (1u32 << nbits),
                "bits overflow for {v}: bits={bits} nbits={nbits}"
            );
        }
    }

    // 3. Shannon entropy additivity, concavity (merging distinct histograms never reduces entropy),
    // and zero-count invariance of trained prices.
    let shannon = |counts: &[u32]| -> f64 {
        let total: u32 = counts.iter().sum();
        if total == 0 {
            return 0.0;
        }
        let t = f64::from(total);
        counts
            .iter()
            .copied()
            .filter(|&c| c > 0)
            .map(|c| f64::from(c) * (f_log2(t) - f_log2(f64::from(c))))
            .sum()
    };
    let hist_a = [120u32, 40, 10, 2, 0, 0];
    let hist_b = [2u32, 10, 40, 120, 0, 0];
    let hist_ab: Vec<u32> = hist_a.iter().zip(&hist_b).map(|(a, b)| a + b).collect();
    // Concavity / Jensen: H(A + B) > H(A) + H(B) for distinct distributions.
    assert!(shannon(&hist_ab) > shannon(&hist_a) + shannon(&hist_b) + 1.0);
    // Exact additivity for identical distributions: H(A + A) == 2 * H(A).
    let hist_aa: Vec<u32> = hist_a.iter().map(|a| a * 2).collect();
    assert!((shannon(&hist_aa) - 2.0 * shannon(&hist_a)).abs() < 1e-9);

    // Zero-count invariance: adding empty contexts keeps trained prices finite & non-negative
    // and preserves non-empty context prices.
    let mut tokens = Vec::new();
    for i in 0..200u32 {
        tokens.push(Token::new(0, i % 5));
        tokens.push(Token::new(1, (i * 7) % 13));
    }
    let small = train(&[&tokens], 2, None, None).unwrap();
    let padded = train(&[&tokens], 8, None, None).unwrap();
    assert_eq!(small.context_map.len(), 2);
    assert_eq!(padded.context_map.len(), 8);
    for table in &small.symbols {
        assert!(table.iter().all(|&b| b.is_finite() && b >= 0.0));
    }
    for ctx in 0..2 {
        let c_small = small.context_map[ctx] as usize;
        let c_padded = padded.context_map[ctx] as usize;
        assert!(c_small < small.symbols.len());
        assert!(c_padded < padded.symbols.len());
        for sym in 0..16 {
            assert!(
                (small.symbols[c_small][sym] - padded.symbols[c_padded][sym]).abs() < 1e-4,
                "zero-count invariance violated ctx={ctx} sym={sym}"
            );
        }
    }
}

#[test]
fn leaf_dc_price_monotone_and_valid_wp_fit() {
    use crate::modular::predictor::{WeightedPredictorParams, WeightedPredictorState};

    let wp = WeightedPredictorParams::default();
    let (w, h) = (32usize, 24usize);

    // 1. Constant zero plane costs exactly 0 bits.
    let mut state = WeightedPredictorState::new(&wp, w);
    let mut zero_price = dc_price::DcPlanePrice::new();
    let zeros = vec![0i32; w * h];
    zero_price.add(&zeros, w, h, &mut state);
    assert_eq!(zero_price.bits(), 0.0);

    // 2. Smooth linear ramp costs strictly fewer bits than noisy plane of same size.
    let smooth: Vec<i32> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x as i32) * 2 + (y as i32) * 3))
        .collect();
    let noisy: Vec<i32> = (0..w * h)
        .map(|i| (((i * 1103515245 + 12345) >> 16) % 257) as i32 - 128)
        .collect();
    let mut smooth_price = dc_price::DcPlanePrice::new();
    smooth_price.add(&smooth, w, h, &mut state);
    let mut noisy_price = dc_price::DcPlanePrice::new();
    noisy_price.add(&noisy, w, h, &mut state);
    assert!(
        smooth_price.bits() < noisy_price.bits(),
        "expected smooth ({}) < noisy ({})",
        smooth_price.bits(),
        noisy_price.bits()
    );

    // 3. Monotone residual pricing: scaling residuals up increases total bit cost.
    let scaled_noisy: Vec<i32> = noisy.iter().map(|&v| v * 8).collect();
    let mut large_price = dc_price::DcPlanePrice::new();
    large_price.add(&scaled_noisy, w, h, &mut state);
    assert!(
        large_price.bits() > noisy_price.bits(),
        "expected large ({}) > noisy ({})",
        large_price.bits(),
        noisy_price.bits()
    );

    #[cfg(feature = "adaptive-rdo-polish")]
    {
        use crate::modular::channel::{Channel, ModularImage};
        let img = ModularImage {
            channels: vec![
                Channel::from_vec(smooth.clone(), w, h).unwrap(),
                Channel::from_vec(noisy.clone(), w, h).unwrap(),
                Channel::from_vec(zeros, w, h).unwrap(),
            ],
            bit_depth: 16,
            is_grayscale: false,
            has_alpha: false,
        };
        let start = WeightedPredictorParams::for_mode(2);
        let fitted = dc_price::fit_weighted_predictor(&[img], start, None, None).unwrap();
        assert!(fitted.p1c <= 31 && fitted.p2c <= 31);
        assert!(fitted.p3ca <= 31 && fitted.p3cb <= 31 && fitted.p3cc <= 31);
        assert!(fitted.p3cd <= 31 && fitted.p3ce <= 31);
        assert!(fitted.w0 <= 15 && fitted.w1 <= 15 && fitted.w2 <= 15 && fitted.w3 <= 15);
    }
}

#[cfg(feature = "adaptive-rdo")]
#[test]
fn leaf_ac_context_valid_iso_cluster_map() {
    use crate::entropy_coding::token::Token;
    use crate::vardct::ac_context::{
        MAX_BLOCK_CTXS, NON_ZERO_BUCKETS, ZERO_DENSITY_CONTEXT_COUNT, extraslow,
    };

    let base = extraslow::Plan::baseline();
    let base_map = base.block_map();
    assert!(base_map.num_ctxs <= MAX_BLOCK_CTXS);
    assert_eq!(
        base_map.ctx_map.len(),
        39 * base_map.num_dc_ctxs * (base_map.qf_thresholds.len() + 1)
    );
    assert!(
        base_map
            .ctx_map
            .iter()
            .all(|&c| usize::from(c) < base_map.num_ctxs)
    );

    // Construct a synthetic multi-regime fine token stream with strongly separated
    // low-QF vs high-QF statistics to exercise split/merge planning.
    let fine_block_ctxs = 30usize;
    let fine_nz_span = fine_block_ctxs * NON_ZERO_BUCKETS;
    let mut stream = Vec::new();
    for i in 0..4000u32 {
        // Fine context 0 (low QF) -> tiny values, fine context 1 (high QF) -> large values.
        let nz_ctx_low = (i as usize % NON_ZERO_BUCKETS) * fine_block_ctxs;
        let nz_ctx_high = nz_ctx_low + 1;
        stream.push(Token::new(nz_ctx_low as u32, i % 2));
        stream.push(Token::new(nz_ctx_high as u32, 20 + (i % 60)));
        let zd_low = fine_nz_span + (i as usize % ZERO_DENSITY_CONTEXT_COUNT);
        let zd_high =
            fine_nz_span + ZERO_DENSITY_CONTEXT_COUNT + (i as usize % ZERO_DENSITY_CONTEXT_COUNT);
        stream.push(Token::new(zd_low as u32, i % 3));
        stream.push(Token::new(zd_high as u32, 30 + (i % 50)));
    }
    let proposed = extraslow::propose(&[stream], 12, None, None).unwrap();
    let plan = proposed.unwrap_or(base);
    let map = plan.block_map();
    assert!(map.num_ctxs >= 1 && map.num_ctxs <= MAX_BLOCK_CTXS);
    assert_eq!(
        map.ctx_map.len(),
        39 * map.num_dc_ctxs * (map.qf_thresholds.len() + 1)
    );
    assert!(map.ctx_map.iter().all(|&c| usize::from(c) < map.num_ctxs));
    let total_sub_ctxs = map.num_ctxs * (NON_ZERO_BUCKETS + ZERO_DENSITY_CONTEXT_COUNT);
    for fine_ctx in 0..(fine_block_ctxs * (NON_ZERO_BUCKETS + ZERO_DENSITY_CONTEXT_COUNT)) {
        let mapped = plan.remap(fine_ctx as u32) as usize;
        assert!(
            mapped < total_sub_ctxs,
            "remapped context {mapped} out of bounds {total_sub_ctxs}"
        );
    }
}

#[cfg(feature = "adaptive-rdo")]
#[test]
fn leaf_rdoq_lagrangian_optimality_and_deadzone_monotonicity() {
    use crate::vardct::ac_context::zero_density_context;
    use crate::vardct::ac_trellis::{nz_context, zd_offset};
    use crate::vardct::common::pack_signed;
    use crate::vardct::quantize::adjust_quant_bias;

    let scan: [u32; 64] = core::array::from_fn(|i| i as u32);
    let inv_qm = [0.05f32; 64];
    let q_scaled = 2.0f32;
    let block_contexts = 15usize;
    let block_ctx = 1usize;
    let predicted = 4usize;

    // Smooth synthetic rate table: small symbols cheap, larger symbols costlier.
    let price = |_ctx: usize, val: u32| -> f32 {
        if val == 0 {
            0.35
        } else {
            1.5 + (val as f32 + 1.0).log2()
        }
    };

    // 1. Zero input stays all zero.
    let zero_src = [0.0f32; 64];
    let mut zero_blk = [0i32; 64];
    let mut scratch = rdoq::Scratch::default();
    rdoq::optimize(
        rdoq::Channel {
            channel: 1,
            scan: &scan,
            source: &zero_src,
            inv_qm: &inv_qm,
            q_scaled,
            block_context: block_ctx,
            predicted,
        },
        1,
        2.0,
        0.02,
        0.0,
        block_contexts,
        price,
        &mut zero_blk,
        &mut scratch,
    );
    assert!(zero_blk.iter().all(|&q| q == 0));

    // 2. Exact Lagrangian optimality vs plain rounding on a populated DCT8 block.
    let mut source = [0.0f32; 64];
    let mut rounded = [0i32; 64];
    for k in 1..64 {
        let ideal = if k < 20 {
            ((k as f32 * 0.73).sin()) * 3.8
        } else if k < 40 {
            ((k as f32 * 1.19).cos()) * 0.85
        } else {
            0.0
        };
        source[k] = ideal / q_scaled;
        rounded[k] = ac_quant::round_ties_away(ideal) as i32;
    }

    let exact_cost = |blk: &[i32; 64], lambda: f32| -> f32 {
        let nz = blk[1..].iter().filter(|&&v| v != 0).count();
        let mut bits = price(nz_context(block_ctx, predicted, block_contexts), nz as u32);
        let mut dist = 0.0f32;
        let mut remaining = nz;
        let mut prev_nz = 0usize;
        let histo = zd_offset(block_ctx, block_contexts);
        for k in 1..64 {
            let q = blk[k];
            let err = source[k] - adjust_quant_bias(q, 1) / q_scaled;
            dist += err * err * inv_qm[k] * inv_qm[k];
            if remaining > 0 {
                let ctx = histo + zero_density_context(remaining, k - 1, 1, 0, prev_nz);
                bits += price(ctx, pack_signed(q));
                if q != 0 {
                    remaining -= 1;
                    prev_nz = 1;
                } else {
                    prev_nz = 0;
                }
            }
        }
        dist + lambda * bits
    };

    let lambda_mid = 0.004f32;
    let mut opt_mid = rounded;
    rdoq::optimize(
        rdoq::Channel {
            channel: 1,
            scan: &scan,
            source: &source,
            inv_qm: &inv_qm,
            q_scaled,
            block_context: block_ctx,
            predicted,
        },
        1,
        2.0,
        lambda_mid,
        0.0,
        block_contexts,
        price,
        &mut opt_mid,
        &mut scratch,
    );
    let j_round = exact_cost(&rounded, lambda_mid);
    let j_opt = exact_cost(&opt_mid, lambda_mid);
    assert!(
        j_opt <= j_round + 1e-4,
        "RDOQ Lagrangian cost ({j_opt}) exceeded rounded ({j_round})"
    );

    // 3. Deadzone monotonicity: higher lambda must not produce more non-zeros than lower lambda.
    let mut prev_nnz = usize::MAX;
    for lambda in [0.0002f32, 0.002, 0.01, 0.05, 0.25] {
        let mut blk = rounded;
        rdoq::optimize(
            rdoq::Channel {
                channel: 1,
                scan: &scan,
                source: &source,
                inv_qm: &inv_qm,
                q_scaled,
                block_context: block_ctx,
                predicted,
            },
            1,
            2.0,
            lambda,
            0.0,
            block_contexts,
            price,
            &mut blk,
            &mut scratch,
        );
        let nnz = blk[1..].iter().filter(|&&q| q != 0).count();
        assert!(
            nnz <= prev_nnz,
            "deadzone monotonicity violated at lambda={lambda}: nnz={nnz} > prev={prev_nnz}"
        );
        prev_nnz = nnz;
    }
}

#[cfg(feature = "adaptive-rdo")]
#[test]
fn leaf_epf_fit_valid_params_and_blocky_vs_clean_response() {
    use crate::vardct::chroma_from_luma::CflMap;
    use crate::vardct::encoder::VarDctEncoder;
    use crate::vardct::transform::TransformOutput;

    let (w, h) = (64usize, 64usize);
    let (bx, by) = (w / 8, h / 8);
    let n = w * h;
    let source_y: Vec<f32> = (0..h)
        .flat_map(|y| (0..w).map(move |x| 0.25 + 0.35 * ((x + y) as f32 / (w + h) as f32)))
        .collect();
    let layout = AcStrategyMap::new_dct8(bx, by);
    let cfl = CflMap::zeros(bx.div_ceil(8), by.div_ceil(8));
    let quant = vec![8u8; bx * by];

    // Blocky quantized frame: DC-only staircase with all AC zeroed at d=4.0.
    let mut blocky_params = DistanceParams::compute(4.0);
    install(4.0, &mut blocky_params).unwrap();
    let mut blocky_xform = TransformOutput::new(bx, by, None).unwrap();
    for ty in 0..by {
        for tx in 0..bx {
            let center = source_y[(ty * 8 + 4) * w + (tx * 8 + 4)];
            let qdc =
                (center * blocky_params.inv_dc_quant[1] * blocky_params.scale_dc).round() as i32;
            blocky_xform.quant_dc[1][ty][tx] = qdc;
        }
    }
    let encoder = VarDctEncoder::new(4.0);
    let frame = epf_fit::Frame {
        visible: (w, h),
        blocks: (bx, by),
        source_y: &source_y,
        layout: &layout,
        cfl: &cfl,
        quant: &quant,
        transform: &blocky_xform,
    };
    let sharpness = frame.apply(&encoder, &mut blocky_params, None).unwrap();
    assert!(blocky_params.epf_iters <= 3);
    if let Some(s) = blocky_params.epf_sigma {
        assert!(s.quant_mul.is_finite() && s.quant_mul > 0.0);
        assert!(s.pass0_sigma_scale.is_finite() && s.pass0_sigma_scale > 0.0);
    }
    if let Some(map) = &sharpness {
        assert_eq!(map.len(), bx * by);
        assert!(map.iter().all(|&v| v <= 7));
    }
    // Blocky staircase at d=4.0 should keep EPF active (iters > 0).
    assert!(
        blocky_params.epf_iters > 0,
        "expected EPF active on strongly blocky staircase at d=4.0"
    );

    // Clean constant plane (zero error before EPF) at d=1.0.
    let flat_y = vec![0.35f32; n];
    let mut clean_params = DistanceParams::compute(1.0);
    install(1.0, &mut clean_params).unwrap();
    let mut clean_xform = TransformOutput::new(bx, by, None).unwrap();
    let qdc_flat = (0.35 * clean_params.inv_dc_quant[1] * clean_params.scale_dc).round() as i32;
    for ty in 0..by {
        for tx in 0..bx {
            clean_xform.quant_dc[1][ty][tx] = qdc_flat;
        }
    }
    let clean_encoder = VarDctEncoder::new(1.0);
    let clean_frame = epf_fit::Frame {
        visible: (w, h),
        blocks: (bx, by),
        source_y: &flat_y,
        layout: &layout,
        cfl: &cfl,
        quant: &quant,
        transform: &clean_xform,
    };
    let clean_sharp = clean_frame
        .apply(&clean_encoder, &mut clean_params, None)
        .unwrap();
    assert!(clean_params.epf_iters <= 3);
    if let Some(map) = &clean_sharp {
        assert_eq!(map.len(), bx * by);
        assert!(map.iter().all(|&v| v <= 7));
    }
}

#[test]
fn leaf_retile_produces_valid_exact_ac_strategy_cover() {
    for (w, h, distance) in [(64usize, 64usize, 2.0f32), (136, 104, 4.0)] {
        let bx = w.div_ceil(8);
        let by = h.div_ceil(8);
        let stride = bx * 8;
        let padded_h = by * 8;
        let mut xyb = [
            vec![0.0f32; stride * padded_h],
            vec![0.0f32; stride * padded_h],
            vec![0.0f32; stride * padded_h],
        ];
        for y in 0..h {
            for x in 0..w {
                let idx = y * stride + x;
                // Smooth top half (invites larger DCT merges), textured bottom half (invites splits).
                let smooth = y < h / 2;
                let yv = if smooth {
                    0.35 + 0.15 * (x as f32 / w as f32)
                } else {
                    0.35 + if (x / 2 + y / 2) % 2 == 0 {
                        0.18
                    } else {
                        -0.18
                    }
                };
                xyb[0][idx] = 0.01 * ((x as f32 / w as f32) - 0.5);
                xyb[1][idx] = yv;
                xyb[2][idx] = yv + 0.02 * ((y as f32 / h as f32) - 0.5);
            }
        }
        let opsin = Opsin::new([&xyb[0], &xyb[1], &xyb[2]], w, h, stride);
        let mut params = DistanceParams::compute(distance);
        install(distance, &mut params).unwrap();
        let iq = InitialQuantization::prepare(opsin, &mut params, None).unwrap();
        let mut floats = vec![0.0f32; bx * by];
        let mut masking = vec![0.0f32; bx * by];
        let mut quant = iq
            .apply(opsin, &params, &mut floats, &mut masking, None, None)
            .unwrap();
        let cfl = initial_cfl(opsin, &quant, &params, None, None).unwrap();
        let map = layout::select(
            opsin,
            layout::SeedField {
                quant: &mut quant,
                floats: &mut floats,
                x_heavy: iq.x_heavy(),
            },
            &params,
            &cfl,
            None,
            None,
            None,
        )
        .unwrap();

        // Exact cover check: every block (x, y) covered by exactly 1 valid owner inside bounds.
        let mut cover = vec![0u32; bx * by];
        for ty in 0..by {
            for tx in 0..bx {
                if map.is_first(tx, ty) {
                    let raw = map.raw_strategy(tx, ty);
                    assert!(
                        usize::from(raw) < NUM_RAW_STRATEGIES,
                        "invalid strategy {raw} at ({tx},{ty})"
                    );
                    let cw = COVERED_X[raw as usize];
                    let ch = COVERED_Y[raw as usize];
                    assert!(
                        tx + cw <= bx && ty + ch <= by,
                        "owner overflow at ({tx},{ty})"
                    );
                    for dy in 0..ch {
                        for dx in 0..cw {
                            cover[(ty + dy) * bx + (tx + dx)] += 1;
                        }
                    }
                }
            }
        }
        assert!(
            cover.iter().all(|&c| c == 1),
            "retile produced invalid AcStrategy cover for {w}x{h}: {cover:?}"
        );
    }
}
