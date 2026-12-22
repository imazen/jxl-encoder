// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Tests for the VarDCT encoder module.

use super::*;
use crate::entropy_coding::token;

#[test]
fn test_common_pack_signed() {
    use common::pack_signed;
    assert_eq!(pack_signed(0), 0);
    assert_eq!(pack_signed(1), 2);
    assert_eq!(pack_signed(-1), 1);
    assert_eq!(pack_signed(127), 254);
    assert_eq!(pack_signed(-128), 255);
}

#[test]
fn test_token_creation() {
    let t = token::Token::new(5, 100);
    assert_eq!(t.context(), 5);
    assert_eq!(t.value, 100);
}

#[test]
fn test_uint_coder() {
    // Test that encoding is deterministic
    let e1 = token::UintCoder::encode(42);
    let e2 = token::UintCoder::encode(42);
    assert_eq!(e1.token, e2.token);
    assert_eq!(e1.nbits, e2.nbits);
    assert_eq!(e1.bits, e2.bits);
}

#[test]
fn test_ac_context_bounds() {
    // Ensure context computations stay within bounds
    for nz in 0..=64 {
        for block_ctx in 0..ac_context::NUM_BLOCK_CTXS {
            let ctx = ac_context::non_zero_context(nz, block_ctx);
            assert!(ctx < ac_context::NON_ZERO_BUCKETS * ac_context::NUM_BLOCK_CTXS);
        }
    }
}

#[test]
fn test_distance_params_reasonable() {
    // Test that distance params are reasonable for common distances
    for &dist in &[0.5, 1.0, 2.0, 4.0, 8.0] {
        let params = frame::DistanceParams::compute(dist);
        assert!(
            params.global_scale > 0,
            "global_scale should be positive for distance {}",
            dist
        );
        assert!(
            params.quant_dc > 0,
            "quant_dc should be positive for distance {}",
            dist
        );
        assert!(
            params.scale > 0.0,
            "scale should be positive for distance {}",
            dist
        );
        assert!(
            params.x_qm_scale >= 2 && params.x_qm_scale <= 6,
            "x_qm_scale out of range for distance {}",
            dist
        );
        assert!(
            params.epf_iters <= 3,
            "epf_iters out of range for distance {}",
            dist
        );
    }
}

#[test]
fn build_distance_params_zen_flat_base_x_qm_scale_vs_libjxl_steps() {
    use crate::api::EncoderMode;
    use crate::effort::EffortProfile;

    let cases: &[(f32, u32)] = &[
        (0.5, 3),
        (1.0, 3),
        (2.5, 3),
        (2.75, 4),
        (3.0, 4),
        (5.5, 4),
        (6.0, 5),
        (9.5, 5),
        (10.0, 6),
        (15.0, 6),
    ];

    for &(dist, libjxl_expected) in cases {
        // Zen default (e5, no chromacity_adjustment): flat base x_qm_scale = 3.
        let mut zen = VarDctEncoder::new(dist);
        zen.profile = EffortProfile::lossy(5, EncoderMode::Reference);
        assert_eq!(
            zen.build_distance_params(3, 2).x_qm_scale,
            3,
            "Zen e5 d={dist} must hold flat base x_qm_scale=3"
        );

        // EncoderStrategy::Libjxl keeps libjxl's [2.5, 5.5, 9.5] ladder.
        let mut libjxl = VarDctEncoder::new(dist);
        libjxl.profile = EffortProfile::lossy(5, EncoderMode::Reference);
        libjxl.libjxl_compat_exact = true;
        assert_eq!(
            libjxl.build_distance_params(0, 0).x_qm_scale,
            libjxl_expected,
            "Libjxl e5 d={dist} must keep [2.5, 5.5, 9.5] step ladder"
        );
    }

    // e7+ pixel-driven chromacity_adjustment still raises x_qm_scale from image stats
    // independently of distance under Zen mode.
    let mut zen_e7 = VarDctEncoder::new(3.5);
    zen_e7.profile = EffortProfile::lossy(7, EncoderMode::Reference);
    assert_eq!(zen_e7.build_distance_params(0, 0).x_qm_scale, 3);
    assert_eq!(zen_e7.build_distance_params(3, 1).x_qm_scale, 5);
    assert_eq!(zen_e7.build_distance_params(3, 1).b_qm_scale, 3);

    // Explicit re-encode `original_distance > distance` still honors source distance.
    let mut reencode = VarDctEncoder::new(1.0);
    reencode.profile = EffortProfile::lossy(5, EncoderMode::Reference);
    reencode.original_distance = Some(6.0);
    assert_eq!(reencode.build_distance_params(0, 0).x_qm_scale, 5);

    // Non-larger `original_distance <= distance` is ignored, keeping Zen flat base 3.
    let mut reencode_noop = VarDctEncoder::new(3.0);
    reencode_noop.profile = EffortProfile::lossy(5, EncoderMode::Reference);
    reencode_noop.original_distance = Some(3.0);
    assert_eq!(reencode_noop.build_distance_params(0, 0).x_qm_scale, 3);
}

#[test]
fn test_static_codes_exist() {
    // Verify DC static codes are properly defined
    assert_eq!(
        static_codes::DC_CONTEXT_MAP.len(),
        static_codes::NUM_DC_CONTEXTS
    );
    assert_eq!(
        static_codes::DC_PREFIX_CODES.len(),
        static_codes::NUM_DC_PREFIX_CODES
    );

    // Verify DC prefix codes have reasonable depths AND form valid prefix
    // codes: Kraft sum over used symbols must not exceed 1 (an over-full
    // code cannot decode), and codes with several used symbols must satisfy
    // it exactly-enough that every used symbol is reachable. A depth-0 entry
    // in a multi-symbol code is a codeless symbol — write_token now errors
    // on those instead of silently emitting zero bits (sweep issue #97).
    for (i, code) in static_codes::DC_PREFIX_CODES.iter().enumerate() {
        let mut kraft_num = 0u64; // in units of 2^-15
        let mut used = 0usize;
        for &depth in &code.depths {
            assert!(depth <= 15, "Huffman depth {} exceeds maximum 15", depth);
            if depth > 0 {
                kraft_num += 1u64 << (15 - depth);
                used += 1;
            }
        }
        assert!(used > 0, "DC prefix code {i} has no used symbols");
        assert!(
            kraft_num <= 1u64 << 15,
            "DC prefix code {i} is over-full (Kraft sum {kraft_num}/32768)"
        );
    }

    // Verify AC static codes are properly defined
    assert_eq!(
        static_codes::AC_CONTEXT_MAP.len(),
        static_codes::NUM_AC_CONTEXTS,
        "AC context map should have {} entries",
        static_codes::NUM_AC_CONTEXTS
    );
    assert_eq!(
        static_codes::AC_PREFIX_CODES.len(),
        static_codes::NUM_AC_PREFIX_CODES
    );

    // Verify AC prefix codes have reasonable depths
    for (i, code) in static_codes::AC_PREFIX_CODES.iter().enumerate() {
        for (j, &depth) in code.depths.iter().enumerate() {
            assert!(
                depth <= 15,
                "AC code {} symbol {} has depth {} > 15",
                i,
                j,
                depth
            );
        }
    }

    // Verify context map values are within bounds
    for (i, &ctx) in static_codes::AC_CONTEXT_MAP.iter().enumerate() {
        assert!(
            (ctx as usize) < static_codes::NUM_AC_PREFIX_CODES,
            "AC context map entry {} maps to prefix code {} but only {} codes exist",
            i,
            ctx,
            static_codes::NUM_AC_PREFIX_CODES
        );
    }
}

#[test]
fn test_encoder_default() {
    let enc = VarDctEncoder::default();
    assert_eq!(enc.distance, 1.0);
}

/// Test that the VarDCT encoder produces a valid JXL signature.
/// Note: Full encoding is not yet implemented - this verifies the skeleton.
#[test]
fn test_tiny_encoder_produces_jxl_signature() {
    let encoder = VarDctEncoder::new(1.0);

    // Create a simple 8x8 gray image (linear RGB)
    let width = 8;
    let height = 8;
    let linear_rgb = vec![0.5f32; width * height * 3];

    let result = encoder.encode(width, height, &linear_rgb, None);
    assert!(
        result.is_ok(),
        "Encoding should not fail: {:?}",
        result.err()
    );

    let bytes = result.unwrap().data;

    // Must have JXL signature
    assert!(bytes.len() >= 2, "Output too short");
    assert_eq!(bytes[0], 0xFF, "Missing JXL signature byte 1");
    assert_eq!(bytes[1], 0x0A, "Missing JXL signature byte 2");

    // Should have reasonable output size (at minimum: sig + header + frame header + sections)
    assert!(bytes.len() > 10, "Output too short: {} bytes", bytes.len());
}

/// Test various image sizes with the tiny encoder skeleton.
#[test]
fn test_tiny_encoder_various_sizes() {
    let encoder = VarDctEncoder::new(1.0);

    for (width, height) in &[(8, 8), (16, 16), (64, 64), (256, 256), (300, 300)] {
        let linear_rgb = vec![0.5f32; width * height * 3];
        let result = encoder.encode(*width, *height, &linear_rgb, None);
        assert!(
            result.is_ok(),
            "Encoding {}x{} failed: {:?}",
            width,
            height,
            result.err()
        );
        let bytes = result.unwrap().data;
        assert_eq!(
            bytes[0..2],
            [0xFF, 0x0A],
            "Missing JXL signature for {}x{}",
            width,
            height
        );
    }
}

/// Sanity round-trip: 16×16 red lossy encode parses and renders via
/// jxl-oxide. Originally a development scratchpad against libjxl-tiny
/// references; the libjxl-tiny ref-comparison branch + "expected
/// during development" dev-noise are gone now that the bitstream is
/// stable. Keeps the encoder + jxl-oxide parse + render in one
/// regression test that runs under the default suite.
#[test]
fn test_tiny_encoder_decode() {
    use std::io::Cursor;

    let encoder = VarDctEncoder::new(1.0);
    let width = 16;
    let height = 16;
    let mut linear_rgb = vec![0.0f32; width * height * 3];
    for i in 0..(width * height) {
        linear_rgb[i * 3] = 1.0;
        linear_rgb[i * 3 + 1] = 0.0;
        linear_rgb[i * 3 + 2] = 0.0;
    }

    let encoded = encoder
        .encode(width, height, &linear_rgb, None)
        .expect("encoding should succeed")
        .data;

    crate::test_helpers::save_test_output("tiny", "test_16x16.jxl", &encoded);

    let img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&encoded))
        .expect("jxl-oxide must parse our 16×16 red lossy output");
    assert_eq!(img.width(), width as u32);
    assert_eq!(img.height(), height as u32);
    let frame = img
        .render_frame(0)
        .expect("jxl-oxide must render our 16×16 red lossy output");
    let fb = frame.image_all_channels();
    assert_eq!(fb.width(), width);
    assert_eq!(fb.height(), height);
}

#[test]
fn test_optimize_codes_roundtrip_small() {
    use std::io::Cursor;

    // Encode a 16x16 red image with both static and dynamic codes
    let width = 16;
    let height = 16;
    let mut linear_rgb = vec![0.0f32; width * height * 3];
    for i in 0..(width * height) {
        linear_rgb[i * 3] = 1.0; // R
    }

    // Static codes (default)
    let mut enc_static = VarDctEncoder::new(1.0);
    enc_static.optimize_codes = false;
    #[cfg(feature = "butteraugli-loop")]
    {
        enc_static.butteraugli_iters = 0; // Disable to compare entropy coding only
    }
    let static_bytes = enc_static
        .encode(width, height, &linear_rgb, None)
        .expect("static encode failed")
        .data;

    // Dynamic codes (two-pass)
    let mut enc_dynamic = VarDctEncoder::new(1.0);
    enc_dynamic.optimize_codes = true;
    #[cfg(feature = "butteraugli-loop")]
    {
        enc_dynamic.butteraugli_iters = 0; // Disable to compare entropy coding only
    }
    let dynamic_bytes = enc_dynamic
        .encode(width, height, &linear_rgb, None)
        .expect("dynamic encode failed")
        .data;

    eprintln!(
        "16x16: static={} bytes, dynamic={} bytes",
        static_bytes.len(),
        dynamic_bytes.len()
    );

    // Both must have valid JXL signature
    assert_eq!(static_bytes[0], 0xFF);
    assert_eq!(static_bytes[1], 0x0A);
    assert_eq!(dynamic_bytes[0], 0xFF);
    assert_eq!(dynamic_bytes[1], 0x0A);

    // Both must decode successfully with jxl-oxide
    let static_img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&static_bytes))
        .expect("static JXL parse failed");
    let static_frame = static_img
        .render_frame(0)
        .expect("static frame decode failed");

    let dynamic_img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&dynamic_bytes))
        .expect("dynamic JXL parse failed");
    let dynamic_frame = dynamic_img
        .render_frame(0)
        .expect("dynamic frame decode failed");

    // Same dimensions
    assert_eq!(static_frame.image_all_channels().width(), width);
    assert_eq!(dynamic_frame.image_all_channels().width(), width);

    // Pixel values should be identical (same quantization, different entropy coding)
    let static_buf = static_frame.image_all_channels();
    let dynamic_buf = dynamic_frame.image_all_channels();
    let s_pixels = static_buf.buf();
    let d_pixels = dynamic_buf.buf();
    assert_eq!(s_pixels.len(), d_pixels.len());
    // Tolerance is slightly wider than strict equality to account for
    // cross-platform FMA precision differences (NEON fma vs x86 mul+add).
    for (i, (&s, &d)) in s_pixels.iter().zip(d_pixels.iter()).enumerate() {
        assert!(
            (s - d).abs() < 5e-6,
            "pixel {} differs: static={}, dynamic={}",
            i,
            s,
            d
        );
    }
}

#[test]
fn test_static_codes_8x8_roundtrip() {
    use std::io::Cursor;

    // 8x8 = one DCT8 block, must use static codes path
    let width = 8;
    let height = 8;
    let mut linear_rgb = vec![0.0f32; width * height * 3];
    for i in 0..(width * height) {
        linear_rgb[i * 3] = 1.0; // R
    }

    let mut enc = VarDctEncoder::new(1.0);
    enc.optimize_codes = false;
    let bytes = enc
        .encode(width, height, &linear_rgb, None)
        .expect("encode failed")
        .data;

    let img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&bytes))
        .expect("parse failed");
    let frame = img.render_frame(0).expect("render failed");
    assert_eq!(frame.image_all_channels().width(), width);
    eprintln!("8x8 static roundtrip OK: {} bytes", bytes.len());
}

#[test]
fn test_optimize_codes_various_sizes() {
    use std::io::Cursor;

    // Test both small and multi-group sizes
    for &(w, h) in &[(8, 8), (16, 16), (200, 200)] {
        let mut linear_rgb = vec![0.0f32; w * h * 3];
        // Simple gradient
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                linear_rgb[idx] = x as f32 / w as f32;
                linear_rgb[idx + 1] = y as f32 / h as f32;
                linear_rgb[idx + 2] = 0.3;
            }
        }

        let mut enc = VarDctEncoder::new(2.0);
        enc.optimize_codes = true;
        let bytes = enc
            .encode(w, h, &linear_rgb, None)
            .unwrap_or_else(|e| panic!("encode {}x{} failed: {:?}", w, h, e))
            .data;

        // Must decode
        let img = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(&bytes))
            .unwrap_or_else(|e| panic!("parse {}x{} failed: {:?}", w, h, e));
        let frame = img
            .render_frame(0)
            .unwrap_or_else(|e| panic!("render {}x{} failed: {:?}", w, h, e));
        let fb = frame.image_all_channels();
        assert_eq!(fb.width(), w);
        assert_eq!(fb.height(), h);

        // Compare with static
        let mut enc_static = VarDctEncoder::new(2.0);
        enc_static.optimize_codes = false;
        let static_bytes = enc_static.encode(w, h, &linear_rgb, None).unwrap().data;

        eprintln!(
            "  {}x{}: static={} bytes, dynamic={} bytes (diff={:+})",
            w,
            h,
            static_bytes.len(),
            bytes.len(),
            bytes.len() as i64 - static_bytes.len() as i64
        );
    }
}

#[test]
fn test_optimize_codes_boundary_256() {
    use std::io::Cursor;

    // 256x256 is the boundary — single group
    let w = 256;
    let h = 256;
    let mut linear_rgb = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            linear_rgb[idx] = (x as f32 / w as f32) * 0.8;
            linear_rgb[idx + 1] = (y as f32 / h as f32) * 0.6;
            linear_rgb[idx + 2] = 0.2;
        }
    }

    let mut enc = VarDctEncoder::new(2.0);
    enc.optimize_codes = true;
    let bytes = enc
        .encode(w, h, &linear_rgb, None)
        .expect("encode failed")
        .data;

    // Must decode
    let img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&bytes))
        .expect("parse failed");
    let frame = img.render_frame(0).expect("render failed");
    assert_eq!(frame.image_all_channels().width(), w);
    assert_eq!(frame.image_all_channels().height(), h);

    // Compare with static
    let mut enc_static = VarDctEncoder::new(2.0);
    enc_static.optimize_codes = false;
    let static_bytes = enc_static.encode(w, h, &linear_rgb, None).unwrap().data;

    eprintln!(
        "  {}x{}: static={} bytes, dynamic={} bytes (diff={:+})",
        w,
        h,
        static_bytes.len(),
        bytes.len(),
        bytes.len() as i64 - static_bytes.len() as i64
    );
}

/// Test noise synthesis encoding: encode with enable_noise=true and verify
/// jxl-oxide can decode the result (full render, not just parse).
#[test]
fn test_noise_synthesis_roundtrip_oxide() {
    use std::io::Cursor;

    // LCG for deterministic noise-like content
    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32) / (u32::MAX as f32 / 2.0)
    }

    // Create a 64x64 noisy image (enough for noise estimation to work)
    let (w, h) = (64, 64);
    let mut linear_rgb = Vec::with_capacity(w * h * 3);
    let mut seed = 42u64;
    for _ in 0..(w * h) {
        let val = 0.2 + lcg(&mut seed) * 0.6;
        linear_rgb.push(val);
        linear_rgb.push(val);
        linear_rgb.push(val);
    }

    // Encode with noise enabled
    let mut encoder = VarDctEncoder::new(2.0);
    encoder.enable_noise = true;
    let bytes = encoder
        .encode(w, h, &linear_rgb, None)
        .expect("encode failed")
        .data;

    // Decode with jxl-oxide (full render)
    let reader = Cursor::new(&bytes);
    let image = jxl_oxide::JxlImage::builder()
        .read(reader)
        .expect("jxl-oxide parse failed");
    let frame = image.render_frame(0).expect("jxl-oxide render failed");
    let fb = frame.image_all_channels();
    assert_eq!(fb.width(), w);
    assert_eq!(fb.height(), h);

    eprintln!(
        "Noise synthesis roundtrip ({}x{}): {} bytes, decoded OK with jxl-oxide",
        w,
        h,
        bytes.len()
    );
}

/// Test noise synthesis with ANS entropy coding (two-pass path).
#[test]
fn test_noise_synthesis_ans_roundtrip() {
    use std::io::Cursor;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32) / (u32::MAX as f32 / 2.0)
    }

    let (w, h) = (64, 64);
    let mut linear_rgb = Vec::with_capacity(w * h * 3);
    let mut seed = 42u64;
    for _ in 0..(w * h) {
        let val = 0.2 + lcg(&mut seed) * 0.6;
        linear_rgb.push(val);
        linear_rgb.push(val);
        linear_rgb.push(val);
    }

    let mut encoder = VarDctEncoder::new(2.0);
    encoder.enable_noise = true;
    encoder.use_ans = true;
    let bytes = encoder
        .encode(w, h, &linear_rgb, None)
        .expect("encode failed")
        .data;

    let reader = Cursor::new(&bytes);
    let image = jxl_oxide::JxlImage::builder()
        .read(reader)
        .expect("jxl-oxide parse failed");
    let frame = image.render_frame(0).expect("jxl-oxide render failed");
    assert_eq!(frame.image_all_channels().width(), w);

    eprintln!(
        "Noise synthesis ANS roundtrip ({}x{}): {} bytes, decoded OK",
        w,
        h,
        bytes.len()
    );
}

/// Test noise synthesis with static Huffman codes (single-pass path).
#[test]
fn test_noise_synthesis_static_huffman_roundtrip() {
    use std::io::Cursor;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32) / (u32::MAX as f32 / 2.0)
    }

    let (w, h) = (64, 64);
    let mut linear_rgb = Vec::with_capacity(w * h * 3);
    let mut seed = 42u64;
    for _ in 0..(w * h) {
        let val = 0.2 + lcg(&mut seed) * 0.6;
        linear_rgb.push(val);
        linear_rgb.push(val);
        linear_rgb.push(val);
    }

    let mut encoder = VarDctEncoder::new(2.0);
    encoder.enable_noise = true;
    encoder.optimize_codes = false; // Static Huffman (single-pass)
    let bytes = encoder
        .encode(w, h, &linear_rgb, None)
        .expect("encode failed")
        .data;

    let reader = Cursor::new(&bytes);
    let image = jxl_oxide::JxlImage::builder()
        .read(reader)
        .expect("jxl-oxide parse failed");
    let frame = image.render_frame(0).expect("jxl-oxide render failed");
    assert_eq!(frame.image_all_channels().width(), w);

    eprintln!(
        "Noise synthesis static Huffman roundtrip ({}x{}): {} bytes, decoded OK",
        w,
        h,
        bytes.len()
    );
}

/// Test that enabling noise on an image where noise estimation returns None
/// (e.g. clean smooth image) still produces a valid file without noise flag.
#[test]
fn test_noise_synthesis_clean_image_no_noise_detected() {
    use std::io::Cursor;

    // Solid color: no noise to detect
    let (w, h) = (64, 64);
    let linear_rgb: Vec<f32> = vec![0.5; w * h * 3];

    let mut encoder = VarDctEncoder::new(2.0);
    encoder.enable_noise = true; // Enabled, but estimation should return None
    let bytes = encoder
        .encode(w, h, &linear_rgb, None)
        .expect("encode failed")
        .data;

    let reader = Cursor::new(&bytes);
    let image = jxl_oxide::JxlImage::builder()
        .read(reader)
        .expect("jxl-oxide parse failed");
    let frame = image.render_frame(0).expect("jxl-oxide render failed");
    assert_eq!(frame.image_all_channels().width(), w);

    eprintln!(
        "Noise synthesis on clean image ({}x{}): {} bytes, decoded OK (noise params: none expected)",
        w,
        h,
        bytes.len()
    );
}

/// Test noise synthesis on a multi-group image (>256x256).
#[test]
fn test_noise_synthesis_multigroup() {
    use std::io::Cursor;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32) / (u32::MAX as f32 / 2.0)
    }

    let (w, h) = (300, 300);
    let mut linear_rgb = Vec::with_capacity(w * h * 3);
    let mut seed = 42u64;
    for _ in 0..(w * h) {
        let val = 0.2 + lcg(&mut seed) * 0.6;
        linear_rgb.push(val);
        linear_rgb.push(val);
        linear_rgb.push(val);
    }

    let mut encoder = VarDctEncoder::new(2.0);
    encoder.enable_noise = true;
    let bytes = encoder
        .encode(w, h, &linear_rgb, None)
        .expect("encode failed")
        .data;

    let reader = Cursor::new(&bytes);
    let image = jxl_oxide::JxlImage::builder()
        .read(reader)
        .expect("jxl-oxide parse failed");
    let frame = image.render_frame(0).expect("jxl-oxide render failed");
    assert_eq!(frame.image_all_channels().width(), w);
    assert_eq!(frame.image_all_channels().height(), h);

    eprintln!(
        "Noise synthesis multigroup ({}x{}): {} bytes, decoded OK",
        w,
        h,
        bytes.len()
    );
}

/// Test that forced IDENTITY strategy produces valid decodable output.
#[test]
fn test_identity_strategy_roundtrip() {
    use super::ac_strategy::RAW_STRATEGY_IDENTITY;
    use std::io::Cursor;

    let mut encoder = VarDctEncoder::new(1.0);
    encoder.force_strategy = Some(RAW_STRATEGY_IDENTITY);

    let w = 64;
    let h = 64;
    let mut pixels = vec![0.0f32; w * h * 3];
    // Checkerboard pattern
    for y in 0..h {
        for x in 0..w {
            let val = if (x / 8 + y / 8) % 2 == 0 { 0.8 } else { 0.2 };
            let idx = (y * w + x) * 3;
            pixels[idx] = val;
            pixels[idx + 1] = val;
            pixels[idx + 2] = val;
        }
    }

    let bytes = encoder
        .encode(w, h, &pixels, None)
        .expect("IDENTITY encode failed")
        .data;
    eprintln!("IDENTITY 64x64: {} bytes", bytes.len());

    let image = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&bytes))
        .expect("jxl-oxide parse failed for IDENTITY");
    let frame = image
        .render_frame(0)
        .expect("jxl-oxide render failed for IDENTITY");
    assert_eq!(frame.image_all_channels().width(), w);
    assert_eq!(frame.image_all_channels().height(), h);
    eprintln!("IDENTITY roundtrip OK");
}

/// Test that forced DCT2X2 strategy produces valid decodable output.
#[test]
fn test_dct2x2_strategy_roundtrip() {
    use super::ac_strategy::RAW_STRATEGY_DCT2X2;
    use std::io::Cursor;

    let mut encoder = VarDctEncoder::new(1.0);
    encoder.force_strategy = Some(RAW_STRATEGY_DCT2X2);

    let w = 64;
    let h = 64;
    let mut pixels = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let val = if (x / 8 + y / 8) % 2 == 0 { 0.8 } else { 0.2 };
            let idx = (y * w + x) * 3;
            pixels[idx] = val;
            pixels[idx + 1] = val;
            pixels[idx + 2] = val;
        }
    }

    let bytes = encoder
        .encode(w, h, &pixels, None)
        .expect("DCT2X2 encode failed")
        .data;
    eprintln!("DCT2X2 64x64: {} bytes", bytes.len());

    let image = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&bytes))
        .expect("jxl-oxide parse failed for DCT2X2");
    let frame = image
        .render_frame(0)
        .expect("jxl-oxide render failed for DCT2X2");
    assert_eq!(frame.image_all_channels().width(), w);
    assert_eq!(frame.image_all_channels().height(), h);
    eprintln!("DCT2X2 roundtrip OK");
}

#[test]
fn test_lz77_rle_roundtrip() {
    use std::io::Cursor;

    // Use a large image with mostly-solid regions to trigger LZ77 RLE.
    // 512x512 at high distance produces many zero-valued AC tokens.
    let w = 512;
    let h = 512;
    let mut linear_rgb = vec![0.0f32; w * h * 3];
    for i in 0..(w * h) {
        linear_rgb[i * 3] = 0.3;
        linear_rgb[i * 3 + 1] = 0.5;
        linear_rgb[i * 3 + 2] = 0.2;
    }
    // Add a small stripe for variation
    for y in 0..h {
        for x in 0..w {
            if y < 4 || x < 4 {
                let idx = (y * w + x) * 3;
                linear_rgb[idx] = 0.9;
                linear_rgb[idx + 1] = 0.1;
                linear_rgb[idx + 2] = 0.05;
            }
        }
    }

    // Encode WITHOUT LZ77 at high distance (more zero AC coefficients = more runs)
    let mut enc_no_lz77 = VarDctEncoder::new(4.0);
    enc_no_lz77.use_ans = true;
    enc_no_lz77.optimize_codes = true;
    enc_no_lz77.enable_lz77 = false;
    let bytes_no_lz77 = enc_no_lz77
        .encode(w, h, &linear_rgb, None)
        .expect("encode without LZ77 failed")
        .data;

    // Encode WITH LZ77 (RLE mode for this test)
    let mut enc_lz77 = VarDctEncoder::new(4.0);
    enc_lz77.use_ans = true;
    enc_lz77.optimize_codes = true;
    enc_lz77.enable_lz77 = true;
    enc_lz77.lz77_method = crate::entropy_coding::lz77::Lz77Method::Rle; // Explicit RLE for roundtrip test
    let bytes_lz77 = enc_lz77
        .encode(w, h, &linear_rgb, None)
        .expect("encode with LZ77 failed")
        .data;

    eprintln!(
        "LZ77 test: no_lz77={} bytes, lz77={} bytes (delta={})",
        bytes_no_lz77.len(),
        bytes_lz77.len(),
        bytes_no_lz77.len() as i64 - bytes_lz77.len() as i64,
    );

    // Decode LZ77-encoded file with jxl-oxide
    let image = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&bytes_lz77))
        .expect("jxl-oxide parse failed for LZ77 encoded file");
    let frame = image
        .render_frame(0)
        .expect("jxl-oxide render failed for LZ77 encoded file");
    assert_eq!(frame.image_all_channels().width(), w);
    assert_eq!(frame.image_all_channels().height(), h);

    // Also decode the non-LZ77 version and verify pixel equality
    // (LZ77 is a lossless token-stream transformation, so decoded pixels must match)
    let image_ref = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&bytes_no_lz77))
        .expect("jxl-oxide parse failed for non-LZ77 reference");
    let frame_ref = image_ref
        .render_frame(0)
        .expect("jxl-oxide render failed for non-LZ77 reference");

    let lz77_buf = frame.image_all_channels();
    let ref_buf = frame_ref.image_all_channels();
    let lz77_pixels = lz77_buf.buf();
    let ref_pixels = ref_buf.buf();
    assert_eq!(lz77_pixels.len(), ref_pixels.len());
    for (i, (&l, &r)) in lz77_pixels.iter().zip(ref_pixels.iter()).enumerate() {
        assert!(
            (l - r).abs() < 1e-6,
            "pixel {} differs: lz77={}, ref={}",
            i,
            l,
            r
        );
    }

    eprintln!("LZ77 RLE roundtrip OK — pixels match non-LZ77 reference");
}

/// Test LZ77 with greedy backward references (hash chain matching).
/// This finds matches at arbitrary distances, not just consecutive identical values.
#[test]
fn test_lz77_backref_roundtrip() {
    use std::io::Cursor;

    // Use an image with repeating patterns that backref can find but RLE cannot.
    // A striped pattern repeats at a regular distance.
    let w = 256;
    let h = 256;
    let mut linear_rgb = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            // Vertical stripes that repeat every 8 pixels
            let stripe = (x / 8) % 4;
            match stripe {
                0 => {
                    linear_rgb[idx] = 0.8;
                    linear_rgb[idx + 1] = 0.2;
                    linear_rgb[idx + 2] = 0.1;
                }
                1 => {
                    linear_rgb[idx] = 0.2;
                    linear_rgb[idx + 1] = 0.7;
                    linear_rgb[idx + 2] = 0.3;
                }
                2 => {
                    linear_rgb[idx] = 0.1;
                    linear_rgb[idx + 1] = 0.3;
                    linear_rgb[idx + 2] = 0.9;
                }
                _ => {
                    linear_rgb[idx] = 0.5;
                    linear_rgb[idx + 1] = 0.5;
                    linear_rgb[idx + 2] = 0.5;
                }
            }
        }
    }

    // Encode WITHOUT LZ77
    let mut enc_no_lz77 = VarDctEncoder::new(3.0);
    enc_no_lz77.use_ans = true;
    enc_no_lz77.optimize_codes = true;
    enc_no_lz77.enable_lz77 = false;
    #[cfg(feature = "butteraugli-loop")]
    {
        enc_no_lz77.butteraugli_iters = 0; // Disable to isolate LZ77 testing
    }
    let bytes_no_lz77 = enc_no_lz77
        .encode(w, h, &linear_rgb, None)
        .expect("encode without LZ77 failed")
        .data;

    // Encode WITH LZ77 greedy backref
    let mut enc_lz77 = VarDctEncoder::new(3.0);
    enc_lz77.use_ans = true;
    enc_lz77.optimize_codes = true;
    enc_lz77.enable_lz77 = true;
    enc_lz77.lz77_method = crate::entropy_coding::lz77::Lz77Method::Greedy;
    #[cfg(feature = "butteraugli-loop")]
    {
        enc_lz77.butteraugli_iters = 0; // Disable to isolate LZ77 testing
    }
    let bytes_lz77 = enc_lz77
        .encode(w, h, &linear_rgb, None)
        .expect("encode with LZ77 backref failed")
        .data;

    eprintln!(
        "LZ77 backref test: no_lz77={} bytes, lz77={} bytes (delta={})",
        bytes_no_lz77.len(),
        bytes_lz77.len(),
        bytes_no_lz77.len() as i64 - bytes_lz77.len() as i64,
    );

    // Save files for debugging
    let tmp_lz77 = std::env::temp_dir().join("lz77_backref.jxl");
    let tmp_no_lz77 = std::env::temp_dir().join("no_lz77.jxl");
    std::fs::write(&tmp_lz77, &bytes_lz77).unwrap();
    std::fs::write(&tmp_no_lz77, &bytes_no_lz77).unwrap();
    eprintln!("Saved {} bytes to {}", bytes_lz77.len(), tmp_lz77.display());
    eprintln!(
        "Saved {} bytes to {}",
        bytes_no_lz77.len(),
        tmp_no_lz77.display()
    );

    // Decode LZ77-encoded file with jxl-oxide
    let image = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&bytes_lz77))
        .expect("jxl-oxide parse failed for LZ77 backref encoded file");
    let frame = image
        .render_frame(0)
        .expect("jxl-oxide render failed for LZ77 backref encoded file");
    assert_eq!(frame.image_all_channels().width(), w);
    assert_eq!(frame.image_all_channels().height(), h);

    // Also decode the non-LZ77 version and verify pixel equality
    let image_ref = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&bytes_no_lz77))
        .expect("jxl-oxide parse failed for non-LZ77 reference");
    let frame_ref = image_ref
        .render_frame(0)
        .expect("jxl-oxide render failed for non-LZ77 reference");

    let lz77_buf = frame.image_all_channels();
    let ref_buf = frame_ref.image_all_channels();
    let lz77_pixels = lz77_buf.buf();
    let ref_pixels = ref_buf.buf();
    assert_eq!(lz77_pixels.len(), ref_pixels.len());
    for (i, (&l, &r)) in lz77_pixels.iter().zip(ref_pixels.iter()).enumerate() {
        assert!(
            (l - r).abs() < 1e-6,
            "pixel {} differs: lz77={}, ref={}",
            i,
            l,
            r
        );
    }

    eprintln!("LZ77 backref roundtrip OK — pixels match non-LZ77 reference");
}

#[test]
fn test_dct32x16_16x32_roundtrip() {
    use std::io::Cursor;

    // Create 64x64 gradient in linear RGB - large enough for 32x32 strategy evaluation
    let width = 64;
    let height = 64;
    let mut linear_rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let r = x as f32 / width as f32;
            let g = y as f32 / height as f32;
            let b = 0.5f32;
            linear_rgb.extend_from_slice(&[r, g, b]);
        }
    }

    // Test at d=3.0 where 32x16/16x32 would be considered
    let mut encoder = VarDctEncoder::new(3.0);
    encoder.use_ans = true;
    encoder.enable_gaborish = false; // Disable gab for simpler testing

    let encoded = encoder
        .encode(width, height, &linear_rgb, None)
        .expect("encode should succeed")
        .data;
    eprintln!(
        "DCT32x16/DCT16x32 test: encoded {} bytes at d=3.0",
        encoded.len()
    );

    // Save for inspection
    crate::test_helpers::save_test_output("tiny", "test_dct32x16_64x64.jxl", &encoded);

    // Verify decode with jxl-oxide
    let cursor = Cursor::new(&encoded);
    let image = jxl_oxide::JxlImage::builder()
        .read(cursor)
        .expect("jxl-oxide parse");
    eprintln!("jxl-oxide: parsed {}x{}", image.width(), image.height());
    assert_eq!(image.width(), width as u32);
    assert_eq!(image.height(), height as u32);

    // Render to get actual pixels - if this succeeds, the bitstream is valid
    let _render = image.render_frame(0).expect("render frame");
    eprintln!("Rendered frame successfully!");
}

#[test]
fn test_dct32x8_8x32_forced_dual_decode() {
    use super::ac_strategy::{RAW_STRATEGY_DCT8X32, RAW_STRATEGY_DCT32X8};
    use std::io::Cursor;

    let width = 64usize;
    let height = 64usize;
    let mut linear_rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let fx = x as f32 / width as f32;
            let fy = y as f32 / height as f32;
            let r = (0.5 + 0.35 * (fx * 6.0).sin() * (fy * 4.0).cos()).clamp(0.0, 1.0);
            let g = (0.5 + 0.30 * (fx * 3.0 + fy * 5.0).cos()).clamp(0.0, 1.0);
            let b = (0.5 + 0.25 * (fy * 8.0).sin()).clamp(0.0, 1.0);
            linear_rgb.extend_from_slice(&[r, g, b]);
        }
    }

    for &(raw_strat, label) in &[
        (RAW_STRATEGY_DCT32X8, "DCT32X8"),
        (RAW_STRATEGY_DCT8X32, "DCT8X32"),
    ] {
        let mut encoder = VarDctEncoder::new(1.0);
        encoder.use_ans = true;
        encoder.enable_gaborish = false;
        encoder.force_strategy = Some(raw_strat);
        let encoded = encoder
            .encode(width, height, &linear_rgb, None)
            .expect("forced encode")
            .data;

        // Decode with jxl-oxide
        let mut img = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(&encoded))
            .expect("jxl-oxide parse");
        img.request_color_encoding(jxl_oxide::EnumColourEncoding::srgb(
            jxl_oxide::RenderingIntent::Relative,
        ));
        let frame = img.render_frame(0).expect("jxl-oxide render");
        let mut stream = frame.stream();
        let ch = stream.channels() as usize;
        let mut fbuf = vec![0.0f32; width * height * ch];
        let _ = stream.write_to_buffer(&mut fbuf);
        let mut ox_u8 = Vec::with_capacity(width * height * 3);
        for px in fbuf.chunks_exact(ch) {
            for &c in &px[..3] {
                ox_u8.push((c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
        }

        // Decode with zenjxl-decoder
        let zdec = zenjxl_decoder::decode(&encoded).expect("zenjxl-decoder");
        assert_eq!((zdec.width, zdec.height), (width, height));
        let mut z_u8 = Vec::with_capacity(width * height * 3);
        for px in zdec.data.chunks_exact(zdec.channels) {
            z_u8.extend_from_slice(&px[..3]);
        }

        let max_dec_diff = ox_u8
            .iter()
            .zip(&z_u8)
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_dec_diff <= 1,
            "{label}: jxl-oxide vs zenjxl-decoder max_diff={max_dec_diff}"
        );

        // Verify reconstructed image matches source cleanly (catches any transpose/LLF sign bug!)
        let mut mse = 0.0f64;
        for (i, &lin) in linear_rgb.iter().enumerate() {
            let srgb = if lin <= 0.003_130_8 {
                12.92 * lin
            } else {
                1.055 * lin.powf(1.0 / 2.4) - 0.055
            };
            let ref_u8 = (srgb.clamp(0.0, 1.0) * 255.0 + 0.5) as f64;
            let err = z_u8[i] as f64 - ref_u8;
            mse += err * err;
        }
        let rmse = (mse / linear_rgb.len() as f64).sqrt();
        eprintln!(
            "{label}: {} bytes, max_dec_diff={max_dec_diff}, rmse={rmse:.2}/255",
            encoded.len()
        );
        assert!(
            rmse < 5.0,
            "{label}: reconstructed RMSE={rmse:.2} too high (transpose/LLF bug!)"
        );
    }
}

#[test]
fn test_afv_strategy_roundtrip() {
    use super::ac_strategy::RAW_STRATEGY_AFV0;
    use std::io::Cursor;

    // Create 32x32 mixed content image - AFV is designed for corner blocks with mixed frequencies
    let width = 32;
    let height = 32;
    let mut linear_rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            // Create mixed content: smooth gradient in one quadrant, checkerboard in another
            let (r, g, b) = if x < width / 2 && y < height / 2 {
                // Top-left: smooth gradient
                (x as f32 / width as f32, y as f32 / height as f32, 0.3)
            } else if x >= width / 2 && y >= height / 2 {
                // Bottom-right: checkerboard (high frequency)
                let check = ((x + y) % 2) as f32;
                (check * 0.8, check * 0.8, check * 0.8)
            } else {
                // Other quadrants: mid-gray
                (0.5, 0.5, 0.5)
            };
            linear_rgb.extend_from_slice(&[r, g, b]);
        }
    }

    // Test all 4 AFV variants
    for afv_kind in 0..4 {
        let raw_strategy = RAW_STRATEGY_AFV0 + afv_kind;
        eprintln!(
            "\n=== Testing AFV{} (raw_strategy={}) ===",
            afv_kind, raw_strategy
        );

        let mut encoder = VarDctEncoder::new(1.0);
        encoder.use_ans = true;
        encoder.enable_gaborish = false;
        encoder.force_strategy = Some(raw_strategy);

        let encoded = encoder
            .encode(width, height, &linear_rgb, None)
            .expect("encode should succeed")
            .data;
        eprintln!("AFV{}: encoded {} bytes at d=1.0", afv_kind, encoded.len());

        // Save for inspection
        crate::test_helpers::save_test_output(
            "tiny",
            &format!("test_afv{afv_kind}_32x32.jxl"),
            &encoded,
        );

        // Verify decode with jxl-oxide
        let cursor = Cursor::new(&encoded);
        let image = jxl_oxide::JxlImage::builder()
            .read(cursor)
            .expect("jxl-oxide parse");
        eprintln!("jxl-oxide: parsed {}x{}", image.width(), image.height());
        assert_eq!(image.width(), width as u32);
        assert_eq!(image.height(), height as u32);

        // Render to get actual pixels - if this succeeds, the bitstream is valid
        let _render = image.render_frame(0).expect("render frame");
        eprintln!("AFV{}: Rendered frame successfully!", afv_kind);
    }
}

/// Test DCT64x64 forced strategy on a smooth gradient.
/// DCT64x64 covers 8×8 blocks (64×64 pixels). Use a 128×128 image
/// to exercise multi-block handling.
#[test]
fn test_dct64x64_forced_decode() {
    use super::ac_strategy::RAW_STRATEGY_DCT64X64;
    use std::io::Cursor;

    let w = 128;
    let h = 128;
    let mut linear_rgb = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let gx = x as f32 / w as f32;
            let gy = y as f32 / h as f32;
            linear_rgb[idx] = gx * 0.8;
            linear_rgb[idx + 1] = gy * 0.7;
            linear_rgb[idx + 2] = (gx + gy) * 0.3;
        }
    }

    let mut encoder = VarDctEncoder::new(3.0);
    encoder.use_ans = true;
    encoder.enable_gaborish = false;
    encoder.force_strategy = Some(RAW_STRATEGY_DCT64X64);

    let encoded = encoder
        .encode(w, h, &linear_rgb, None)
        .expect("encode DCT64x64")
        .data;
    eprintln!("DCT64x64 forced: {} bytes ({}x{})", encoded.len(), w, h);

    // Save for external inspection
    crate::test_helpers::save_test_output("tiny", "test_dct64x64_128x128.jxl", &encoded);

    // Decode with jxl-oxide
    let image = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&encoded))
        .expect("jxl-oxide parse DCT64x64");
    let render = image.render_frame(0).expect("jxl-oxide render DCT64x64");
    assert_eq!(render.image_all_channels().width(), w);
    assert_eq!(render.image_all_channels().height(), h);
    eprintln!("DCT64x64: jxl-oxide decode OK");

    // Decode with djxl
    let tmp = std::env::temp_dir().join("test_dct64x64.jxl");
    let tmp_ppm = std::env::temp_dir().join("test_dct64x64.png");
    std::fs::write(&tmp, &encoded).unwrap();
    let djxl_status = std::process::Command::new(crate::test_helpers::djxl_path())
        .arg(&tmp)
        .arg(&tmp_ppm)
        .output();
    match djxl_status {
        Ok(output) if output.status.success() => {
            eprintln!("DCT64x64: djxl decode OK");
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if stderr.contains("cannot open shared object")
                || stderr.contains("No such file or directory")
            {
                eprintln!("djxl missing shared libs (skipping)");
            } else {
                panic!("djxl failed: {}", stderr);
            }
        }
        Err(e) => eprintln!("djxl not available: {} (skipping)", e),
    }
}

/// Test DCT64x32 forced strategy.
#[test]
fn test_dct64x32_forced_decode() {
    use super::ac_strategy::RAW_STRATEGY_DCT64X32;
    use std::io::Cursor;

    let w = 128;
    let h = 128;
    let mut linear_rgb = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let gx = x as f32 / w as f32;
            let gy = y as f32 / h as f32;
            linear_rgb[idx] = gx * 0.6;
            linear_rgb[idx + 1] = gy * 0.8;
            linear_rgb[idx + 2] = 0.3;
        }
    }

    let mut encoder = VarDctEncoder::new(3.0);
    encoder.use_ans = true;
    encoder.enable_gaborish = false;
    encoder.force_strategy = Some(RAW_STRATEGY_DCT64X32);

    let encoded = encoder
        .encode(w, h, &linear_rgb, None)
        .expect("encode DCT64x32")
        .data;
    eprintln!("DCT64x32 forced: {} bytes ({}x{})", encoded.len(), w, h);

    let tmp_jxl = std::env::temp_dir().join("test_dct64x32.jxl");
    let _ = std::fs::write(&tmp_jxl, &encoded);

    // Decode with jxl-oxide
    let image = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&encoded))
        .expect("jxl-oxide parse DCT64x32");
    let render = image.render_frame(0).expect("jxl-oxide render DCT64x32");
    assert_eq!(render.image_all_channels().width(), w);
    assert_eq!(render.image_all_channels().height(), h);
    eprintln!("DCT64x32: jxl-oxide decode OK");

    // Decode with djxl
    let tmp_ppm = std::env::temp_dir().join("test_dct64x32.png");
    let djxl_status = std::process::Command::new(crate::test_helpers::djxl_path())
        .arg(&tmp_jxl)
        .arg(&tmp_ppm)
        .output();
    match djxl_status {
        Ok(output) if output.status.success() => {
            eprintln!("DCT64x32: djxl decode OK");
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if stderr.contains("cannot open shared object")
                || stderr.contains("No such file or directory")
            {
                eprintln!("djxl missing shared libs (skipping)");
            } else {
                panic!("djxl failed: {}", stderr);
            }
        }
        Err(e) => eprintln!("djxl not available: {} (skipping)", e),
    }
}

/// Test DCT32x64 forced strategy.
#[test]
fn test_dct32x64_forced_decode() {
    use super::ac_strategy::RAW_STRATEGY_DCT32X64;
    use std::io::Cursor;

    let w = 128;
    let h = 128;
    let mut linear_rgb = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let gx = x as f32 / w as f32;
            let gy = y as f32 / h as f32;
            linear_rgb[idx] = 0.4;
            linear_rgb[idx + 1] = gx * 0.5 + gy * 0.3;
            linear_rgb[idx + 2] = gy * 0.7;
        }
    }

    let mut encoder = VarDctEncoder::new(3.0);
    encoder.use_ans = true;
    encoder.enable_gaborish = false;
    encoder.force_strategy = Some(RAW_STRATEGY_DCT32X64);

    let encoded = encoder
        .encode(w, h, &linear_rgb, None)
        .expect("encode DCT32x64")
        .data;
    eprintln!("DCT32x64 forced: {} bytes ({}x{})", encoded.len(), w, h);

    let tmp_jxl = std::env::temp_dir().join("test_dct32x64.jxl");
    let _ = std::fs::write(&tmp_jxl, &encoded);

    // Decode with jxl-oxide
    let image = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&encoded))
        .expect("jxl-oxide parse DCT32x64");
    let render = image.render_frame(0).expect("jxl-oxide render DCT32x64");
    assert_eq!(render.image_all_channels().width(), w);
    assert_eq!(render.image_all_channels().height(), h);
    eprintln!("DCT32x64: jxl-oxide decode OK");

    // Decode with djxl
    let tmp_ppm = std::env::temp_dir().join("test_dct32x64.png");
    let djxl_status = std::process::Command::new(crate::test_helpers::djxl_path())
        .arg(&tmp_jxl)
        .arg(&tmp_ppm)
        .output();
    match djxl_status {
        Ok(output) if output.status.success() => {
            eprintln!("DCT32x64: djxl decode OK");
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if stderr.contains("cannot open shared object")
                || stderr.contains("No such file or directory")
            {
                eprintln!("djxl missing shared libs (skipping)");
            } else {
                panic!("djxl failed: {}", stderr);
            }
        }
        Err(e) => eprintln!("djxl not available: {} (skipping)", e),
    }
}

/// Test DCT64x64 forced on 256x256 (4 tiles of DCT64).
#[test]
fn test_dct64x64_forced_256x256() {
    use super::ac_strategy::RAW_STRATEGY_DCT64X64;
    use std::io::Cursor;

    let w = 256;
    let h = 256;
    let mut linear_rgb = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            linear_rgb[idx] = x as f32 / w as f32 * 0.7;
            linear_rgb[idx + 1] = y as f32 / h as f32 * 0.6;
            linear_rgb[idx + 2] = 0.3;
        }
    }

    let mut encoder = VarDctEncoder::new(3.0);
    encoder.use_ans = true;
    encoder.enable_gaborish = false;
    encoder.force_strategy = Some(RAW_STRATEGY_DCT64X64);

    let encoded = encoder
        .encode(w, h, &linear_rgb, None)
        .expect("encode DCT64x64 256x256")
        .data;
    eprintln!("DCT64x64 256x256: {} bytes", encoded.len());

    // Decode with jxl-oxide
    let image = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&encoded))
        .expect("jxl-oxide parse DCT64x64 256x256");
    let render = image
        .render_frame(0)
        .expect("jxl-oxide render DCT64x64 256x256");
    assert_eq!(render.image_all_channels().width(), w);
    assert_eq!(render.image_all_channels().height(), h);
    eprintln!("DCT64x64 256x256: jxl-oxide decode OK");

    // Decode with djxl
    let tmp_jxl = std::env::temp_dir().join("test_dct64x64_256.jxl");
    let tmp_png = std::env::temp_dir().join("test_dct64x64_256.png");
    std::fs::write(&tmp_jxl, &encoded).unwrap();
    let djxl_status = std::process::Command::new(crate::test_helpers::djxl_path())
        .arg(&tmp_jxl)
        .arg(&tmp_png)
        .output();
    match djxl_status {
        Ok(output) if output.status.success() => {
            eprintln!("DCT64x64 256x256: djxl decode OK");
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if stderr.contains("cannot open shared object")
                || stderr.contains("No such file or directory")
            {
                eprintln!("djxl missing shared libs (skipping)");
            } else {
                panic!("djxl failed: {}", stderr);
            }
        }
        Err(e) => eprintln!("djxl not available: {} (skipping)", e),
    }
}

#[test]
fn test_lossy_alpha_single_group_roundtrip() {
    use std::io::Cursor;

    let width = 64;
    let height = 64;
    let mut linear_rgb = vec![0.0f32; width * height * 3];
    let mut alpha = vec![0u8; width * height];

    // Create a gradient image with varying alpha
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 3;
            linear_rgb[idx] = x as f32 / width as f32;
            linear_rgb[idx + 1] = y as f32 / height as f32;
            linear_rgb[idx + 2] = 0.3;
            // Varying alpha: top row opaque, bottom row transparent
            alpha[y * width + x] = (255.0 * (1.0 - y as f32 / height as f32)) as u8;
        }
    }

    let mut enc = super::encoder::VarDctEncoder::new(2.0);
    enc.enable_gaborish = false;
    let bytes = enc
        .encode(width, height, &linear_rgb, Some(&alpha))
        .expect("encode failed")
        .data;

    eprintln!("Lossy+alpha 64x64: {} bytes", bytes.len());

    // Decode with jxl-oxide
    let mut img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&bytes))
        .expect("jxl-oxide parse failed");

    // Request linear output for correct color space
    img.request_color_encoding(jxl_oxide::EnumColourEncoding::srgb_linear(
        jxl_oxide::RenderingIntent::Relative,
    ));

    let render = img.render_frame(0).expect("jxl-oxide render failed");

    // Verify dimensions
    assert_eq!(render.image_all_channels().width(), width);
    assert_eq!(render.image_all_channels().height(), height);

    // Verify extra channels exist
    let (ec_info, _ec_buffers) = render.extra_channels();
    assert!(
        !ec_info.is_empty(),
        "Expected extra channels (alpha) but found none"
    );
    assert!(ec_info[0].is_alpha(), "First extra channel should be alpha");

    // Use image_planar to get per-channel data (channels 0-2 = RGB, channel 3 = alpha)
    let planar = render.image_planar();
    // RGB = 3 channels + alpha = 1 extra channel
    assert!(
        planar.len() >= 4,
        "Expected at least 4 channels (RGB+A), got {}",
        planar.len()
    );
    let alpha_fb = &planar[3];
    let alpha_data_decoded: Vec<f32> = alpha_fb.buf().to_vec();
    assert_eq!(alpha_data_decoded.len(), width * height);

    // Top-left should be ~1.0 (opaque), bottom-left should be ~0.0 (transparent)
    let top_left_alpha = alpha_data_decoded[0];
    let bottom_left_alpha = alpha_data_decoded[(height - 1) * width];
    eprintln!(
        "Alpha check: top_left={:.3}, bottom_left={:.3}",
        top_left_alpha, bottom_left_alpha
    );
    assert!(
        top_left_alpha > 0.9,
        "Top-left alpha should be ~1.0, got {}",
        top_left_alpha
    );
    assert!(
        bottom_left_alpha < 0.1,
        "Bottom-left alpha should be ~0.0, got {}",
        bottom_left_alpha
    );

    eprintln!("Lossy+alpha 64x64 roundtrip OK");
}

/// Multi-decoder oracle verification for clean-room DCT128X128, DCT128X64, and DCT64X128:
/// encodes both exact-group (256x256) and multi-group mixed-remainder (320x288) asymmetric
/// patterns under default quant tables, custom Mode-6 dequant slots 13/14, and SSIM2 adjoint
/// optimization, and verifies exact pixel agreement across jxl-oxide, zenjxl-decoder, and djxl.
#[test]
fn test_dct128_forced_three_decoder_parity() {
    use super::ac_strategy::{
        RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT128X128,
    };
    use std::io::Cursor;

    fn make_asymmetric_rgb(w: usize, h: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let xf = x as f32 / w as f32;
                let yf = y as f32 / h as f32;
                // Distinct asymmetric R/G/B profiles so any X/Y transpose or LLF flip explodes RMSE.
                let r = (0.12
                    + 0.55 * xf
                    + 0.14 * (xf * 13.0 + yf * 3.0).sin()
                    + 0.06 * ((x as f32 * 0.17).cos()))
                .clamp(0.02, 0.95);
                let g = (0.15
                    + 0.50 * yf
                    + 0.14 * (yf * 11.0 - xf * 5.0).cos()
                    + 0.06 * ((y as f32 * 0.21).sin()))
                .clamp(0.02, 0.95);
                let b = (0.18
                    + 0.35 * (0.7 * xf + 0.3 * (1.0 - yf))
                    + 0.15 * ((xf * 7.0 + yf * 17.0).sin()))
                .clamp(0.02, 0.95);
                let idx = (y * w + x) * 3;
                out[idx] = r;
                out[idx + 1] = g;
                out[idx + 2] = b;
            }
        }
        out
    }

    fn parse_ppm_p6(bytes: &[u8], w: usize, h: usize) -> Vec<u8> {
        // Parse minimal binary PPM header: "P6\n<w> <h>\n255\n" (skipping any # comments).
        let mut i = 0usize;
        let mut tokens = Vec::new();
        while tokens.len() < 4 && i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'#' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            tokens.push(std::str::from_utf8(&bytes[start..i]).unwrap());
        }
        assert_eq!(tokens[0], "P6");
        assert_eq!(tokens[1].parse::<usize>().unwrap(), w);
        assert_eq!(tokens[2].parse::<usize>().unwrap(), h);
        assert_eq!(tokens[3], "255");
        // Skip single whitespace byte after maxval.
        let data_start = i + 1;
        assert_eq!(bytes.len() - data_start, w * h * 3);
        bytes[data_start..].to_vec()
    }

    let djxl_bin = std::env::var("DJXL_PATH")
        .ok()
        .filter(|p| std::path::Path::new(p).exists())
        .unwrap_or_else(crate::test_helpers::djxl_path);
    assert!(
        std::path::Path::new(&djxl_bin).exists(),
        "djxl oracle binary missing at {djxl_bin}"
    );

    let cases: &[(&str, u8, usize, usize, bool)] = &[
        (
            "DCT128x128_256x256_default",
            RAW_STRATEGY_DCT128X128,
            256,
            256,
            false,
        ),
        (
            "DCT128x64_256x256_default",
            RAW_STRATEGY_DCT128X64,
            256,
            256,
            false,
        ),
        (
            "DCT64x128_256x256_default",
            RAW_STRATEGY_DCT64X128,
            256,
            256,
            false,
        ),
        (
            "DCT128x128_320x288_multigroup",
            RAW_STRATEGY_DCT128X128,
            320,
            288,
            false,
        ),
        (
            "DCT128x64_320x288_multigroup",
            RAW_STRATEGY_DCT128X64,
            320,
            288,
            false,
        ),
        (
            "DCT64x128_320x288_multigroup",
            RAW_STRATEGY_DCT64X128,
            320,
            288,
            false,
        ),
        (
            "DCT128x128_256x256_mode6_adj",
            RAW_STRATEGY_DCT128X128,
            256,
            256,
            true,
        ),
        (
            "DCT128x64_256x256_mode6_adj",
            RAW_STRATEGY_DCT128X64,
            256,
            256,
            true,
        ),
        (
            "DCT64x128_256x256_mode6_adj",
            RAW_STRATEGY_DCT64X128,
            256,
            256,
            true,
        ),
    ];

    for &(label, raw_strat, width, height, mode6_and_adj) in cases {
        let linear_rgb = make_asymmetric_rgb(width, height);
        let mut encoder = VarDctEncoder::new(2.0);
        encoder.use_ans = true;
        encoder.enable_gaborish = true;
        encoder.force_strategy = Some(raw_strat);

        let encoded = if mode6_and_adj {
            let knobs = crate::vardct::tuning_policy::Ssim2TuneKnobs {
                use_knot_dequant: true,
                mat_skip_dct64: false,
                knot_y: [0.4, -0.3, 0.0, 0.0, 0.4],
                knot_x: [0.3, 0.0, 0.0],
                knot_b: [0.0, 0.3, 0.0],
                adj_iters: 4,
                adj_dc: true,
                adj_color_mode: 2,
                adj_lambda_mul: 1.5,
                adj_kappa: 1.0,
                adj_max_step: 1,
                ..Default::default()
            };
            let _knobs = crate::vardct::tuning_policy::Ssim2KnobsTestGuard::replace(knobs);
            encoder.effort = 12;
            encoder.lossy_tuning = crate::api::LossyTuning::Ssim2;
            encoder
                .encode(width, height, &linear_rgb, None)
                .expect("mode6+adj DCT128 encode")
                .data
        } else {
            encoder
                .encode(width, height, &linear_rgb, None)
                .expect("default DCT128 encode")
                .data
        };

        // 1. Decode with jxl-oxide
        let mut img = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(&encoded))
            .unwrap_or_else(|e| panic!("{label}: jxl-oxide parse failed: {e}"));
        img.request_color_encoding(jxl_oxide::EnumColourEncoding::srgb(
            jxl_oxide::RenderingIntent::Relative,
        ));
        let frame = img
            .render_frame(0)
            .unwrap_or_else(|e| panic!("{label}: jxl-oxide render failed: {e}"));
        let mut stream = frame.stream();
        let ch = stream.channels() as usize;
        let mut fbuf = vec![0.0f32; width * height * ch];
        let _ = stream.write_to_buffer(&mut fbuf);
        let mut ox_u8 = Vec::with_capacity(width * height * 3);
        for px in fbuf.chunks_exact(ch) {
            for &c in &px[..3] {
                assert!(c.is_finite(), "{label}: non-finite pixel in jxl-oxide");
                ox_u8.push((c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
        }

        // 2. Decode with zenjxl-decoder
        let zdec = zenjxl_decoder::decode(&encoded)
            .unwrap_or_else(|e| panic!("{label}: zenjxl-decoder failed: {e:?}"));
        assert_eq!((zdec.width, zdec.height), (width, height));
        let mut z_u8 = Vec::with_capacity(width * height * 3);
        for px in zdec.data.chunks_exact(zdec.channels) {
            z_u8.extend_from_slice(&px[..3]);
        }

        // 3. Decode with libjxl reference djxl
        let tmp_jxl = std::env::temp_dir().join(format!("dct128_oracle_{label}.jxl"));
        let tmp_ppm = std::env::temp_dir().join(format!("dct128_oracle_{label}.ppm"));
        std::fs::write(&tmp_jxl, &encoded).unwrap();
        let djxl_out = std::process::Command::new(&djxl_bin)
            .arg(&tmp_jxl)
            .arg(&tmp_ppm)
            .arg("--num_threads=1")
            .output()
            .unwrap_or_else(|e| panic!("{label}: failed to spawn djxl: {e}"));
        assert!(
            djxl_out.status.success(),
            "{label}: djxl failed: {}",
            String::from_utf8_lossy(&djxl_out.stderr)
        );
        let djxl_u8 = parse_ppm_p6(&std::fs::read(&tmp_ppm).unwrap(), width, height);
        let _ = std::fs::remove_file(&tmp_jxl);
        let _ = std::fs::remove_file(&tmp_ppm);

        let diff_ox_z = ox_u8
            .iter()
            .zip(&z_u8)
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        let diff_ox_djxl = ox_u8
            .iter()
            .zip(&djxl_u8)
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        let diff_z_djxl = z_u8
            .iter()
            .zip(&djxl_u8)
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);

        let mut mse = 0.0f64;
        for (i, &lin) in linear_rgb.iter().enumerate() {
            let srgb = if lin <= 0.003_130_8 {
                12.92 * lin
            } else {
                1.055 * lin.powf(1.0 / 2.4) - 0.055
            };
            let ref_u8 = (srgb.clamp(0.0, 1.0) * 255.0 + 0.5) as f64;
            let err = djxl_u8[i] as f64 - ref_u8;
            mse += err * err;
        }
        let rmse = (mse / linear_rgb.len() as f64).sqrt();
        eprintln!(
            "{label}: {} bytes | ox-z={diff_ox_z} ox-djxl={diff_ox_djxl} z-djxl={diff_z_djxl} | djxl_rmse={rmse:.2}/255",
            encoded.len()
        );
        assert!(
            diff_ox_z <= 1 && diff_ox_djxl <= 2 && diff_z_djxl <= 2,
            "{label}: decoder disagreement ox-z={diff_ox_z} ox-djxl={diff_ox_djxl} z-djxl={diff_z_djxl}"
        );
        assert!(
            rmse < 5.0,
            "{label}: reconstructed RMSE={rmse:.2}/255 too high (check LLF/transpose/quant matrix!)"
        );
    }
}

#[test]
fn test_ac_strategy_crop_local_and_dct128_entropy_scratch() {
    use super::ac_strategy::{
        AcStrategyMap, COVERED_X, COVERED_Y, EntropyEstScratch, RAW_STRATEGY_DCT32X64,
        RAW_STRATEGY_DCT64X32, RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64,
        RAW_STRATEGY_DCT128X128, estimate_entropy_full,
    };

    // Crop-local map of 40x40 blocks (8-aligned, NOT 32-aligned): placing a DCT128* or
    // DCT64* at bx=24 crosses local % 32 (24 + 16 = 40 > 32), which `set()` rejects as
    // `crosses_group`, while `set_crop_local()` must accept it (within map bounds) and
    // still reject out-of-bounds placements.
    let mut map = AcStrategyMap::new_dct8(40, 40);
    #[cfg(debug_assertions)]
    {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                map.set(24, 0, RAW_STRATEGY_DCT128X128);
            }))
            .is_err(),
            "debug builds must reject a group-crossing varblock at the source"
        );
    }
    #[cfg(not(debug_assertions))]
    {
        map.set(24, 0, RAW_STRATEGY_DCT128X128);
        // `set()` drops it because 24 % 32 + 16 = 40 > 32:
        assert_eq!(
            map.raw_strategy(24, 0),
            super::ac_strategy::RAW_STRATEGY_DCT8
        );
    }
    map.set_crop_local(24, 0, RAW_STRATEGY_DCT128X128);
    assert!(map.is_first(24, 0));
    assert_eq!(map.raw_strategy(24, 0), RAW_STRATEGY_DCT128X128);
    assert_eq!(map.raw_strategy(39, 15), RAW_STRATEGY_DCT128X128);
    assert!(!map.is_first(39, 15));

    let mut rect_map = AcStrategyMap::new_dct8(40, 40);
    rect_map.set_crop_local(28, 16, RAW_STRATEGY_DCT128X64); // 8x16 blocks -> x=28..36
    assert_eq!(rect_map.raw_strategy(35, 31), RAW_STRATEGY_DCT128X64);
    rect_map.set_crop_local(20, 28, RAW_STRATEGY_DCT64X128); // 16x8 blocks -> x=20..36
    assert_eq!(rect_map.raw_strategy(35, 35), RAW_STRATEGY_DCT64X128);
    rect_map.set_crop_local(30, 0, RAW_STRATEGY_DCT64X32); // 4x8 blocks -> x=30..34
    assert_eq!(rect_map.raw_strategy(33, 7), RAW_STRATEGY_DCT64X32);
    rect_map.set_crop_local(26, 8, RAW_STRATEGY_DCT32X64); // 8x4 blocks -> x=26..34
    assert_eq!(rect_map.raw_strategy(33, 11), RAW_STRATEGY_DCT32X64);

    // `estimate_entropy_full` must lazily grow scratch beyond 4096 coeffs for DCT128*
    // instead of panicking with an index-out-of-bounds error.
    let w = 128usize;
    let h = 128usize;
    let mut x = vec![0.0f32; w * h];
    let mut y = vec![0.0f32; w * h];
    let mut b = vec![0.0f32; w * h];
    for py in 0..h {
        for px in 0..w {
            let idx = py * w + px;
            x[idx] = 0.01 * ((px as f32) / 128.0 - 0.5);
            y[idx] = 0.2 + 0.5 * (px as f32) / 128.0 + 0.1 * ((py as f32) / 17.0).sin();
            b[idx] = y[idx] + 0.05 * ((px as f32) / 13.0).cos();
        }
    }
    let qf = vec![0.5f32; (w / 8) * (h / 8)];
    let masking = vec![1.0f32; (w / 8) * (h / 8)];
    let mut scratch = EntropyEstScratch::new();
    for &st in &[
        RAW_STRATEGY_DCT128X128,
        RAW_STRATEGY_DCT128X64,
        RAW_STRATEGY_DCT64X128,
        RAW_STRATEGY_DCT64X32,
        RAW_STRATEGY_DCT32X64,
    ] {
        let cx = COVERED_X[st as usize];
        let cy = COVERED_Y[st as usize];
        let ent = estimate_entropy_full(
            st,
            [&x, &y, &b],
            w,
            0,
            0,
            2.0,
            &qf,
            w / 8,
            &masking,
            0,
            0,
            None,
            0,
            1.0,
            (1.0, 1.0, 1.0),
            [1.0, 1.0, 1.0],
            &mut scratch,
        );
        assert!(
            ent.is_finite() && ent >= 0.0,
            "non-finite entropy {ent} for strat {st} ({cx}x{cy})"
        );
    }
}

#[test]
#[cfg(all(feature = "std", feature = "ssim2-loop"))]
fn test_rect_large_dct_reconstruct_and_decoder_parity() {
    use super::ac_strategy::{
        RAW_STRATEGY_DCT8X32, RAW_STRATEGY_DCT32X8, RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32,
        RAW_STRATEGY_DCT64X64, RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64,
        RAW_STRATEGY_DCT128X128,
    };
    use std::io::Cursor;

    fn make_asymmetric_rgb(w: usize, h: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let hbar = if (y / 29) % 2 == 0 { 0.14 } else { -0.09 };
                let vbar = if (x / 47) % 3 == 0 { 0.11 } else { -0.05 };
                let diag = 0.08 * ((fx * 7.0 + fy * 3.0) * core::f32::consts::TAU).sin();
                let r = (0.20 + 0.55 * fx + hbar + diag).clamp(0.01, 0.99);
                let g = (0.18 + 0.50 * fy + vbar - 0.5 * diag).clamp(0.01, 0.99);
                let b = (0.22 + 0.30 * fx + 0.35 * (1.0 - fy) + 0.5 * hbar).clamp(0.01, 0.99);
                out.push(r);
                out.push(g);
                out.push(b);
            }
        }
        out
    }

    fn parse_ppm_p6(bytes: &[u8], w: usize, h: usize) -> Vec<u8> {
        let mut i = 0usize;
        let mut tokens = Vec::new();
        while tokens.len() < 4 && i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'#' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            tokens.push(std::str::from_utf8(&bytes[start..i]).unwrap());
        }
        assert_eq!(tokens[0], "P6");
        assert_eq!(tokens[1].parse::<usize>().unwrap(), w);
        assert_eq!(tokens[2].parse::<usize>().unwrap(), h);
        assert_eq!(tokens[3], "255");
        let data_start = i + 1;
        assert_eq!(bytes.len() - data_start, w * h * 3);
        bytes[data_start..].to_vec()
    }

    let djxl_bin = std::env::var("DJXL_PATH")
        .ok()
        .filter(|p| std::path::Path::new(p).exists())
        .unwrap_or_else(crate::test_helpers::djxl_path);
    assert!(
        std::path::Path::new(&djxl_bin).exists(),
        "djxl oracle binary missing at {djxl_bin}"
    );
    let jxl_rs_bin = std::env::var("JXL_RS_CLI_PATH")
        .ok()
        .filter(|p| !p.is_empty());

    let scratch_dir = std::env::temp_dir();

    // Asymmetric multi-group 320x288 tests every rectangular & square large DCT across
    // horizontal and vertical 256px AC group boundaries, in both default quant tables and
    // Mode-6 custom knot dequant (`use_knot_dequant=true, mat_skip_dct64=false`).
    let strategies: &[(&str, u8)] = &[
        ("DCT64x32", RAW_STRATEGY_DCT64X32),
        ("DCT32x64", RAW_STRATEGY_DCT32X64),
        ("DCT64x64", RAW_STRATEGY_DCT64X64),
        ("DCT128x64", RAW_STRATEGY_DCT128X64),
        ("DCT64x128", RAW_STRATEGY_DCT64X128),
        ("DCT128x128", RAW_STRATEGY_DCT128X128),
        ("DCT32x8", RAW_STRATEGY_DCT32X8),
        ("DCT8x32", RAW_STRATEGY_DCT8X32),
    ];

    let width = 320usize;
    let height = 288usize;
    let linear_rgb = make_asymmetric_rgb(width, height);

    for &(sname, raw_strat) in strategies {
        for &use_mode6 in &[false, true] {
            let label = format!("{sname}_{}", if use_mode6 { "mode6" } else { "default" });
            let mut encoder = VarDctEncoder::new(2.5);
            encoder.use_ans = true;
            encoder.enable_gaborish = true;
            encoder.force_strategy = Some(raw_strat);

            let encoded = if use_mode6 {
                let knobs = crate::vardct::tuning_policy::Ssim2TuneKnobs {
                    use_knot_dequant: true,
                    mat_skip_dct64: false,
                    knot_y: [0.5, -0.4, 0.0, 0.0, 0.5],
                    knot_x: [0.4, 0.0, 0.0],
                    knot_b: [0.0, 0.4, 0.0],
                    disable_dct64: false,
                    ..Default::default()
                };
                let _knobs = crate::vardct::tuning_policy::Ssim2KnobsTestGuard::replace(knobs);
                encoder.effort = 12;
                encoder.lossy_tuning = crate::api::LossyTuning::Ssim2;
                encoder
                    .encode(width, height, &linear_rgb, None)
                    .unwrap_or_else(|e| panic!("{label}: encode failed: {e}"))
                    .data
            } else {
                encoder
                    .encode(width, height, &linear_rgb, None)
                    .unwrap_or_else(|e| panic!("{label}: encode failed: {e}"))
                    .data
            };

            // 1. jxl-oxide
            let mut img = jxl_oxide::JxlImage::builder()
                .read(Cursor::new(&encoded))
                .unwrap_or_else(|e| panic!("{label}: jxl-oxide parse failed: {e}"));
            img.request_color_encoding(jxl_oxide::EnumColourEncoding::srgb(
                jxl_oxide::RenderingIntent::Relative,
            ));
            let frame = img
                .render_frame(0)
                .unwrap_or_else(|e| panic!("{label}: jxl-oxide render failed: {e}"));
            let mut stream = frame.stream();
            let ch = stream.channels() as usize;
            let mut fbuf = vec![0.0f32; width * height * ch];
            let _ = stream.write_to_buffer(&mut fbuf);
            let mut ox_u8 = Vec::with_capacity(width * height * 3);
            for px in fbuf.chunks_exact(ch) {
                for &c in &px[..3] {
                    assert!(c.is_finite(), "{label}: non-finite pixel in jxl-oxide");
                    ox_u8.push((c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                }
            }

            // 2. zenjxl-decoder
            let zdec = zenjxl_decoder::decode(&encoded)
                .unwrap_or_else(|e| panic!("{label}: zenjxl-decoder failed: {e:?}"));
            assert_eq!((zdec.width, zdec.height), (width, height));
            let mut z_u8 = Vec::with_capacity(width * height * 3);
            for px in zdec.data.chunks_exact(zdec.channels) {
                z_u8.extend_from_slice(&px[..3]);
            }

            // 3. libjxl reference djxl
            let tmp_jxl = scratch_dir.join(format!("rect_dct_parity_{label}.jxl"));
            let tmp_ppm = scratch_dir.join(format!("rect_dct_parity_{label}_djxl.ppm"));
            std::fs::write(&tmp_jxl, &encoded).unwrap();
            let djxl_out = std::process::Command::new(&djxl_bin)
                .arg(&tmp_jxl)
                .arg(&tmp_ppm)
                .arg("--num_threads=1")
                .output()
                .unwrap_or_else(|e| panic!("{label}: failed to spawn djxl: {e}"));
            assert!(
                djxl_out.status.success(),
                "{label}: djxl failed: {}",
                String::from_utf8_lossy(&djxl_out.stderr)
            );
            let djxl_u8 = parse_ppm_p6(&std::fs::read(&tmp_ppm).unwrap(), width, height);
            let _ = std::fs::remove_file(&tmp_ppm);

            // 4. Optional jxl-rs-main-cli oracle
            let mut diff_rs_djxl = 0i32;
            if let Some(ref rs_bin) = jxl_rs_bin {
                let tmp_rs_ppm = scratch_dir.join(format!("rect_dct_parity_{label}_jxlrs.ppm"));
                let rs_out = std::process::Command::new(rs_bin)
                    .arg(&tmp_jxl)
                    .arg(&tmp_rs_ppm)
                    .output()
                    .unwrap_or_else(|e| panic!("{label}: failed to spawn jxl-rs: {e}"));
                assert!(
                    rs_out.status.success(),
                    "{label}: jxl-rs failed: {}",
                    String::from_utf8_lossy(&rs_out.stderr)
                );
                let rs_u8 = parse_ppm_p6(&std::fs::read(&tmp_rs_ppm).unwrap(), width, height);
                let _ = std::fs::remove_file(&tmp_rs_ppm);
                diff_rs_djxl = rs_u8
                    .iter()
                    .zip(&djxl_u8)
                    .map(|(&a, &b)| (a as i32 - b as i32).abs())
                    .max()
                    .unwrap_or(0);
            }
            let _ = std::fs::remove_file(&tmp_jxl);

            let diff_ox_z = ox_u8
                .iter()
                .zip(&z_u8)
                .map(|(&a, &b)| (a as i32 - b as i32).abs())
                .max()
                .unwrap_or(0);
            let diff_ox_djxl = ox_u8
                .iter()
                .zip(&djxl_u8)
                .map(|(&a, &b)| (a as i32 - b as i32).abs())
                .max()
                .unwrap_or(0);
            let diff_z_djxl = z_u8
                .iter()
                .zip(&djxl_u8)
                .map(|(&a, &b)| (a as i32 - b as i32).abs())
                .max()
                .unwrap_or(0);

            let mut mse = 0.0f64;
            for (i, &lin) in linear_rgb.iter().enumerate() {
                let srgb = if lin <= 0.003_130_8 {
                    12.92 * lin
                } else {
                    1.055 * lin.powf(1.0 / 2.4) - 0.055
                };
                let ref_u8 = (srgb.clamp(0.0, 1.0) * 255.0 + 0.5) as f64;
                let err = djxl_u8[i] as f64 - ref_u8;
                mse += err * err;
            }
            let rmse = (mse / linear_rgb.len() as f64).sqrt();
            eprintln!(
                "{label}: {} bytes | ox-z={diff_ox_z} ox-djxl={diff_ox_djxl} z-djxl={diff_z_djxl} rs-djxl={diff_rs_djxl} | djxl_rmse={rmse:.2}/255",
                encoded.len()
            );
            assert!(
                diff_ox_z <= 1 && diff_ox_djxl <= 2 && diff_z_djxl <= 2 && diff_rs_djxl <= 2,
                "{label}: decoder disagreement ox-z={diff_ox_z} ox-djxl={diff_ox_djxl} z-djxl={diff_z_djxl} rs-djxl={diff_rs_djxl}"
            );
            assert!(
                rmse < 6.0,
                "{label}: reconstructed RMSE={rmse:.2}/255 too high (check LLF/transpose/quant matrix!)"
            );
        }
    }
}

#[test]
#[cfg(all(
    feature = "std",
    feature = "ssim2-loop",
    feature = "__internal_recon_hook"
))]
fn test_mode2_stage21_rect_split_merge_and_constraints() {
    use std::sync::{Arc, Mutex};

    let width = 256usize;
    let height = 256usize;
    // Left half smooth vertical gradient (favors DCT128x64 / DCT64x32),
    // right half crisp horizontal stripes + diagonal detail (favors splitting DCT64x64).
    let mut lin = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let fx = x as f32 / width as f32;
            let fy = y as f32 / height as f32;
            let (r, g, b) = if x < 128 {
                let v = 0.15 + 0.60 * fy;
                (v + 0.04 * fx, v, v + 0.06 * (1.0 - fy))
            } else {
                let edge: f32 = if ((x + y) / 11) % 2 == 0 { 0.18 } else { -0.14 };
                let bar: f32 = if (y / 19) % 2 == 0 { 0.10 } else { -0.08 };
                (
                    (0.35f32 + edge + bar).clamp(0.02, 0.98),
                    (0.40f32 - 0.5 * edge + bar).clamp(0.02, 0.98),
                    (0.30f32 + 0.5 * edge - bar).clamp(0.02, 0.98),
                )
            };
            lin.push(r);
            lin.push(g);
            lin.push(b);
        }
    }

    let djxl_bin = std::env::var("DJXL_PATH")
        .ok()
        .filter(|p| std::path::Path::new(p).exists())
        .unwrap_or_else(crate::test_helpers::djxl_path);
    let jxl_rs_bin = std::env::var("JXL_RS_CLI_PATH")
        .ok()
        .filter(|p| !p.is_empty());

    let scratch_dir = std::env::temp_dir();

    for &disable_dct64 in &[false, true] {
        let k = crate::vardct::tuning_policy::Ssim2TuneKnobs {
            disable_dct64,
            use_knot_dequant: true,
            mat_skip_dct64: false,
            knot_y: [0.5, -0.4, 0.0, 0.0, 0.5],
            knot_x: [0.4, 0.0, 0.0],
            knot_b: [0.0, 0.4, 0.0],
            dc_y_price_lambda: 0.04,
            dc_step_mul: [1.10, 0.50, 0.45],
            trellis_viterbi: true,
            trellis_ans_passes: 2,
            trellis_lambda: 0.042,
            ..Default::default()
        };
        let _knobs = crate::vardct::tuning_policy::Ssim2KnobsTestGuard::replace(k);

        let obj = crate::vardct::rdo_oracle::IqaObjective {
            label: format!("s21-unit-no64={disable_dct64}"),
            ssim2_weight: 1.0,
            mode2_enable: true,
            mode2_dct128_loop: true,
            mode2_layout_loop: false,
            mode2_qf_iters: 0,
            mode2_qf_snap_race: false,
            mode2_chroma_qm_race: false,
            mode2_coef_polish: false,
            mode2_epf_race: false,
            mode2_epf_map_race: false,
            mode2_dc_rdo_race: false,
            ..Default::default()
        };
        let _guard = crate::vardct::rdo_oracle::set_rdo_objective(Some(Arc::new(Mutex::new(obj))));

        let mut enc = VarDctEncoder::new(4.5);
        enc.effort = 12;
        enc.lossy_tuning = crate::api::LossyTuning::Ssim2;
        let out = enc
            .encode(width, height, &lin, None)
            .expect("Mode 2 Stage 2.1 encode");

        // Verify zenjxl-decoder decodes cleanly.
        let zdec = zenjxl_decoder::decode(&out.data).expect("zenjxl-decoder decode");
        assert_eq!((zdec.width, zdec.height), (width, height));

        // Verify djxl and jxl-rs decode parity.
        let tmp_jxl = scratch_dir.join(format!("m2_s21_no64_{disable_dct64}.jxl"));
        let tmp_dj = scratch_dir.join(format!("m2_s21_no64_{disable_dct64}_dj.ppm"));
        std::fs::write(&tmp_jxl, &out.data).unwrap();
        let st_dj = std::process::Command::new(&djxl_bin)
            .args([
                tmp_jxl.to_str().unwrap(),
                tmp_dj.to_str().unwrap(),
                "--num_threads=1",
            ])
            .output()
            .expect("spawn djxl");
        assert!(
            st_dj.status.success(),
            "djxl failed: {}",
            String::from_utf8_lossy(&st_dj.stderr)
        );
        let dj_bytes = std::fs::read(&tmp_dj).unwrap();
        let _ = std::fs::remove_file(&tmp_dj);
        if let Some(ref rs_bin) = jxl_rs_bin {
            let tmp_rs = scratch_dir.join(format!("m2_s21_no64_{disable_dct64}_rs.ppm"));
            let st_rs = std::process::Command::new(rs_bin)
                .args([tmp_jxl.to_str().unwrap(), tmp_rs.to_str().unwrap()])
                .output()
                .expect("spawn jxl-rs");
            assert!(
                st_rs.status.success(),
                "jxl-rs failed: {}",
                String::from_utf8_lossy(&st_rs.stderr)
            );
            let rs_bytes = std::fs::read(&tmp_rs).unwrap();
            let _ = std::fs::remove_file(&tmp_rs);
            let skip = |b: &[u8]| {
                let mut nl = 0;
                for (i, &c) in b.iter().enumerate() {
                    if c == b'\n' {
                        nl += 1;
                        if nl == 3 {
                            return i + 1;
                        }
                    }
                }
                0
            };
            let max_d = dj_bytes[skip(&dj_bytes)..]
                .iter()
                .zip(&rs_bytes[skip(&rs_bytes)..])
                .map(|(&a, &b)| (a as i32 - b as i32).abs())
                .max()
                .unwrap_or(0);
            assert!(max_d <= 2, "djxl vs jxl-rs max diff {max_d} > 2");
        }
        let _ = std::fs::remove_file(&tmp_jxl);
    }
}
