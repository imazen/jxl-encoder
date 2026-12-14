// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

#[path = "support/decoded_frames.rs"]
mod decoded_frames;

use jxl_encoder::{
    LossyConfig, LossyTuning, PixelLayout, SalienceFaceRect, SalienceFocusConfig, SalienceMap,
};

fn focal_test_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut buf = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            // Textured foreground oval + textured background so both regions
            // carry real AC detail for quantization steering tests.
            let dx = (fx - 0.5) / 0.24;
            let dy = (fy - 0.5) / 0.28;
            let in_subject = dx * dx + dy * dy <= 1.0;
            let wave1 = ((x as f32 * 0.45).sin() * (y as f32 * 0.37).cos()) * 42.0;
            let wave2 = (((x + y) as f32 * 0.23).sin()) * 28.0;
            let detail = (((x * 13) ^ (y * 17)) & 31) as f32 - 15.0;
            if in_subject {
                buf[idx] = (195.0 + wave1 * 0.6 + detail).clamp(0.0, 255.0) as u8;
                buf[idx + 1] = (150.0 + wave2 * 0.7 - detail * 0.5).clamp(0.0, 255.0) as u8;
                buf[idx + 2] = (128.0 - wave1 * 0.4 + detail * 0.8).clamp(0.0, 255.0) as u8;
            } else {
                buf[idx] = (72.0 + wave1 * 0.8 + detail).clamp(0.0, 255.0) as u8;
                buf[idx + 1] = (98.0 + wave2 * 0.9 + detail * 0.7).clamp(0.0, 255.0) as u8;
                buf[idx + 2] = (118.0 - wave2 * 0.6 - detail * 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
    buf
}

fn decode_rgb_dual(jxl: &[u8], w: usize, h: usize, label: &str) -> Vec<f32> {
    // Primary: jxl-rs (current)
    let frames = decoded_frames::decode_current_frames(jxl, label);
    assert_eq!(frames.len(), 1, "{label}: expected 1 frame");
    let (ref rgb, ref extras) = frames[0];
    assert!(extras.is_empty(), "{label}: expected 3-channel opaque RGB");
    assert_eq!(rgb.len(), w * h * 3, "{label}: unexpected sample count");

    // Secondary: jxl-oxide
    let oxide = jxl_oxide::JxlImage::builder()
        .read(jxl)
        .unwrap_or_else(|e| panic!("jxl-oxide {label}: {e}"));
    assert_eq!(oxide.width() as usize, w);
    assert_eq!(oxide.height() as usize, h);
    let rendered = oxide
        .render_frame(0)
        .unwrap_or_else(|e| panic!("jxl-oxide render {label}: {e}"));
    assert_eq!(
        rendered.image_all_channels().channels(),
        3,
        "{label}: jxl-oxide expected 3 channels"
    );
    rgb.clone()
}

fn roi_mse(
    ref_rgb8: &[u8],
    dec_f32: &[f32],
    w: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> f64 {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = (y * w + x) * 3;
            for c in 0..3 {
                let r = f64::from(ref_rgb8[idx + c]) / 255.0;
                let d = f64::from(dec_f32[idx + c]);
                let diff = d - r;
                sum += diff * diff;
                count += 1;
            }
        }
    }
    sum / count.max(1) as f64
}

#[test]
fn salience_off_is_zero_byte_identical() {
    let (w, h) = (128, 128);
    let pixels = focal_test_rgb(w, h);

    let default_jxl = LossyConfig::new(3.0)
        .with_effort(7)
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("default encode");
    let explicit_off = LossyConfig::new(3.0)
        .with_effort(7)
        .with_salience_focus(SalienceFocusConfig::default())
        .without_salience_focus()
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("explicit off encode");
    assert_eq!(
        default_jxl, explicit_off,
        "without_salience_focus must be 0-byte identical to default"
    );

    let adaptive_default = LossyConfig::new(4.0)
        .with_effort(12)
        .with_lossy_tuning(LossyTuning::AdaptiveRdo)
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("adaptive default encode");
    let adaptive_off = LossyConfig::new(4.0)
        .with_effort(12)
        .with_lossy_tuning(LossyTuning::AdaptiveRdo)
        .without_salience_focus()
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("adaptive off encode");
    assert_eq!(
        adaptive_default, adaptive_off,
        "AdaptiveRdo without_salience_focus must be 0-byte identical"
    );
}

#[test]
fn di_salience_map_improves_focal_roi_within_byte_budget() {
    let (w, h) = (256, 256);
    let pixels = focal_test_rgb(w, h);

    // Build a 64x64 salience map marking the center 96x96 ROI strongly salient.
    let (mw, mh) = (64usize, 64usize);
    let mut map_data = vec![0.05f32; mw * mh];
    for y in 20..44 {
        for x in 20..44 {
            map_data[y * mw + x] = 1.0;
        }
    }
    let sal_map = SalienceMap::new(map_data, mw as u32, mh as u32)
        .expect("valid salience map")
        .with_faces(vec![SalienceFaceRect::new(35.0, 35.0, 65.0, 65.0, 0.95)]);

    // Test both standard e7 and AdaptiveRdo e12.
    for &(effort, tuning, label) in &[
        (7u8, LossyTuning::Standard, "e7_standard"),
        (12u8, LossyTuning::AdaptiveRdo, "e12_adaptive"),
    ] {
        let base_cfg = LossyConfig::new(4.0)
            .with_effort(effort)
            .with_lossy_tuning(tuning);
        let base_jxl = base_cfg
            .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
            .expect("base encode");

        let focus_cfg = base_cfg.clone().with_salience_focus(
            SalienceFocusConfig::new()
                .with_strength(0.65)
                .with_face_boost(0.50),
        );
        let focus_jxl = focus_cfg
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_salience_map(&sal_map)
            .encode(&pixels)
            .expect("salience-map encode");

        let byte_ratio = focus_jxl.len() as f64 / base_jxl.len() as f64;
        assert!(
            (0.85..=1.18).contains(&byte_ratio),
            "{label}: byte_ratio={byte_ratio:.4} outside budget [0.85, 1.18] (base={} focus={})",
            base_jxl.len(),
            focus_jxl.len()
        );

        let dec_base = decode_rgb_dual(&base_jxl, w, h, &format!("{label}_base"));
        let dec_focus = decode_rgb_dual(&focus_jxl, w, h, &format!("{label}_focus"));

        let mse_base = roi_mse(&pixels, &dec_base, w, 80, 80, 176, 176);
        let mse_focus = roi_mse(&pixels, &dec_focus, w, 80, 80, 176, 176);
        assert!(
            mse_focus < mse_base,
            "{label}: expected lower foreground ROI MSE with salience focus (focus={mse_focus:.6} vs base={mse_base:.6})"
        );
    }
}

#[test]
fn uniform_salience_map_is_noop() {
    let (w, h) = (128, 128);
    let pixels = focal_test_rgb(w, h);
    let flat_map = SalienceMap::new(vec![0.5f32; 32 * 32], 32, 32).expect("flat map");

    let cfg = LossyConfig::new(3.0).with_effort(7);
    let base_jxl = cfg
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("base");
    let flat_jxl = cfg
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&flat_map)
        .encode(&pixels)
        .expect("flat");
    assert_eq!(
        base_jxl, flat_jxl,
        "uniform salience map must auto-attenuate to 0-byte no-op"
    );
}

#[cfg(feature = "saliency")]
#[test]
fn zensally_micro_auto_detect_and_cancellation() {
    use enough::{Stop, StopReason};
    use jxl_encoder::EncodeError;

    struct AlreadyStopped;
    impl Stop for AlreadyStopped {
        fn check(&self) -> Result<(), StopReason> {
            Err(StopReason::Cancelled)
        }
    }

    let (w, h) = (256, 256);
    let pixels = focal_test_rgb(w, h);

    // Pre-cancelled Stop returns EncodeError::Cancelled immediately.
    let err = SalienceMap::detect_srgb8(
        &pixels,
        w as u32,
        h as u32,
        w * 3,
        PixelLayout::Rgb8,
        Some(&AlreadyStopped),
    )
    .expect_err("cancelled detect_srgb8 must fail");
    assert!(matches!(err.error(), EncodeError::Cancelled));

    // Full pure-Rust SIMD zensally-micro inference.
    let map =
        SalienceMap::detect_srgb8(&pixels, w as u32, h as u32, w * 3, PixelLayout::Rgb8, None)
            .expect("zensally-micro detect_srgb8");
    assert_eq!(map.width(), 128);
    assert_eq!(map.height(), 128);
    assert!(map.has_person_matte());
    assert!(
        map.data()
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );

    // End-to-end encode with auto-detection enabled + dual-decoder validation.
    let cfg = LossyConfig::new(3.0)
        .with_effort(7)
        .with_salience_focus(SalienceFocusConfig::default());
    let est_default = LossyConfig::new(3.0)
        .with_effort(7)
        .estimate_peak_memory_bytes(w as u32, h as u32, PixelLayout::Rgb8)
        .unwrap();
    let est_focus = cfg
        .estimate_peak_memory_bytes(w as u32, h as u32, PixelLayout::Rgb8)
        .unwrap();
    assert!(
        est_focus >= est_default + 6 * 1024 * 1024,
        "saliency estimate should include workspace headroom"
    );

    let jxl = cfg
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("auto salience encode");
    let _ = decode_rgb_dual(&jxl, w, h, "auto_saliency_e7");
}
