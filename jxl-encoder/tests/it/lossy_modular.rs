// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! 3-decoder conformance & contract tests for Lossy Modular encoding
//! (`LossyConfig::with_modular(true)`).
//!
//! Verifies every generated bitstream decodes cleanly with zero errors across:
//! 1. `djxl` (libjxl v0.13.0)
//! 2. `jxl-rs` (`jxl` crate)
//! 3. `zenjxl-decoder`

use jxl_encoder::{ColorEncoding, ImageMetadata, LossyConfig, PixelLayout};

/// Decode via `jxl-rs` (`jxl` crate) and verify exact dimensions, returning RGBA f32 pixels.
fn verify_jxl_rs(data: &[u8], expected_w: usize, expected_h: usize, label: &str) -> Vec<f32> {
    use jxl::api::{
        JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer, JxlPixelFormat,
        ProcessingResult, states,
    };
    use jxl::image::{Image, Rect};

    let mut input = data;
    let mut init = JxlDecoder::<states::Initialized>::new(JxlDecoderOptions::default());
    let mut decoder = loop {
        match init.process(&mut input) {
            Ok(ProcessingResult::Complete { result }) => break result,
            Ok(ProcessingResult::NeedsMoreInput { fallback, .. }) => init = fallback,
            Err(e) => panic!("{label}: jxl-rs header failed: {e:?}"),
        }
    };
    let (w, h) = decoder.basic_info().size;
    assert_eq!((w, h), (expected_w, expected_h), "{label}: jxl-rs size");
    let format = decoder.current_pixel_format().clone();
    let color = format.color_type.samples_per_pixel();
    let extra = format.extra_channel_format.len();
    decoder.set_pixel_format(JxlPixelFormat {
        color_type: format.color_type,
        color_data_format: Some(JxlDataFormat::f32()),
        extra_channel_format: vec![Some(JxlDataFormat::f32()); extra],
    });
    let mut frame = loop {
        match decoder.process(&mut input) {
            Ok(ProcessingResult::Complete { result }) => break result,
            Ok(ProcessingResult::NeedsMoreInput { fallback, .. }) => decoder = fallback,
            Err(e) => panic!("{label}: jxl-rs frame info failed: {e:?}"),
        }
    };
    let mut color_img = Image::<f32>::new((w * color, h)).expect("alloc");
    let mut extra_imgs: Vec<Image<f32>> = (0..extra)
        .map(|_| Image::<f32>::new((w, h)).expect("alloc"))
        .collect();
    {
        let mut buffers = vec![JxlOutputBuffer::from_image_rect_mut(
            color_img
                .get_rect_mut(Rect {
                    origin: (0, 0),
                    size: (w * color, h),
                })
                .into_raw(),
        )];
        for e in &mut extra_imgs {
            buffers.push(JxlOutputBuffer::from_image_rect_mut(
                e.get_rect_mut(Rect {
                    origin: (0, 0),
                    size: (w, h),
                })
                .into_raw(),
            ));
        }
        loop {
            match frame.process(&mut input, &mut buffers) {
                Ok(ProcessingResult::Complete { .. }) => break,
                Ok(ProcessingResult::NeedsMoreInput { fallback, .. }) => frame = fallback,
                Err(e) => panic!("{label}: jxl-rs decode failed: {e:?}"),
            }
        }
    }
    let mut out = Vec::with_capacity(w * h * color);
    for y in 0..h {
        out.extend_from_slice(&color_img.row(y)[..w * color]);
    }
    out
}

/// Decode via `zenjxl-decoder` and verify exact dimensions.
fn verify_zenjxl(data: &[u8], expected_w: usize, expected_h: usize, label: &str) {
    let dec = zenjxl_decoder::decode(data)
        .unwrap_or_else(|e| panic!("{label}: zenjxl-decoder failed: {e:?}"));
    assert_eq!(
        (dec.width as usize, dec.height as usize),
        (expected_w, expected_h),
        "{label}: zenjxl-decoder size"
    );
}

/// Decode via external `djxl` (libjxl v0.13.0) and verify exit 0 and dimensions.
fn verify_djxl(data: &[u8], expected_w: usize, expected_h: usize, label: &str) {
    let dir = jxl_encoder::test_helpers::output_dir_for("jxl-encoder", "lossy_modular_conformance");
    let safe = label.replace(['/', ' ', ':'], "_");
    let jxl_path = dir.join(format!("{safe}.jxl"));
    let png_path = dir.join(format!("{safe}.png"));
    std::fs::write(&jxl_path, data).expect("write jxl");
    let out = std::process::Command::new(jxl_encoder::test_helpers::djxl_path())
        .arg(&jxl_path)
        .arg(&png_path)
        .arg("--num_threads=1")
        .output()
        .expect("run djxl");
    assert!(
        out.status.success(),
        "{label}: djxl rejected bitstream: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let img = image::open(&png_path).expect("open djxl png");
    assert_eq!(
        (img.width() as usize, img.height() as usize),
        (expected_w, expected_h),
        "{label}: djxl size"
    );
    let _ = std::fs::remove_file(&jxl_path);
    let _ = std::fs::remove_file(&png_path);
}

/// Compute PSNR (dB) between two `[0, 1]` f32 slices of equal length.
fn psnr_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "psnr slice length mismatch");
    if a.is_empty() {
        return f64::INFINITY;
    }
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x as f64) - (y as f64);
            d * d
        })
        .sum::<f64>()
        / a.len() as f64;
    if mse <= 1e-12 {
        99.0
    } else {
        -10.0 * mse.log10()
    }
}

/// Verify all 3 independent decoders succeed on `data`.
fn verify_three_decoders(data: &[u8], w: usize, h: usize, label: &str) -> Vec<f32> {
    let px = verify_jxl_rs(data, w, h, label);
    verify_zenjxl(data, w, h, label);
    verify_djxl(data, w, h, label);
    px
}

fn load_frymire_crop(w: u32, h: u32) -> Vec<u8> {
    let img = image::open(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/images/frymire-srgb.png"
    ))
    .expect("open frymire-srgb.png");
    let cropped = img.crop_imm(0, 0, w.min(img.width()), h.min(img.height()));
    if cropped.width() == w && cropped.height() == h {
        cropped.to_rgb8().into_raw()
    } else {
        image::imageops::resize(
            &cropped.to_rgb8(),
            w,
            h,
            image::imageops::FilterType::Triangle,
        )
        .into_raw()
    }
}

fn synthetic_ui_image(w: usize, h: usize) -> Vec<u8> {
    let mut buf = vec![245u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 3;
            if y < 24 {
                // Dark header bar
                buf[off] = 28;
                buf[off + 1] = 34;
                buf[off + 2] = 46;
            } else if (x % 32 == 4 || x % 32 == 5) && (y % 16 >= 4 && y % 16 <= 12) {
                // Sharp 2px "text" strokes
                buf[off] = 15;
                buf[off + 1] = 18;
                buf[off + 2] = 22;
            } else if x > w / 2 && y > h / 2 && x < w * 3 / 4 && y < h * 3 / 4 {
                // Colored UI button
                buf[off] = 36;
                buf[off + 1] = 112;
                buf[off + 2] = 230;
            }
        }
    }
    buf
}

#[test]
fn lossy_modular_three_decoder_sizes_and_modes() {
    let cases = [
        (1usize, 1usize),
        (7, 13),
        (8, 8),
        (16, 16),
        (64, 64),
        (128, 128),
        (256, 256),
        (300, 260),
        (512, 320),
        (2064, 48), // > 2048px -> exercises LfGroups + PassGroups!
    ];
    for &(w, h) in &cases {
        let rgb = load_frymire_crop(w as u32, h as u32);
        for squeeze in [None, Some(true), Some(false)] {
            let label = format!("size_{w}x{h}_sq_{squeeze:?}");
            let cfg = LossyConfig::new(1.5)
                .with_effort(5)
                .with_modular(true)
                .with_modular_squeeze(squeeze);
            let data = cfg
                .encode(&rgb, w as u32, h as u32, PixelLayout::Rgb8)
                .unwrap_or_else(|e| panic!("{label}: encode failed: {e:?}"));
            let dec = verify_three_decoders(&data, w, h, &label);
            if w >= 8 && h >= 8 {
                let ref_f32: Vec<f32> = rgb.iter().map(|&b| b as f32 / 255.0).collect();
                let psnr = psnr_f32(&ref_f32, &dec);
                assert!(
                    psnr > 24.0,
                    "{label}: PSNR too low ({psnr:.2} dB), bytes={}",
                    data.len()
                );
            }
        }
    }
}

#[test]
fn lossy_modular_efforts_and_distances_monotone() {
    let (w, h) = (300usize, 260usize);
    let photo = load_frymire_crop(w as u32, h as u32);
    let ui = synthetic_ui_image(w, h);

    // Every effort 1..=9 decodes cleanly in all 3 decoders for both Photo (Squeeze) and UI (ClosedLoop).
    for effort in [1u8, 2, 3, 5, 7, 8, 9] {
        for (tag, img, sq) in [
            ("photo_auto", &photo, None),
            ("ui_auto", &ui, None),
            ("photo_nosq", &photo, Some(false)),
            ("ui_sq", &ui, Some(true)),
        ] {
            let label = format!("{tag}_e{effort}");
            let data = LossyConfig::new(1.0)
                .with_effort(effort)
                .with_modular(true)
                .with_modular_squeeze(sq)
                .encode(img, w as u32, h as u32, PixelLayout::Rgb8)
                .unwrap_or_else(|e| panic!("{label}: encode failed: {e:?}"));
            let dec = verify_three_decoders(&data, w, h, &label);
            let ref_f32: Vec<f32> = img.iter().map(|&b| b as f32 / 255.0).collect();
            let psnr = psnr_f32(&ref_f32, &dec);
            assert!(
                psnr > 26.0,
                "{label}: PSNR too low ({psnr:.2} dB), bytes={}",
                data.len()
            );
        }
    }

    // Distance monotonicity across d ∈ [0.1, 8.0] on Squeeze, Auto UI, and ClosedLoop!
    let mut grad_img = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            let n = ((x * 37 + y * 91 + ((x ^ y) * 13)) % 29) as u8;
            grad_img[o] = ((x * 255 / w) as u8).saturating_add(n);
            grad_img[o + 1] = ((y * 255 / h) as u8).saturating_add(n / 2);
            grad_img[o + 2] = (((x + y) * 127 / (w + h)) as u8).saturating_add(n);
        }
    }
    let distances = [0.1f32, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
    for (tag, img, sq) in [
        ("photo_sq", &photo, Some(true)),
        ("ui_auto", &ui, None),
        ("grad_cl", &grad_img, Some(false)),
    ] {
        let mut prev_bytes = usize::MAX;
        for &d in &distances {
            let label = format!("mono_{tag}_d{d}");
            let data = LossyConfig::new(d)
                .with_effort(5)
                .with_modular(true)
                .with_modular_squeeze(sq)
                .encode(img, w as u32, h as u32, PixelLayout::Rgb8)
                .unwrap_or_else(|e| panic!("{label}: encode failed: {e:?}"));
            let dec = verify_three_decoders(&data, w, h, &label);
            let ref_f32: Vec<f32> = img.iter().map(|&b| b as f32 / 255.0).collect();
            let psnr = psnr_f32(&ref_f32, &dec);
            assert!(
                psnr > 18.0,
                "{label}: PSNR too low ({psnr:.2} dB), bytes={}",
                data.len()
            );
            assert!(
                data.len() <= prev_bytes,
                "{tag}: non-monotone bytes at d={d}: {} > prev {}",
                data.len(),
                prev_bytes
            );
            prev_bytes = data.len();
        }
    }
}

#[test]
fn lossy_modular_epf_group_sizes_and_streaming() {
    let (w, h) = (300usize, 260usize);
    let rgb = load_frymire_crop(w as u32, h as u32);

    // Explicit EPF levels 0..=3 on XYB Squeeze (verifies epf_sigma_for_modular wire format!)
    for epf in [0i8, 1, 2, 3] {
        let label = format!("epf_{epf}");
        let data = LossyConfig::new(2.0)
            .with_effort(5)
            .with_modular(true)
            .with_modular_squeeze(Some(true))
            .with_epf_level(epf)
            .encode(&rgb, w as u32, h as u32, PixelLayout::Rgb8)
            .unwrap_or_else(|e| panic!("{label}: encode failed: {e:?}"));
        verify_three_decoders(&data, w, h, &label);
    }

    // Group sizes 0..=3
    for g in [0u8, 1, 2, 3] {
        let label = format!("group_shift_{g}");
        let data = LossyConfig::new(1.5)
            .with_effort(5)
            .with_modular(true)
            .with_modular_group_size(Some(g))
            .encode(&rgb, w as u32, h as u32, PixelLayout::Rgb8)
            .unwrap_or_else(|e| panic!("{label}: encode failed: {e:?}"));
        verify_three_decoders(&data, w, h, &label);
    }

    // Streaming LossyEncoder::push_rows matches one-shot encode cleanly
    let cfg = LossyConfig::new(1.5).with_effort(5).with_modular(true);
    let one_shot = cfg
        .encode(&rgb, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("one_shot");
    let mut enc = cfg
        .encoder(w as u32, h as u32, PixelLayout::Rgb8)
        .expect("stream encoder");
    enc.push_rows(&rgb, h as u32).expect("push_rows");
    let streamed = enc.finish().expect("finish");
    assert_eq!(one_shot, streamed, "streaming vs one-shot mismatch");

    // Animation must explicitly reject modular=true rather than silently encoding VarDCT.
    let anim_params = jxl_encoder::AnimationParams::default();
    let anim_frames = [jxl_encoder::AnimationFrame::new(&rgb, 1)];
    let anim_res = LossyConfig::new(1.0).with_modular(true).encode_animation(
        w as u32,
        h as u32,
        PixelLayout::Rgb8,
        &anim_params,
        &anim_frames,
    );
    assert!(
        matches!(
            anim_res,
            Err(ref e) if matches!(e.error(), jxl_encoder::EncodeError::InvalidConfig { .. })
        ),
        "expected InvalidConfig for lossy modular animation, got {anim_res:?}"
    );
}

#[test]
fn lossy_modular_alpha_gray_16bit_p3_and_hdr() {
    let (w, h) = (300usize, 260usize);
    let rgb = load_frymire_crop(w as u32, h as u32);

    // 1. RGBA8 (lossless alpha + lossy alpha + premultiplied)
    let mut rgba = Vec::with_capacity(w * h * 4);
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        let a = if i % 17 == 0 {
            0
        } else {
            ((i * 13) % 256) as u8
        };
        rgba.extend_from_slice(&[px[0], px[1], px[2], a]);
    }
    for (tag, alpha_d, premul, sq) in [
        ("rgba_lossless_alpha_sq", None, false, Some(true)),
        ("rgba_lossy_alpha_sq", Some(1.5), false, Some(true)),
        ("rgba_premul_sq", None, true, Some(true)),
        ("rgba_lossless_alpha_cl", None, false, Some(false)),
        ("rgba_lossy_alpha_cl", Some(1.5), false, Some(false)),
    ] {
        let data = LossyConfig::new(1.5)
            .with_effort(5)
            .with_modular(true)
            .with_modular_squeeze(sq)
            .with_alpha_distance(alpha_d)
            .encode_request(w as u32, h as u32, PixelLayout::Rgba8)
            .with_premultiplied_alpha(premul)
            .encode(&rgba)
            .unwrap_or_else(|e| panic!("{tag}: encode failed: {e:?}"));
        verify_three_decoders(&data, w, h, tag);
    }

    // 2. Gray8 & GrayAlpha8
    let gray: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| ((p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29) >> 8) as u8)
        .collect();
    let mut ga = Vec::with_capacity(w * h * 2);
    for (i, &g) in gray.iter().enumerate() {
        ga.push(g);
        ga.push(((i * 7) % 256) as u8);
    }
    for sq in [Some(true), Some(false)] {
        let g_jxl = LossyConfig::new(1.5)
            .with_effort(5)
            .with_modular(true)
            .with_modular_squeeze(sq)
            .encode(&gray, w as u32, h as u32, PixelLayout::Gray8)
            .expect("gray8");
        let dec = verify_three_decoders(&g_jxl, w, h, &format!("gray8_sq_{sq:?}"));
        let ref_g: Vec<f32> = gray.iter().map(|&b| b as f32 / 255.0).collect();
        let psnr = psnr_f32(&ref_g, &dec);
        assert!(psnr > 26.0, "gray8_sq_{sq:?}: PSNR too low ({psnr:.2} dB)");

        let ga_jxl = LossyConfig::new(1.5)
            .with_effort(5)
            .with_modular(true)
            .with_modular_squeeze(sq)
            .encode(&ga, w as u32, h as u32, PixelLayout::GrayAlpha8)
            .expect("grayalpha8");
        verify_three_decoders(&ga_jxl, w, h, &format!("grayalpha8_sq_{sq:?}"));
    }

    // 3. 16-bit RGB16 & RGBA16
    let rgb16: Vec<u8> = rgb
        .iter()
        .enumerate()
        .flat_map(|(i, &b)| (((b as u16) << 8) | ((i * 29) as u16 & 0xff)).to_ne_bytes())
        .collect();
    let ref_rgb16: Vec<f32> = rgb16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes([c[0], c[1]]) as f32 / 65535.0)
        .collect();
    for sq in [Some(true), Some(false)] {
        let data = LossyConfig::new(1.5)
            .with_effort(5)
            .with_modular(true)
            .with_modular_squeeze(sq)
            .encode(&rgb16, w as u32, h as u32, PixelLayout::Rgb16)
            .expect("rgb16");
        let dec = verify_three_decoders(&data, w, h, &format!("rgb16_sq_{sq:?}"));
        let psnr = psnr_f32(&ref_rgb16, &dec);
        assert!(psnr > 24.0, "rgb16_sq_{sq:?}: PSNR too low ({psnr:.2} dB)");
    }

    // 4. Display P3 (enum ColorEncoding::display_p3() + real ICC profile)
    let ref_rgb8: Vec<f32> = rgb.iter().map(|&b| b as f32 / 255.0).collect();
    for sq in [Some(true), Some(false)] {
        let p3_jxl = LossyConfig::new(1.5)
            .with_effort(5)
            .with_modular(true)
            .with_modular_squeeze(sq)
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_color_encoding(ColorEncoding::display_p3())
            .encode(&rgb)
            .expect("display_p3");
        let dec = verify_three_decoders(&p3_jxl, w, h, &format!("display_p3_sq_{sq:?}"));
        let psnr = psnr_f32(&ref_rgb8, &dec);
        assert!(
            psnr > 26.0,
            "display_p3_sq_{sq:?}: PSNR too low ({psnr:.2} dB) — possible primaries mismatch!"
        );

        // Verify jxl-rs sees Display P3 primaries (not silently dropped to sRGB!)
        let mut input = p3_jxl.as_slice();
        let mut init =
            jxl::api::JxlDecoder::<jxl::api::states::Initialized>::new(Default::default());
        let dec = loop {
            match init.process(&mut input).unwrap() {
                jxl::api::ProcessingResult::Complete { result } => break result,
                jxl::api::ProcessingResult::NeedsMoreInput { fallback, .. } => init = fallback,
            }
        };
        match dec.embedded_color_profile() {
            jxl::api::JxlColorProfile::Simple(jxl::api::JxlColorEncoding::RgbColorSpace {
                primaries,
                ..
            }) => {
                assert!(
                    matches!(primaries, jxl::api::JxlPrimaries::P3),
                    "Display P3 primaries dropped! got {primaries:?}"
                );
            }
            jxl::api::JxlColorProfile::Simple(other) => {
                panic!("Expected RGB Display P3 profile, got {other:?}");
            }
            jxl::api::JxlColorProfile::Icc(_) => {
                panic!("Expected enum Display P3 profile, got ICC");
            }
        }
    }

    // 5. HDR PQ & HLG (RgbPqF32 / RgbHlgF32)
    let hdr_f32: Vec<u8> = rgb
        .iter()
        .flat_map(|&b| (b as f32 / 255.0).to_ne_bytes())
        .collect();
    for (tag, layout, ce) in [
        ("hdr_pq", PixelLayout::RgbPqF32, ColorEncoding::bt2100_pq()),
        (
            "hdr_hlg",
            PixelLayout::RgbHlgF32,
            ColorEncoding::bt2100_hlg(),
        ),
    ] {
        let data = LossyConfig::new(1.5)
            .with_effort(5)
            .with_modular(true)
            .encode_request(w as u32, h as u32, layout)
            .with_color_encoding(ce)
            .encode(&hdr_f32)
            .unwrap_or_else(|e| panic!("{tag}: encode failed: {e:?}"));
        verify_three_decoders(&data, w, h, tag);
    }

    // 6. Metadata + ICC round-trip check (byte-exact recovery in jxl-rs + 3-decoder decode)
    let dummy_icc = minimal_valid_rgb_icc();
    let meta = ImageMetadata::new().with_icc_profile(&dummy_icc);
    for sq in [Some(true), Some(false)] {
        let data = LossyConfig::new(1.5)
            .with_effort(5)
            .with_modular(true)
            .with_modular_squeeze(sq)
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_metadata(&meta)
            .encode(&rgb)
            .expect("icc");
        verify_three_decoders(&data, w, h, &format!("icc_sq_{sq:?}"));

        let mut input = data.as_slice();
        let mut init =
            jxl::api::JxlDecoder::<jxl::api::states::Initialized>::new(Default::default());
        let dec = loop {
            match init.process(&mut input).unwrap() {
                jxl::api::ProcessingResult::Complete { result } => break result,
                jxl::api::ProcessingResult::NeedsMoreInput { fallback, .. } => init = fallback,
            }
        };
        match dec.embedded_color_profile() {
            jxl::api::JxlColorProfile::Icc(recovered) => {
                assert_eq!(
                    recovered.as_slice(),
                    dummy_icc.as_slice(),
                    "ICC bytes mismatch"
                );
            }
            jxl::api::JxlColorProfile::Simple(other) => {
                panic!("ICC dropped! got Simple({other:?})");
            }
        }
    }
}

fn minimal_valid_rgb_icc() -> Vec<u8> {
    fn s15(v: f64) -> [u8; 4] {
        ((v * 65536.0).round() as i32).to_be_bytes()
    }
    fn xyz(x: f64, y: f64, z: f64) -> Vec<u8> {
        let mut t = b"XYZ \0\0\0\0".to_vec();
        t.extend_from_slice(&s15(x));
        t.extend_from_slice(&s15(y));
        t.extend_from_slice(&s15(z));
        t
    }
    let curv: Vec<u8> = {
        let mut t = b"curv\0\0\0\0".to_vec();
        t.extend_from_slice(&1u32.to_be_bytes());
        t.extend_from_slice(&0x0233u16.to_be_bytes());
        t.extend_from_slice(&[0, 0]);
        t
    };
    let desc: Vec<u8> = {
        let text = b"LossyModularP3Test\0";
        let mut t = b"desc\0\0\0\0".to_vec();
        t.extend_from_slice(&(text.len() as u32).to_be_bytes());
        t.extend_from_slice(text);
        t.extend_from_slice(&[0u8; 11 + 67]);
        while !t.len().is_multiple_of(4) {
            t.push(0);
        }
        t
    };
    let tags: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"desc", desc),
        (b"wtpt", xyz(0.9642, 1.0, 0.8249)),
        (b"rXYZ", xyz(0.5151, 0.2412, -0.0011)),
        (b"gXYZ", xyz(0.2920, 0.6922, 0.0419)),
        (b"bXYZ", xyz(0.1571, 0.0666, 0.7841)),
        (b"rTRC", curv.clone()),
        (b"gTRC", curv.clone()),
        (b"bTRC", curv),
    ];
    let data_start = 128 + 4 + 12 * tags.len();
    let mut table = (tags.len() as u32).to_be_bytes().to_vec();
    let mut body = Vec::new();
    for (sig, data) in &tags {
        table.extend_from_slice(*sig);
        table.extend_from_slice(&((data_start + body.len()) as u32).to_be_bytes());
        table.extend_from_slice(&(data.len() as u32).to_be_bytes());
        body.extend_from_slice(data);
    }
    let total = data_start + body.len();
    let mut icc = Vec::with_capacity(total);
    icc.extend_from_slice(&(total as u32).to_be_bytes());
    icc.extend_from_slice(&[0u8; 4]);
    icc.extend_from_slice(&0x0210_0000u32.to_be_bytes());
    icc.extend_from_slice(b"mntrRGB XYZ ");
    icc.extend_from_slice(&[0u8; 12]);
    icc.extend_from_slice(b"acsp");
    icc.extend_from_slice(&[0u8; 24]);
    icc.extend_from_slice(&0u32.to_be_bytes());
    icc.extend_from_slice(&s15(0.9642));
    icc.extend_from_slice(&s15(1.0));
    icc.extend_from_slice(&s15(0.8249));
    icc.extend_from_slice(&[0u8; 48]);
    icc.extend_from_slice(&table);
    icc.extend_from_slice(&body);
    icc
}

#[test]
fn lossy_modular_cancellation_is_responsive() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct FlagStop(Arc<AtomicBool>);
    impl enough::Stop for FlagStop {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.0.load(Ordering::Relaxed) {
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    // 1. Immediate cancellation at entry on both engines.
    let (w, h) = (512u32, 512u32);
    let rgb = load_frymire_crop(w, h);
    let cancelled = Arc::new(AtomicBool::new(true));
    let stop = FlagStop(cancelled);
    for sq in [Some(true), Some(false)] {
        let t0 = std::time::Instant::now();
        let res = LossyConfig::new(1.0)
            .with_effort(7)
            .with_modular(true)
            .with_modular_squeeze(sq)
            .encode_request(w, h, PixelLayout::Rgb8)
            .with_stop(&stop)
            .encode(&rgb);
        let elapsed = t0.elapsed();
        assert!(
            matches!(res, Err(ref e) if matches!(e.error(), jxl_encoder::EncodeError::Cancelled)),
            "expected Cancelled for sq={sq:?}, got {res:?}"
        );
        assert!(
            elapsed.as_millis() <= 20,
            "cancellation latency too high: {elapsed:?}"
        );
    }

    // 2. Real mid-encode cancellation during UI patch detection / encoding:
    // use 1280x960 (1.23 MP >= 1 MP so the `dfs_labeled` patch branch runs),
    // trip the flag 15 ms after start, and verify prompt exit.
    let (uw, uh) = (1280usize, 960usize);
    let ui_rgb = make_repeated_glyph_ui(uw, uh);
    let trip_flag = Arc::new(AtomicBool::new(false));
    let trip_flag_bg = Arc::clone(&trip_flag);
    let trip_time = Arc::new(std::sync::Mutex::new(None::<std::time::Instant>));
    let trip_time_bg = Arc::clone(&trip_time);
    let handle = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(15));
        *trip_time_bg.lock().unwrap() = Some(std::time::Instant::now());
        trip_flag_bg.store(true, Ordering::Release);
    });
    let stop_mid = FlagStop(trip_flag);
    let res = LossyConfig::new(1.5)
        .with_effort(7)
        .with_modular(true)
        .encode_request(uw as u32, uh as u32, PixelLayout::Rgb8)
        .with_stop(&stop_mid)
        .encode(&ui_rgb);
    let done_at = std::time::Instant::now();
    handle.join().expect("timer thread");
    if let Some(flipped) = *trip_time.lock().unwrap() {
        let after_flip = done_at.saturating_duration_since(flipped);
        assert!(
            matches!(res, Err(ref e) if matches!(e.error(), jxl_encoder::EncodeError::Cancelled)),
            "expected mid-encode Cancelled on UI image, got {res:?}"
        );
        // Debug builds run ~3-5x slower than release; allow headroom for host
        // load while still catching multi-hundred-ms uncancelled stalls.
        let max_ms = if cfg!(debug_assertions) { 200 } else { 60 };
        assert!(
            after_flip.as_millis() <= max_ms,
            "mid-encode cancellation took {after_flip:?} after flag flip (limit {max_ms} ms)"
        );
    }
}

/// Build a deterministic UI image with repeating crisp glyph patterns on a flat
/// background (triggers XYB patch detection).
fn make_repeated_glyph_ui(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![248u8; w * h * 3];
    for gy in (8..h.saturating_sub(12)).step_by(18) {
        for gx in (8..w.saturating_sub(12)).step_by(14) {
            let kind = ((gx / 14) + (gy / 18) * 3) % 4;
            for dy in 0..9 {
                for dx in 0..7 {
                    let on = match kind {
                        0 => dx == 0 || dx == 6 || dy == 0 || dy == 4,
                        1 => dx == 3 || dy == 0 || dy == 8,
                        2 => dx == 0 || dy == 0 || dy == 4 || dy == 8,
                        _ => dx == 0 || dx == 6 || dy == 8,
                    };
                    if on {
                        let o = ((gy + dy) * w + (gx + dx)) * 3;
                        rgb[o] = 24;
                        rgb[o + 1] = 28;
                        rgb[o + 2] = 36;
                    }
                }
            }
        }
    }
    rgb
}

#[test]
fn lossy_modular_peer_review_regressions() {
    use jxl_encoder::api::ExtraChannel;
    use jxl_encoder::{EncodeError, NonFiniteAction, ProgressiveMode};

    // P0-1: Float RGBA / GrayAlpha alpha values must match source (1.0, 0.5, 0.3),
    // never decode as 0.0 due to AlphaPlane::F16 header mismatch.
    {
        let (w, h) = (96usize, 80usize);
        for &alpha_val in &[1.0f32, 0.5, 0.3] {
            let mut rgba_f32 = Vec::with_capacity(w * h * 4);
            for y in 0..h {
                for x in 0..w {
                    rgba_f32.push(x as f32 / w as f32);
                    rgba_f32.push(y as f32 / h as f32);
                    rgba_f32.push(0.4);
                    rgba_f32.push(alpha_val);
                }
            }
            let bytes: &[u8] = bytemuck::cast_slice(&rgba_f32);
            let data = LossyConfig::new(1.0)
                .with_effort(5)
                .with_modular(true)
                .encode(bytes, w as u32, h as u32, PixelLayout::RgbaLinearF32)
                .expect("RgbaLinearF32 encode");
            let dec = verify_three_decoders(&data, w, h, &format!("rgba_f32_a_{alpha_val}"));
            // Verify actual decoded alpha values via jxl-oxide.
            let img = jxl_oxide::JxlImage::builder()
                .read(std::io::Cursor::new(&data))
                .expect("jxl-oxide header");
            let render = img.render_frame(0).expect("jxl-oxide render");
            let fb = render.image_all_channels();
            assert_eq!(fb.channels(), 4, "expected 4 channels (RGBA)");
            let a_sample = fb.buf()[3];
            assert!(
                (a_sample - alpha_val).abs() < 0.02,
                "RgbaLinearF32 alpha={alpha_val} decoded as {a_sample}"
            );
            assert!(!dec.is_empty());
        }
    }

    // P0-2: ColorEncoding::with_gamma on Rgb8 / Bgr8 must not take sRGB-transfer shortcut.
    {
        let (w, h) = (96usize, 80usize);
        let rgb = load_frymire_crop(w as u32, h as u32);
        let ref_f: Vec<f32> = rgb.iter().map(|&b| b as f32 / 255.0).collect();
        for &g in &[1.0f32, 0.5556] {
            let jxl = LossyConfig::new(0.5)
                .with_effort(5)
                .with_modular(true)
                .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
                .with_color_encoding(ColorEncoding::with_gamma(g))
                .encode(&rgb)
                .expect("gamma rgb8");
            let dec = verify_three_decoders(&jxl, w, h, &format!("gamma_{g}"));
            let psnr = psnr_f32(&ref_f, &dec);
            assert!(
                psnr > 34.0,
                "Rgb8 with_gamma({g}) PSNR too low: {psnr:.2} dB"
            );
        }
    }

    // P0-3: Non-finite floats respect NonFiniteAction::Error / Sanitize, and extreme
    // finite floats (1e18, f32::MAX) never panic or overflow in Squeeze.
    {
        let (w, h) = (64usize, 64usize);
        for &(tag, bad) in &[
            ("nan", f32::NAN),
            ("inf", f32::INFINITY),
            ("neg_inf", f32::NEG_INFINITY),
        ] {
            let mut fbuf = vec![0.5f32; w * h * 3];
            fbuf[100] = bad;
            let bytes: &[u8] = bytemuck::cast_slice(&fbuf);
            let err_res = LossyConfig::new(1.0).with_modular(true).encode(
                bytes,
                w as u32,
                h as u32,
                PixelLayout::RgbLinearF32,
            );
            assert!(
                matches!(err_res, Err(ref e) if matches!(e.error(), EncodeError::InvalidInput { .. })),
                "expected InvalidInput for {tag}, got {err_res:?}"
            );
            let san_jxl = LossyConfig::new(1.0)
                .with_modular(true)
                .with_non_finite_action(NonFiniteAction::Sanitize)
                .encode(bytes, w as u32, h as u32, PixelLayout::RgbLinearF32)
                .expect("Sanitize non-finite");
            verify_three_decoders(&san_jxl, w, h, &format!("sanitize_{tag}"));
        }
        for &(tag, big) in &[("1e18", 1e18f32), ("f32_max", f32::MAX)] {
            let mut fbuf = vec![0.5f32; w * h * 3];
            fbuf[100] = big;
            let bytes: &[u8] = bytemuck::cast_slice(&fbuf);
            let jxl = LossyConfig::new(1.0)
                .with_modular(true)
                .with_non_finite_action(NonFiniteAction::Sanitize)
                .encode(bytes, w as u32, h as u32, PixelLayout::RgbLinearF32)
                .unwrap_or_else(|e| panic!("extreme {tag} encode failed: {e:?}"));
            verify_three_decoders(&jxl, w, h, &format!("extreme_{tag}"));
        }
    }

    // P1-1 & P1-7: High-peak linear HDR float labels 32-bit float and sets
    // needs_modular_32bit so jxl-oxide decodes without 16-bit wraparound.
    {
        let (w, h) = (64usize, 64usize);
        let mut hdr = Vec::with_capacity(w * h * 3);
        for _y in 0..h {
            for x in 0..w {
                let v = (x as f32 / (w - 1) as f32) * 1000.0;
                hdr.extend_from_slice(&[v, v, v]);
            }
        }
        let bytes: &[u8] = bytemuck::cast_slice(&hdr);
        let res = LossyConfig::new(1.0)
            .with_effort(5)
            .with_modular(true)
            .encode_request(w as u32, h as u32, PixelLayout::RgbLinearF32)
            .encode_with_stats(bytes)
            .expect("hdr 1000 encode");
        let img = jxl_oxide::JxlImage::builder()
            .read(std::io::Cursor::new(res.data().expect("in-memory data")))
            .expect("jxl-oxide hdr");
        assert!(
            !img.image_header().metadata.modular_16bit_buffers,
            "high-peak float HDR must clear modular_16bit_buffers (force 32-bit)"
        );
        assert_eq!(img.image_header().metadata.bit_depth.bits_per_sample(), 32);
        let render = img.render_frame(0).expect("jxl-oxide hdr render");
        let fb = render.image_all_channels();
        // Rightmost column should be near 1000.0, definitely positive (not wrapped negative!).
        let right_px = fb.buf()[(w - 1) * 3];
        assert!(
            right_px > 800.0 && right_px < 1200.0,
            "jxl-oxide HDR peak wrapped/corrupted: got {right_px}"
        );
    }

    // P1-2: Closed-loop preserves solid white (255) and opaque alpha (255) at d=4 & d=8.
    {
        let (w, h) = (64usize, 64usize);
        let white_rgba = vec![255u8; w * h * 4];
        for &d in &[1.0f32, 4.0, 8.0] {
            let data = LossyConfig::new(d)
                .with_effort(5)
                .with_modular(true)
                .with_modular_squeeze(Some(false))
                .with_alpha_distance(Some(d))
                .encode(&white_rgba, w as u32, h as u32, PixelLayout::Rgba8)
                .expect("white closed-loop");
            let img = jxl_oxide::JxlImage::builder()
                .read(std::io::Cursor::new(&data))
                .expect("jxl-oxide white");
            let render = img.render_frame(0).expect("jxl-oxide white render");
            let fb = render.image_all_channels();
            for ch in 0..4 {
                let v = (fb.buf()[ch] * 255.0).round();
                assert!(
                    v >= 254.0,
                    "closed-loop white/alpha channel {ch} at d={d} degraded to {v}"
                );
            }
        }
    }

    // P1-4: Repeated-glyph UI image does not jump in size between d=9 and d=10.
    {
        let (w, h) = (512usize, 384usize);
        let ui = make_repeated_glyph_ui(w, h);
        let b9 = LossyConfig::new(9.0)
            .with_effort(7)
            .with_modular(true)
            .encode(&ui, w as u32, h as u32, PixelLayout::Rgb8)
            .expect("ui d9")
            .len();
        let b10 = LossyConfig::new(10.0)
            .with_effort(7)
            .with_modular(true)
            .encode(&ui, w as u32, h as u32, PixelLayout::Rgb8)
            .expect("ui d10")
            .len();
        assert!(
            b10 <= (b9 as f64 * 1.05) as usize,
            "UI size jumped between d=9 ({b9} B) and d=10 ({b10} B)"
        );

        // P1-6: with_patches(false) actually disables patches on UI image.
        let auto_bytes = LossyConfig::new(1.5)
            .with_effort(7)
            .with_modular(true)
            .encode(&ui, w as u32, h as u32, PixelLayout::Rgb8)
            .expect("ui patches auto");
        let no_patch_bytes = LossyConfig::new(1.5)
            .with_effort(7)
            .with_modular(true)
            .with_patches(false)
            .encode(&ui, w as u32, h as u32, PixelLayout::Rgb8)
            .expect("ui patches off");
        assert_ne!(
            auto_bytes, no_patch_bytes,
            "with_patches(false) must change output on repeated-glyph UI image"
        );
    }

    // P1-6 & P1-8: Unsupported VarDCT-only knobs return InvalidConfig; duplicate alpha returns InvalidInput.
    {
        let (w, h) = (64u32, 64u32);
        let rgb = vec![128u8; (w * h * 3) as usize];
        let rgba = vec![128u8; (w * h * 4) as usize];
        let alpha_plane = vec![255u8; (w * h) as usize];
        for (tag, cfg) in [
            (
                "resampling",
                LossyConfig::new(1.0).with_modular(true).with_resampling(2),
            ),
            (
                "noise",
                LossyConfig::new(1.0).with_modular(true).with_noise(true),
            ),
            (
                "progressive",
                LossyConfig::new(1.0)
                    .with_modular(true)
                    .with_progressive(ProgressiveMode::Spectral),
            ),
            (
                "lf_frame",
                LossyConfig::new(1.0).with_modular(true).with_lf_frame(true),
            ),
            (
                "group_order",
                LossyConfig::new(1.0)
                    .with_modular(true)
                    .with_group_order(Some(1)),
            ),
        ] {
            let res = cfg.encode(&rgb, w, h, PixelLayout::Rgb8);
            assert!(
                matches!(res, Err(ref e) if matches!(e.error(), EncodeError::InvalidConfig { .. })),
                "{tag} should return InvalidConfig, got {res:?}"
            );
        }
        let extra_alpha = [ExtraChannel::from_alpha_buf(&alpha_plane, false)];
        let dup_alpha = LossyConfig::new(1.0)
            .with_modular(true)
            .encode_request(w, h, PixelLayout::Rgba8)
            .with_extra_channels(&extra_alpha)
            .encode(&rgba);
        assert!(
            matches!(dup_alpha, Err(ref e) if matches!(e.error(), EncodeError::InvalidInput { .. })),
            "duplicate alpha extra channel must return InvalidInput, got {dup_alpha:?}"
        );
    }

    // P1-9: Estimate and admission agree on the lossy modular band (< 1 GB for 4K e7).
    {
        let cfg = LossyConfig::new(1.5).with_effort(7).with_modular(true);
        let est = cfg
            .estimate_encode(3840, 2160, PixelLayout::Rgb8)
            .expect("4K estimate");
        let peak_max = cfg
            .estimate_peak_memory_bytes(3840, 2160, PixelLayout::Rgb8)
            .expect("4K peak max");
        assert_eq!(peak_max, est.peak_memory_bytes_max);
        let job = cfg
            .encode_request(3840, 2160, PixelLayout::Rgb8)
            .resolve()
            .expect("4K resolve");
        let admitted = job.admission().estimated_peak_bytes();
        assert!(
            admitted <= peak_max && peak_max < 1_100_000_000,
            "4K e7 estimate/admission out of band: admitted={admitted}, max={peak_max}"
        );
    }

    // P2: Tiny 9x9, 12x12, and 9x1 images stay crisp via closed-loop auto routing.
    {
        for &(w, h) in &[(9usize, 9usize), (12, 12), (9, 1)] {
            let rgb = load_frymire_crop(w as u32, h as u32);
            let ref_f: Vec<f32> = rgb.iter().map(|&b| b as f32 / 255.0).collect();
            let jxl = LossyConfig::new(1.0)
                .with_effort(7)
                .with_modular(true)
                .encode(&rgb, w as u32, h as u32, PixelLayout::Rgb8)
                .expect("tiny auto");
            let dec = verify_three_decoders(&jxl, w, h, &format!("tiny_{w}x{h}"));
            let psnr = psnr_f32(&ref_f, &dec);
            assert!(psnr > 32.0, "tiny {w}x{h} PSNR too low: {psnr:.2} dB");
        }
    }

    // Extra channels (16-bit depth) work identically on both Squeeze and Closed-Loop engines.
    {
        let (w, h) = (96usize, 80usize);
        let rgb = load_frymire_crop(w as u32, h as u32);
        let depth: Vec<u16> = (0..w * h).map(|i| ((i * 37) % 65536) as u16).collect();
        let extras = [ExtraChannel::depth_u16(&depth)];
        for sq in [Some(true), Some(false)] {
            let data = LossyConfig::new(1.5)
                .with_effort(5)
                .with_modular(true)
                .with_modular_squeeze(sq)
                .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
                .with_extra_channels(&extras)
                .encode(&rgb)
                .expect("depth_u16 extra channel");
            verify_three_decoders(&data, w, h, &format!("depth_u16_sq_{sq:?}"));
        }
    }
}
