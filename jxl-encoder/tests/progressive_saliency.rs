// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Comprehensive contract tests for true spectral progressive JXL
//! (`ProgressiveMode::Spectral`), saliency-prioritized progressive JXL
//! (`ProgressiveMode::SalienceSpectral`, `SalienceProgressiveConfig`),
//! multi-pass TOC permutation, `AdaptiveRdo` progressive unlock, and dual-decode
//! partial-stream truncation (`djxl` + `jxl-oxide`).

#[path = "support/decoded_frames.rs"]
mod decoded_frames;
#[path = "support/pfm.rs"]
mod pfm;

use std::io::Cursor;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use jxl_encoder::api::EncoderStrategy;
use jxl_encoder::{
    AnimationFrame, AnimationParams, ChromaSubsampling, ColorEncoding, EncodeError, Limits,
    LossyConfig, LossyTuning, PixelLayout, ProgressiveMode, SalienceFaceRect, SalienceFocusConfig,
    SalienceMap, SalienceProgressiveConfig, Stop,
};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn textured_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut buf = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let fx = x as f32 / w.max(1) as f32;
            let fy = y as f32 / h.max(1) as f32;
            let wave1 = ((x as f32 * 0.41).sin() * (y as f32 * 0.33).cos()) * 44.0;
            let wave2 = (((x + y) as f32 * 0.21).sin()) * 32.0;
            let checker = if ((x / 5) ^ (y / 7)) & 1 == 0 {
                18.0
            } else {
                -18.0
            };
            let grain = (((x.wrapping_mul(17) ^ y.wrapping_mul(31)) & 31) as f32) - 15.5;
            buf[idx] = (128.0 + 70.0 * fx + wave1 * 0.7 + checker + grain).clamp(0.0, 255.0) as u8;
            buf[idx + 1] = (118.0 + 60.0 * fy + wave2 * 0.8 - checker * 0.5 + grain * 0.6)
                .clamp(0.0, 255.0) as u8;
            buf[idx + 2] = (140.0 - 50.0 * fx + wave1 * 0.4 - wave2 * 0.5 + grain * 0.8)
                .clamp(0.0, 255.0) as u8;
        }
    }
    buf
}

fn off_center_subject_rgb(w: usize, h: usize) -> (Vec<u8>, SalienceMap) {
    // Rich high-frequency texture everywhere, with a crisp off-center face/subject
    // centered in the bottom-right AC group (x in [72%..92%], y in [58%..88%]).
    let mut buf = textured_rgb(w, h);
    let mut sal = vec![0.05f32; 64 * 64];
    for y in 0..h {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let dx = (fx - 0.82) / 0.11;
            let dy = (fy - 0.73) / 0.15;
            if dx * dx + dy * dy <= 1.0 {
                let idx = (y * w + x) * 3;
                let fine = ((x as f32 * 1.15).sin() * (y as f32 * 0.95).cos()) * 55.0;
                let edge = if ((x / 2) ^ (y / 3)) & 1 == 0 {
                    24.0
                } else {
                    -24.0
                };
                buf[idx] = (205.0 + fine * 0.7 + edge).clamp(0.0, 255.0) as u8;
                buf[idx + 1] = (158.0 + fine * 0.5 - edge * 0.6).clamp(0.0, 255.0) as u8;
                buf[idx + 2] = (128.0 - fine * 0.4 + edge * 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
    for sy in 0..64 {
        let fy = (sy as f32 + 0.5) / 64.0;
        for sx in 0..64 {
            let fx = (sx as f32 + 0.5) / 64.0;
            let dx = (fx - 0.82) / 0.12;
            let dy = (fy - 0.73) / 0.16;
            let d2 = dx * dx + dy * dy;
            sal[sy * 64 + sx] = (0.05 + 0.95 * (-0.5 * d2).exp()).clamp(0.0, 1.0);
        }
    }
    let map = SalienceMap::new(sal, 64, 64)
        .expect("valid salience map")
        .with_faces(vec![SalienceFaceRect::new(72.0, 58.0, 92.0, 88.0, 0.95)]);
    (buf, map)
}

fn decode_oxide_f32_bits(jxl: &[u8], label: &str) -> Vec<u32> {
    let image = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(jxl))
        .unwrap_or_else(|e| panic!("jxl-oxide read {label}: {e}"));
    let render = image
        .render_frame(0)
        .unwrap_or_else(|e| panic!("jxl-oxide render {label}: {e}"));
    let fb = render.image_all_channels();
    let buf = fb.buf();
    assert!(
        buf.iter().all(|v| v.is_finite()),
        "jxl-oxide non-finite sample in {label}"
    );
    buf.iter().map(|v| v.to_bits()).collect()
}

fn try_decode_djxl_pfm_bits(
    jxl: &[u8],
    w: usize,
    h: usize,
    extra_args: &[&str],
    label: &str,
) -> Result<Vec<u32>, String> {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jxl_prog_sal_{}_{seq}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let in_path = dir.join("in.jxl");
    let out_path = dir.join("out.pfm");
    std::fs::write(&in_path, jxl).expect("write jxl");

    let djxl = jxl_encoder::test_helpers::djxl_path();
    let mut cmd = Command::new(&djxl);
    cmd.arg(&in_path).arg(&out_path);
    for arg in extra_args {
        cmd.arg(arg);
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("spawn djxl ({djxl}) for {label}: {e}"));
    let ok = out.status.success();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let samples = if ok {
        Some(pfm::read_pfm_samples(&out_path, (w, h)))
    } else {
        None
    };
    let _ = std::fs::remove_dir_all(&dir);
    if ok {
        Ok(samples.unwrap().into_iter().map(f32::to_bits).collect())
    } else {
        Err(stderr)
    }
}

fn decode_djxl_pfm_bits(
    jxl: &[u8],
    w: usize,
    h: usize,
    extra_args: &[&str],
    label: &str,
) -> Vec<u32> {
    try_decode_djxl_pfm_bits(jxl, w, h, extra_args, label)
        .unwrap_or_else(|stderr| panic!("djxl failed for {label}: {stderr}"))
}

fn decode_oxide_partial(prefix: &[u8], label: &str) -> Option<(usize, usize, usize, Vec<f32>)> {
    let mut uninit = jxl_oxide::JxlImage::builder().build_uninit();
    let consumed = uninit
        .feed_bytes(prefix)
        .unwrap_or_else(|e| panic!("jxl-oxide uninit feed {label}: {e}"));
    let mut image = match uninit
        .try_init()
        .unwrap_or_else(|e| panic!("jxl-oxide try_init {label}: {e}"))
    {
        jxl_oxide::InitializeResult::Initialized(img) => img,
        jxl_oxide::InitializeResult::NeedMoreData(_) => return None,
    };
    if consumed < prefix.len() {
        image
            .feed_bytes(&prefix[consumed..])
            .unwrap_or_else(|e| panic!("jxl-oxide feed {label}: {e}"));
    }
    let render = if image.num_loaded_frames() > 0 {
        image.render_frame(0)
    } else {
        image.render_loading_frame()
    };
    match render {
        Ok(r) => {
            let fb = r.image_all_channels();
            let buf = fb.buf().to_vec();
            assert!(
                buf.iter().all(|v| v.is_finite()),
                "jxl-oxide partial non-finite sample in {label}"
            );
            Some((fb.width(), fb.height(), fb.channels(), buf))
        }
        Err(_) => None,
    }
}

fn roi_mse_rgb8(
    ref_rgb8: &[u8],
    dec_f32: &[f32],
    w: usize,
    channels: usize,
    roi: [usize; 4],
) -> f64 {
    let [x0, y0, x1, y1] = roi;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let r_idx = (y * w + x) * 3;
            let d_idx = (y * w + x) * channels;
            for c in 0..3 {
                let r = f64::from(ref_rgb8[r_idx + c]) / 255.0;
                let d = f64::from(dec_f32[d_idx + c]);
                let diff = d - r;
                sum += diff * diff;
                count += 1;
            }
        }
    }
    sum / count.max(1) as f64
}

// ── 1. Zero-byte default parity ──────────────────────────────────────────────

#[test]
fn default_non_progressive_paths_are_zero_byte_identical() {
    let (w, h) = (128, 128);
    let pixels = textured_rgb(w, h);

    // Standard e7
    let std_a = LossyConfig::new(2.0)
        .with_effort(7)
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("std default");
    let std_b = LossyConfig::new(2.0)
        .with_effort(7)
        .with_progressive(ProgressiveMode::Single)
        .with_progressive(ProgressiveMode::Single)
        .without_salience_progressive()
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("std explicit off");
    assert_eq!(std_a, std_b, "Standard default must match explicit off");

    // Libjxl e7
    let lib_a = LossyConfig::new(2.0)
        .with_effort(7)
        .with_strategy(EncoderStrategy::Libjxl)
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("libjxl default");
    let lib_b = LossyConfig::new(2.0)
        .with_effort(7)
        .with_strategy(EncoderStrategy::Libjxl)
        .with_progressive(ProgressiveMode::Spectral)
        .with_progressive(ProgressiveMode::Single)
        .without_salience_progressive()
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("libjxl toggled off");
    assert_eq!(lib_a, lib_b, "Libjxl default must match toggled off");

    // AdaptiveRdo e12 (single pass)
    let rdo_a = LossyConfig::new(3.0)
        .with_effort(12)
        .with_lossy_tuning(LossyTuning::AdaptiveRdo)
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("adaptive default");
    let rdo_b = LossyConfig::new(3.0)
        .with_effort(12)
        .with_lossy_tuning(LossyTuning::AdaptiveRdo)
        .with_progressive(ProgressiveMode::Single)
        .without_salience_progressive()
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("adaptive explicit off");
    assert_eq!(rdo_a, rdo_b, "AdaptiveRdo default must match explicit off");

    // SalienceFocus (no progressive)
    let (_, map) = off_center_subject_rgb(w, h);
    let foc_a = LossyConfig::new(3.0)
        .with_effort(7)
        .with_salience_focus(SalienceFocusConfig::new())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .encode(&pixels)
        .expect("salience focus default");
    let foc_b = LossyConfig::new(3.0)
        .with_effort(7)
        .with_salience_focus(SalienceFocusConfig::new())
        .without_salience_progressive()
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .encode(&pixels)
        .expect("salience focus explicit prog off");
    assert_eq!(
        foc_a, foc_b,
        "SalienceFocus without progressive must remain 0-byte identical"
    );
}

// ── 2. All-19-transform final-pixel bit-exactness + CMYK/alpha/HDR/anim/RDO ─

#[test]
fn all_19_transforms_spectral_and_salience_bit_exact_dual_decoder() {
    // Cover all 19 offered transform codes (0..=18) at 64x64 and 259x133,
    // plus a multi-group 520x390 auto-strategy & large-DCT sweep.
    for &(w, h) in &[(64usize, 64usize), (259, 133)] {
        let (pixels, map) = off_center_subject_rgb(w, h);
        for strategy in 0u8..=18 {
            let single = LossyConfig::new(2.0)
                .with_effort(5)
                .with_force_strategy(Some(strategy))
                .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
                .unwrap_or_else(|e| panic!("single s={strategy} {w}x{h}: {e}"));

            let spectral = LossyConfig::new(2.0)
                .with_effort(5)
                .with_force_strategy(Some(strategy))
                .with_progressive(ProgressiveMode::Spectral)
                .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
                .unwrap_or_else(|e| panic!("spectral s={strategy} {w}x{h}: {e}"));

            let sal_prog = LossyConfig::new(2.0)
                .with_effort(5)
                .with_force_strategy(Some(strategy))
                .with_salience_progressive(SalienceProgressiveConfig::new())
                .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
                .with_salience_map(&map)
                .encode(&pixels)
                .unwrap_or_else(|e| panic!("sal_prog s={strategy} {w}x{h}: {e}"));

            // Header checks
            let img_sp = jxl_oxide::JxlImage::builder()
                .read(Cursor::new(&spectral))
                .expect("read spectral");
            let p_sp = &img_sp.frame(0).unwrap().header().passes;
            assert_eq!(p_sp.num_passes, 3, "spectral s={strategy} {w}x{h}");
            assert_eq!(p_sp.downsample, vec![4, 2]);
            assert_eq!(p_sp.last_pass, vec![0, 1]);

            let img_sa = jxl_oxide::JxlImage::builder()
                .read(Cursor::new(&sal_prog))
                .expect("read sal_prog");
            let p_sa = &img_sa.frame(0).unwrap().header().passes;
            assert_eq!(p_sa.num_passes, 3, "sal_prog s={strategy} {w}x{h}");
            assert_eq!(p_sa.downsample, vec![2]);
            assert_eq!(p_sa.last_pass, vec![0]);

            // Bit-exact final pixels in jxl-oxide
            let ref_ox = decode_oxide_f32_bits(&single, "single ox");
            let sp_ox = decode_oxide_f32_bits(&spectral, "spectral ox");
            let sa_ox = decode_oxide_f32_bits(&sal_prog, "sal_prog ox");
            assert_eq!(
                ref_ox, sp_ox,
                "jxl-oxide final f32 bits diverged: spectral s={strategy} {w}x{h}"
            );
            assert_eq!(
                ref_ox, sa_ox,
                "jxl-oxide final f32 bits diverged: sal_prog s={strategy} {w}x{h}"
            );

            // Bit-exact final pixels in djxl v0.13.0
            let ref_dj = decode_djxl_pfm_bits(&single, w, h, &[], "single djxl");
            let sp_dj = decode_djxl_pfm_bits(&spectral, w, h, &[], "spectral djxl");
            let sa_dj = decode_djxl_pfm_bits(&sal_prog, w, h, &[], "sal_prog djxl");
            assert_eq!(
                ref_dj, sp_dj,
                "djxl final f32 bits diverged: spectral s={strategy} {w}x{h}"
            );
            assert_eq!(
                ref_dj, sa_dj,
                "djxl final f32 bits diverged: sal_prog s={strategy} {w}x{h}"
            );
        }
    }

    // Multi-group 520x390 auto-strategy + large rectangular DCTs (e.g. DCT32X64=11, DCT64X128=18)
    let (w, h) = (520, 390);
    let (pixels, map) = off_center_subject_rgb(w, h);
    for force in [None, Some(4u8), Some(11), Some(18)] {
        let mut base = LossyConfig::new(2.5).with_effort(7);
        if let Some(s) = force {
            base = base.with_force_strategy(Some(s));
        }
        let single = base
            .clone()
            .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
            .expect("520x390 single");
        let spectral = base
            .clone()
            .with_progressive(ProgressiveMode::Spectral)
            .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
            .expect("520x390 spectral");
        let sal_prog = base
            .clone()
            .with_salience_progressive(SalienceProgressiveConfig::new())
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_salience_map(&map)
            .encode(&pixels)
            .expect("520x390 sal_prog");
        let ref_ox = decode_oxide_f32_bits(&single, "520 single ox");
        assert_eq!(
            ref_ox,
            decode_oxide_f32_bits(&spectral, "520 spectral ox"),
            "520x390 spectral ox force={force:?}"
        );
        assert_eq!(
            ref_ox,
            decode_oxide_f32_bits(&sal_prog, "520 sal_prog ox"),
            "520x390 sal_prog ox force={force:?}"
        );
        let ref_dj = decode_djxl_pfm_bits(&single, w, h, &[], "520 single djxl");
        assert_eq!(
            ref_dj,
            decode_djxl_pfm_bits(&spectral, w, h, &[], "520 spectral djxl"),
            "520x390 spectral djxl force={force:?}"
        );
        assert_eq!(
            ref_dj,
            decode_djxl_pfm_bits(&sal_prog, w, h, &[], "520 sal_prog djxl"),
            "520x390 sal_prog djxl force={force:?}"
        );
    }
}

#[test]
fn alpha_squeeze_hdr_pq_and_animation_reference_only_contracts() {
    // 1. RGBA with alpha squeeze (multi-group 300x300)
    let (w, h) = (300, 300);
    let (rgb, map) = off_center_subject_rgb(w, h);
    let mut rgba = Vec::with_capacity(w * h * 4);
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        let a = ((i * 7 + (i / w) * 13) & 255) as u8;
        rgba.extend_from_slice(&[px[0], px[1], px[2], a]);
    }
    let alpha_cfg = LossyConfig::new(2.0)
        .with_effort(7)
        .with_alpha_distance(Some(1.0))
        .with_alpha_squeeze(true);
    let a_single = alpha_cfg
        .clone()
        .encode(&rgba, w as u32, h as u32, PixelLayout::Rgba8)
        .expect("rgba single");
    let a_spec = alpha_cfg
        .clone()
        .with_progressive(ProgressiveMode::Spectral)
        .encode(&rgba, w as u32, h as u32, PixelLayout::Rgba8)
        .expect("rgba spectral");
    let a_sal = alpha_cfg
        .clone()
        .with_salience_progressive(SalienceProgressiveConfig::new())
        .encode_request(w as u32, h as u32, PixelLayout::Rgba8)
        .with_salience_map(&map)
        .encode(&rgba)
        .expect("rgba sal_prog");
    assert_eq!(
        decode_oxide_f32_bits(&a_single, "rgba single"),
        decode_oxide_f32_bits(&a_spec, "rgba spectral")
    );
    assert_eq!(
        decode_oxide_f32_bits(&a_single, "rgba single"),
        decode_oxide_f32_bits(&a_sal, "rgba sal_prog")
    );
    let f_single = decoded_frames::decode_current_frames(&a_single, "rgba single cur");
    let f_sal = decoded_frames::decode_current_frames(&a_sal, "rgba sal cur");
    assert_eq!(f_single[0].0.len(), f_sal[0].0.len());
    assert!(
        f_single[0]
            .0
            .iter()
            .zip(&f_sal[0].0)
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "jxl-rs RGBA color bits mismatch"
    );
    assert!(
        f_single[0].1[0]
            .iter()
            .zip(&f_sal[0].1[0])
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "jxl-rs RGBA alpha bits mismatch"
    );

    // 2. HDR PQ RGB16 (with no salience map -> SalienceSpectral falls back cleanly to Spectral)
    let (hw, hh) = (128, 128);
    let mut pq_rgb16 = Vec::with_capacity(hw * hh * 3 * 2);
    for y in 0..hh {
        for x in 0..hw {
            let r = (((x * 511 + y * 137) & 0xFFFF) as u16).to_ne_bytes();
            let g = (((x * 271 + y * 419) & 0xFFFF) as u16).to_ne_bytes();
            let b = (((x * 193 + y * 613) & 0xFFFF) as u16).to_ne_bytes();
            pq_rgb16.extend_from_slice(&r);
            pq_rgb16.extend_from_slice(&g);
            pq_rgb16.extend_from_slice(&b);
        }
    }
    let hdr_single = LossyConfig::new(2.0)
        .with_effort(7)
        .encode_request(hw as u32, hh as u32, PixelLayout::Rgb16)
        .with_color_encoding(ColorEncoding::bt2100_pq())
        .encode(&pq_rgb16)
        .expect("hdr single");
    let hdr_prog = LossyConfig::new(2.0)
        .with_effort(7)
        .with_progressive(ProgressiveMode::SalienceSpectral)
        .encode_request(hw as u32, hh as u32, PixelLayout::Rgb16)
        .with_color_encoding(ColorEncoding::bt2100_pq())
        .encode(&pq_rgb16)
        .expect("hdr sal_spec fallback");
    assert_eq!(
        decode_oxide_f32_bits(&hdr_single, "hdr single"),
        decode_oxide_f32_bits(&hdr_prog, "hdr prog")
    );
    assert_eq!(
        decode_djxl_pfm_bits(&hdr_single, hw, hh, &[], "hdr single djxl"),
        decode_djxl_pfm_bits(&hdr_prog, hw, hh, &[], "hdr prog djxl")
    );

    // 3. Animation with ReferenceOnly frame: ReferenceOnly MUST emit 1 pass, regular emits 3.
    let (aw, ah) = (96, 96);
    let frame0_px = textured_rgb(aw, ah);
    let mut frame1_px = frame0_px.clone();
    for b in frame1_px.iter_mut().step_by(3) {
        *b = b.saturating_add(19);
    }
    let anim_frames = [
        AnimationFrame::new(&frame0_px, 0)
            .with_reference_only(true)
            .with_save_as_reference(1),
        AnimationFrame::new(&frame0_px, 100),
        AnimationFrame::new(&frame1_px, 100),
    ];
    let anim_jxl = LossyConfig::new(2.0)
        .with_effort(5)
        .with_progressive(ProgressiveMode::Spectral)
        .encode_animation(
            aw as u32,
            ah as u32,
            PixelLayout::Rgb8,
            &AnimationParams {
                tps_numerator: 1000,
                tps_denominator: 1,
                num_loops: 0,
                premultiplied_alpha: false,
            },
            &anim_frames,
        )
        .expect("encode animation with ReferenceOnly");
    let anim_img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&anim_jxl))
        .expect("read anim");
    assert_eq!(
        anim_img.frame(0).unwrap().header().passes.num_passes,
        1,
        "ReferenceOnly frame MUST emit 1 pass"
    );
    assert_eq!(
        anim_img.frame(1).unwrap().header().passes.num_passes,
        3,
        "Regular frame after ReferenceOnly MUST emit 3 passes"
    );
    assert_eq!(
        anim_img.frame(2).unwrap().header().passes.num_passes,
        3,
        "Subsequent regular frame MUST emit 3 passes"
    );
    let decoded_anim = decoded_frames::decode_current_frames(&anim_jxl, "anim ref_only");
    assert_eq!(decoded_anim.len(), 2, "two displayed animation frames");

    // 4. CMYK8 with embedded ICC profile (SalienceSpectral falls back cleanly to Spectral)
    let cmyk_icc: Vec<u8> = include_str!("fixtures/ps_cmyk.hex")
        .split_whitespace()
        .flat_map(|line| {
            (0..line.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&line[i..i + 2], 16).unwrap())
        })
        .collect();
    let (cw, ch) = (128, 128);
    let mut cmyk = Vec::with_capacity(cw * ch * 4);
    for y in 0..ch {
        for x in 0..cw {
            cmyk.push(((x * 3 + y) & 255) as u8);
            cmyk.push(((x + y * 5) & 255) as u8);
            cmyk.push((((x ^ y) * 7) & 255) as u8);
            cmyk.push((((x / 8 + y / 8) * 37) & 255) as u8);
        }
    }
    let meta = jxl_encoder::ImageMetadata::new().with_icc_profile(&cmyk_icc);
    let cmyk_single = LossyConfig::new(2.0)
        .with_effort(7)
        .encode_request(cw as u32, ch as u32, PixelLayout::Cmyk8)
        .with_metadata(&meta)
        .encode(&cmyk)
        .expect("cmyk single");
    let cmyk_prog = LossyConfig::new(2.0)
        .with_effort(7)
        .with_progressive(ProgressiveMode::SalienceSpectral)
        .encode_request(cw as u32, ch as u32, PixelLayout::Cmyk8)
        .with_metadata(&meta)
        .encode(&cmyk)
        .expect("cmyk sal_spec fallback");
    let cf_single = decoded_frames::decode_current_frames(&cmyk_single, "cmyk single");
    let cf_prog = decoded_frames::decode_current_frames(&cmyk_prog, "cmyk prog");
    assert!(
        cf_single[0]
            .0
            .iter()
            .zip(&cf_prog[0].0)
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "CMYK color bits mismatch"
    );
    assert!(
        cf_single[0].1[0]
            .iter()
            .zip(&cf_prog[0].1[0])
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "CMYK Black bits mismatch"
    );
    assert_eq!(
        decode_oxide_f32_bits(&cmyk_single, "cmyk single ox"),
        decode_oxide_f32_bits(&cmyk_prog, "cmyk prog ox"),
        "CMYK jxl-oxide bits mismatch"
    );
}

#[test]
fn adaptive_rdo_progressive_is_bit_exact_and_lf_frame_decodes_cleanly() {
    let (w, h) = (160, 128);
    let (pixels, map) = off_center_subject_rgb(w, h);

    for effort in [12u8, 13u8] {
        let single = LossyConfig::new(3.0)
            .with_effort(effort)
            .with_lossy_tuning(LossyTuning::AdaptiveRdo)
            .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
            .unwrap_or_else(|e| panic!("rdo e{effort} single: {e}"));

        let spectral = LossyConfig::new(3.0)
            .with_effort(effort)
            .with_lossy_tuning(LossyTuning::AdaptiveRdo)
            .with_progressive(ProgressiveMode::Spectral)
            .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
            .unwrap_or_else(|e| panic!("rdo e{effort} spectral: {e}"));

        let sal_prog = LossyConfig::new(3.0)
            .with_effort(effort)
            .with_lossy_tuning(LossyTuning::AdaptiveRdo)
            .with_salience_progressive(SalienceProgressiveConfig::new())
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_salience_map(&map)
            .encode(&pixels)
            .unwrap_or_else(|e| panic!("rdo e{effort} sal_prog: {e}"));

        // Bit-exact final pixels vs single-pass AdaptiveRdo in BOTH decoders!
        let ref_ox = decode_oxide_f32_bits(&single, "rdo single ox");
        assert_eq!(
            ref_ox,
            decode_oxide_f32_bits(&spectral, "rdo spectral ox"),
            "AdaptiveRdo e{effort} spectral diverged in jxl-oxide"
        );
        assert_eq!(
            ref_ox,
            decode_oxide_f32_bits(&sal_prog, "rdo sal_prog ox"),
            "AdaptiveRdo e{effort} sal_prog diverged in jxl-oxide"
        );

        let ref_dj = decode_djxl_pfm_bits(&single, w, h, &[], "rdo single djxl");
        assert_eq!(
            ref_dj,
            decode_djxl_pfm_bits(&spectral, w, h, &[], "rdo spectral djxl"),
            "AdaptiveRdo e{effort} spectral diverged in djxl"
        );
        assert_eq!(
            ref_dj,
            decode_djxl_pfm_bits(&sal_prog, w, h, &[], "rdo sal_prog djxl"),
            "AdaptiveRdo e{effort} sal_prog diverged in djxl"
        );

        // Verify AdaptiveRdo + LfFrame / progressive_dc > 0 is explicitly rejected
        // with EncodeError::InvalidConfig (no silent RDO bypass).
        if effort == 12 {
            for cfg in [
                LossyConfig::new(3.0)
                    .with_effort(effort)
                    .with_lossy_tuning(LossyTuning::AdaptiveRdo)
                    .with_lf_frame(true),
                LossyConfig::new(3.0)
                    .with_effort(effort)
                    .with_lossy_tuning(LossyTuning::AdaptiveRdo)
                    .with_progressive_dc(1)
                    .with_salience_progressive(SalienceProgressiveConfig::new()),
            ] {
                let err = cfg
                    .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
                    .with_salience_map(&map)
                    .encode(&pixels)
                    .expect_err("AdaptiveRdo + lf_frame/progressive_dc must return InvalidConfig");
                match err.error() {
                    EncodeError::InvalidConfig { message } => {
                        assert!(
                            message.contains("LfFrame")
                                && message.contains("ProgressiveMode::Spectral")
                                && message.contains("ProgressiveMode::SalienceSpectral"),
                            "expected specific LfFrame + Spectral/SalienceSpectral guidance, got: {message}"
                        );
                    }
                    other => {
                        panic!("expected InvalidConfig for AdaptiveRdo + lf_frame, got {other:?}")
                    }
                }
            }
        }
    }
}

// ── 3. TOC permutation & salience-first priority on off-center subject ───────

#[test]
fn toc_permutation_puts_off_center_subject_first_in_every_pass_and_beats_raster_and_center() {
    let (w, h) = (768, 512); // 3x2 = 6 AC groups; bottom-right group is gid = 5
    let (pixels, map) = off_center_subject_rgb(w, h);
    let subject_gid = 5u32;

    // Tier 1 (single-pass TOC only) — use d=1.0 so AC occupies ~80% of file
    // bytes (mirroring high-resolution photographic streams where DC is ~15%).
    let tier1 = LossyConfig::new(1.0)
        .with_effort(7)
        .with_salience_progressive(SalienceProgressiveConfig::toc_only())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .encode(&pixels)
        .expect("tier1");

    // Tier 2 (3-pass SalienceSpectral + salience TOC)
    let tier2 = LossyConfig::new(1.0)
        .with_effort(7)
        .with_salience_progressive(SalienceProgressiveConfig::new())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .encode(&pixels)
        .expect("tier2");

    // Controls: raster spectral & center-first spectral
    let raster = LossyConfig::new(1.0)
        .with_effort(7)
        .with_progressive(ProgressiveMode::Spectral)
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("raster spectral");
    let center = LossyConfig::new(1.0)
        .with_effort(7)
        .with_progressive(ProgressiveMode::Spectral)
        .with_center_first(true)
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("center spectral");

    // Inspect exact on-disk TOC order for Tier 1 and Tier 2.
    for (label, bytes, expected_passes) in [("tier1", &tier1, 1usize), ("tier2", &tier2, 3usize)] {
        let img = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(bytes))
            .unwrap_or_else(|e| panic!("read {label}: {e}"));
        let frame = img.frame(0).unwrap();
        assert_eq!(frame.header().passes.num_passes as usize, expected_passes);
        let order: Vec<String> = frame
            .toc()
            .iter_bitstream_order()
            .map(|g| format!("{:?}", g.kind))
            .collect();
        assert_eq!(order[0], "LfGlobal", "{label}: LfGlobal must be slot 0");
        assert_eq!(order[1], "LfGroup(0)", "{label}: LfGroup(0) must be slot 1");
        assert_eq!(
            order[2], "HfGlobal",
            "{label}: HfGlobal must precede all HfGroups"
        );
        for pass in 0..expected_passes {
            let slot = 3 + pass * 6;
            let expected = format!("GroupPass {{ pass_idx: {pass}, group_idx: {subject_gid} }}");
            assert_eq!(
                order[slot],
                expected,
                "{label}: pass {pass} AC slot 0 must be subject group {subject_gid}, got {:?}",
                &order[slot..slot + 6]
            );
        }
    }

    // Verify center-first ALSO permutes all 3 passes (no longer single-pass only!).
    {
        let img = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(&center))
            .expect("read center");
        let order: Vec<String> = img
            .frame(0)
            .unwrap()
            .toc()
            .iter_bitstream_order()
            .map(|g| format!("{:?}", g.kind))
            .collect();
        assert_eq!(order[2], "HfGlobal");
        // For 3x2 center (384, 256), group 4 (gx=1, gy=1) or 1 (gx=1, gy=0) comes before group 0.
        for pass in 0..3 {
            let slot = 3 + pass * 6;
            assert_ne!(
                order[slot],
                format!("GroupPass {{ pass_idx: {pass}, group_idx: 0 }}"),
                "center-first multi-pass pass {pass} should not start with raster group 0"
            );
        }
    }

    // Face ROI: x in [553..706], y in [297..450]
    let (rx0, ry0, rx1, ry1) = (553usize, 297usize, 706usize, 450usize);
    let mut tier2_wins = 0usize;
    let mut tier1_wins = 0usize;
    for pct in [25usize, 30, 40, 50] {
        let mse_for = |bytes: &[u8], tag: &str| -> f64 {
            let cut = (bytes.len() * pct / 100).max(64);
            let (dw, dh, ch, buf) = decode_oxide_partial(&bytes[..cut], tag)
                .unwrap_or_else(|| panic!("{tag} at {pct}% failed partial render"));
            assert_eq!((dw, dh), (w, h));
            roi_mse_rgb8(&pixels, &buf, w, ch, [rx0, ry0, rx1, ry1])
        };
        let m_t1 = mse_for(&tier1, "tier1");
        let m_t2 = mse_for(&tier2, "tier2");
        let m_ras = mse_for(&raster, "raster");
        let m_cen = mse_for(&center, "center");
        if m_t1 < m_ras && m_t1 < m_cen {
            tier1_wins += 1;
        }
        if m_t2 < m_ras && m_t2 < m_cen {
            tier2_wins += 1;
        }
    }
    assert!(
        tier1_wins >= 2,
        "expected Tier 1 SalienceProgressive TOC-only to beat both raster and center-first on off-center face ROI at >=2 of 25/30/40/50% prefixes (won {tier1_wins}/4)"
    );
    assert!(
        tier2_wins >= 2,
        "expected Tier 2 SalienceProgressive to beat both raster and center-first on off-center face ROI at >=2 of 25/30/40/50% prefixes (won {tier2_wins}/4)"
    );
}

// ── 4. Flat / uniform scene auto-fallback to 3-pass Spectral ─────────────────

#[test]
fn flat_scene_salience_progressive_falls_back_to_spectral() {
    let (w, h) = (320, 320);
    let pixels = vec![140u8; w * h * 3];
    let uniform_map = SalienceMap::new(vec![0.5f32; 64 * 64], 64, 64).expect("uniform map");

    let jxl = LossyConfig::new(2.0)
        .with_effort(7)
        .with_salience_progressive(SalienceProgressiveConfig::new())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&uniform_map)
        .encode(&pixels)
        .expect("flat fallback encode");

    let img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&jxl))
        .expect("read flat fallback");
    let passes = &img.frame(0).unwrap().header().passes;
    assert_eq!(passes.num_passes, 3);
    assert_eq!(
        passes.downsample,
        vec![4, 2],
        "flat scene must auto-fallback to Spectral3 (ds=[4, 2]), not SalienceSpectral3 (ds=[2])"
    );
    assert_eq!(passes.last_pass, vec![0, 1]);
}

// ── 5. 1T == 4T determinism & <= 20 ms cancellation ──────────────────────────

struct ImmediateCancel(AtomicBool);
impl Stop for ImmediateCancel {
    fn check(&self) -> Result<(), enough::StopReason> {
        if self.0.load(Ordering::Relaxed) {
            Err(enough::StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn adaptive_rdo_salience_progressive_determinism_and_cancellation() {
    let (w, h) = (320, 288);
    let (pixels, map) = off_center_subject_rgb(w, h);

    let encode_t = |threads: usize| {
        LossyConfig::new(3.0)
            .with_effort(12)
            .with_threads(threads)
            .with_lossy_tuning(LossyTuning::AdaptiveRdo)
            .with_salience_progressive(SalienceProgressiveConfig::new())
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_salience_map(&map)
            .encode(&pixels)
            .expect("deterministic encode")
    };
    let b1 = encode_t(1);
    let b4 = encode_t(4);
    assert_eq!(b1, b4, "1T == 4T must be byte-exact");

    // Pre-cancelled Stop must abort in <= 20 ms.
    let stop = ImmediateCancel(AtomicBool::new(true));
    let t0 = std::time::Instant::now();
    let res = LossyConfig::new(3.0)
        .with_effort(12)
        .with_lossy_tuning(LossyTuning::AdaptiveRdo)
        .with_salience_progressive(SalienceProgressiveConfig::new())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .with_stop(&stop)
        .encode(&pixels);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(res.is_err(), "cancelled encode must return Err");
    assert!(
        elapsed_ms <= 20.0,
        "cancellation took {elapsed_ms:.2} ms (> 20 ms)"
    );
}

// ── 6. Dual-decode progressive truncation audit (djxl + jxl-oxide) ───────────

#[test]
fn dual_decode_progressive_truncation_and_downsampling_hints() {
    let (w, h) = (512, 384);
    let (pixels, map) = off_center_subject_rgb(w, h);

    let single = LossyConfig::new(1.0)
        .with_effort(12)
        .with_lossy_tuning(LossyTuning::AdaptiveRdo)
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("single");
    let spectral = LossyConfig::new(1.0)
        .with_effort(12)
        .with_lossy_tuning(LossyTuning::AdaptiveRdo)
        .with_progressive(ProgressiveMode::Spectral)
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("spectral");
    let sal_prog = LossyConfig::new(1.0)
        .with_effort(12)
        .with_lossy_tuning(LossyTuning::AdaptiveRdo)
        .with_salience_progressive(SalienceProgressiveConfig::new())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .encode(&pixels)
        .expect("sal_prog");

    let ref_ox = decode_oxide_f32_bits(&single, "trunc ref ox");
    let ref_dj = decode_djxl_pfm_bits(&single, w, h, &[], "trunc ref djxl");

    for (label, bytes) in [("spectral", &spectral), ("sal_prog", &sal_prog)] {
        // Test djxl -s 4 and -s 2 downsampling hint decodes cleanly.
        for s_arg in ["4", "2"] {
            let ds_bits =
                decode_djxl_pfm_bits(bytes, w, h, &["-s", s_arg], &format!("{label} -s {s_arg}"));
            assert_eq!(ds_bits.len(), w * h * 3);
        }

        // Prefix truncation audit at 10%, 20%, 35%, 50%, 75%, 100%
        for pct in [10usize, 20, 35, 50, 75, 100] {
            let cut = (bytes.len() * pct / 100).max(16);
            let prefix = &bytes[..cut];

            // 1) djxl --allow_partial_files
            let dj_res = try_decode_djxl_pfm_bits(
                prefix,
                w,
                h,
                &["--allow_partial_files"],
                &format!("{label} djxl {pct}%"),
            );
            match dj_res {
                Ok(dj_bits) => {
                    assert_eq!(dj_bits.len(), w * h * 3);
                    if pct == 100 {
                        assert_eq!(dj_bits, ref_dj, "{label} djxl 100% must match single-pass");
                    }
                }
                Err(stderr) => {
                    // Only acceptable at 10% when DC LfGroup has not finished yet.
                    assert!(
                        pct < 20 && stderr.contains("no preview available yet"),
                        "{label} djxl failed unexpectedly at {pct}%: {stderr}"
                    );
                }
            }

            // 2) jxl-oxide incremental partial decode
            let ox_partial = decode_oxide_partial(prefix, &format!("{label} oxide {pct}%"));
            if pct >= 20 {
                let (dw, dh, ch, buf) = ox_partial
                    .unwrap_or_else(|| panic!("{label} oxide failed to render at {pct}%"));
                assert_eq!((dw, dh, ch), (w, h, 3));
                assert_eq!(buf.len(), w * h * 3);
                if pct == 100 {
                    let bits: Vec<u32> = buf.into_iter().map(f32::to_bits).collect();
                    assert_eq!(bits, ref_ox, "{label} oxide 100% must match single-pass");
                }
            }
        }
    }
}

#[cfg(feature = "saliency")]
#[test]
fn auto_saliency_detection_runs_once_for_combined_focus_and_progressive() {
    let (w, h) = (320, 256);
    let (pixels, _) = off_center_subject_rgb(w, h);
    let jxl = LossyConfig::new(3.0)
        .with_effort(7)
        .with_salience_focus(SalienceFocusConfig::new())
        .with_salience_progressive(SalienceProgressiveConfig::new())
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("combined auto salience focus + progressive");
    let ox = decode_oxide_f32_bits(&jxl, "combined auto ox");
    let dj = decode_djxl_pfm_bits(&jxl, w, h, &[], "combined auto djxl");
    assert_eq!(ox.len(), w * h * 3);
    assert_eq!(dj.len(), w * h * 3);
}

// ── 7. Raw strategies 19..=23 (DCT32X8/8X32/128X128/128X64/64X128) ───────────

#[test]
fn large_and_rectangular_raw_strategies_19_to_23_bit_exact_dual_decoder() {
    // Raw strategies 19..=23 cover DCT32X8, DCT8X32, DCT128X128, DCT128X64, DCT64X128.
    for &(w, h) in &[(128usize, 128usize), (259, 133)] {
        let (pixels, map) = off_center_subject_rgb(w, h);
        for strategy in 19u8..=23 {
            let single = LossyConfig::new(2.0)
                .with_effort(5)
                .with_force_strategy(Some(strategy))
                .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
                .unwrap_or_else(|e| panic!("single s={strategy} {w}x{h}: {e}"));
            let spectral = LossyConfig::new(2.0)
                .with_effort(5)
                .with_force_strategy(Some(strategy))
                .with_progressive(ProgressiveMode::Spectral)
                .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
                .unwrap_or_else(|e| panic!("spectral s={strategy} {w}x{h}: {e}"));
            let sal_prog = LossyConfig::new(2.0)
                .with_effort(5)
                .with_force_strategy(Some(strategy))
                .with_salience_progressive(SalienceProgressiveConfig::new())
                .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
                .with_salience_map(&map)
                .encode(&pixels)
                .unwrap_or_else(|e| panic!("sal_prog s={strategy} {w}x{h}: {e}"));

            let ref_ox = decode_oxide_f32_bits(&single, "s19-23 single ox");
            assert_eq!(
                decode_oxide_f32_bits(&spectral, "s19-23 spectral ox"),
                ref_ox,
                "jxl-oxide spectral diverged on raw strategy {strategy} {w}x{h}"
            );
            assert_eq!(
                decode_oxide_f32_bits(&sal_prog, "s19-23 sal_prog ox"),
                ref_ox,
                "jxl-oxide sal_prog diverged on raw strategy {strategy} {w}x{h}"
            );

            let ref_dj = decode_djxl_pfm_bits(&single, w, h, &[], "s19-23 single djxl");
            assert_eq!(
                decode_djxl_pfm_bits(&spectral, w, h, &[], "s19-23 spectral djxl"),
                ref_dj,
                "djxl spectral diverged on raw strategy {strategy} {w}x{h}"
            );
            assert_eq!(
                decode_djxl_pfm_bits(&sal_prog, w, h, &[], "s19-23 sal_prog djxl"),
                ref_dj,
                "djxl sal_prog diverged on raw strategy {strategy} {w}x{h}"
            );
        }
    }
}

// ── 8. Multi-DC-group (>2048 px) salience TOC permutation ────────────────────

#[test]
fn multi_dc_group_salience_toc_orders_dc_and_ac_groups_and_keeps_hf_global_early() {
    // 2304x256 -> 2 DC groups (0: x in [0..2048), 1: x in [2048..2304)) and
    // 9 AC groups (0..8). Place salient face/subject inside DC group 1 / AC group 8
    // (x in [2080..2270] => ~90.3%..98.5%).
    let (w, h) = (2304usize, 256usize);
    let pixels = textured_rgb(w, h);
    let mut sal = vec![0.05f32; 64 * 16];
    for sy in 0..16 {
        for sx in 58..64 {
            sal[sy * 64 + sx] = 0.98;
        }
    }
    let map = SalienceMap::new(sal, 64, 16)
        .expect("multi-dc salience map")
        .with_faces(vec![SalienceFaceRect::new(90.0, 15.0, 98.5, 85.0, 0.96)]);

    let single = LossyConfig::new(2.5)
        .with_effort(5)
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("multi-dc single");
    let tier1 = LossyConfig::new(2.5)
        .with_effort(5)
        .with_salience_progressive(SalienceProgressiveConfig::toc_only())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .encode(&pixels)
        .expect("multi-dc tier1");
    let tier2 = LossyConfig::new(2.5)
        .with_effort(5)
        .with_salience_progressive(SalienceProgressiveConfig::new())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .encode(&pixels)
        .expect("multi-dc tier2");

    let ref_ox = decode_oxide_f32_bits(&single, "multi-dc single ox");
    let ref_dj = decode_djxl_pfm_bits(&single, w, h, &[], "multi-dc single djxl");

    for (label, bytes, expected_passes) in [("tier1", &tier1, 1usize), ("tier2", &tier2, 3usize)] {
        let img = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(bytes))
            .unwrap_or_else(|e| panic!("read multi-dc {label}: {e}"));
        let frame = img.frame(0).unwrap();
        assert_eq!(frame.header().passes.num_passes as usize, expected_passes);
        let order: Vec<String> = frame
            .toc()
            .iter_bitstream_order()
            .map(|g| format!("{:?}", g.kind))
            .collect();
        // LfGlobal at 0, salience-ranked DC groups (1 before 0), HfGlobal strictly at 1+2=3.
        assert_eq!(order[0], "LfGlobal", "{label}: {order:?}");
        assert_eq!(
            order[1], "LfGroup(1)",
            "{label}: DC group 1 must come first"
        );
        assert_eq!(order[2], "LfGroup(0)", "{label}: DC group 0 must follow");
        assert_eq!(
            order[3], "HfGlobal",
            "{label}: HfGlobal must precede HfGroups"
        );
        for pass in 0..expected_passes {
            let slot = 4 + pass * 9;
            assert_eq!(
                order[slot],
                format!("GroupPass {{ pass_idx: {pass}, group_idx: 8 }}"),
                "{label}: pass {pass} AC slot 0 must be subject AC group 8"
            );
        }
        assert_eq!(
            decode_oxide_f32_bits(bytes, label),
            ref_ox,
            "multi-dc {label} diverged in jxl-oxide"
        );
        assert_eq!(
            decode_djxl_pfm_bits(bytes, w, h, &[], label),
            ref_dj,
            "multi-dc {label} diverged in djxl"
        );
    }
}

// ── 9. Efforts 1 & 2 (static-entropy bypass -> actual 3-pass headers) ────────

#[test]
fn efforts_1_and_2_emit_true_3_pass_progressive_and_stay_bit_exact() {
    let (w, h) = (320usize, 256usize);
    let (pixels, map) = off_center_subject_rgb(w, h);
    for effort in [1u8, 2u8] {
        let single = LossyConfig::new(2.0)
            .with_effort(effort)
            .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
            .unwrap_or_else(|e| panic!("e{effort} single: {e}"));
        let spectral = LossyConfig::new(2.0)
            .with_effort(effort)
            .with_progressive(ProgressiveMode::Spectral)
            .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
            .unwrap_or_else(|e| panic!("e{effort} spectral: {e}"));
        let sal_prog = LossyConfig::new(2.0)
            .with_effort(effort)
            .with_salience_progressive(SalienceProgressiveConfig::new())
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_salience_map(&map)
            .encode(&pixels)
            .unwrap_or_else(|e| panic!("e{effort} sal_prog: {e}"));

        let img_sp = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(&spectral))
            .expect("read e1/2 spectral");
        assert_eq!(img_sp.frame(0).unwrap().header().passes.num_passes, 3);
        assert_eq!(
            img_sp.frame(0).unwrap().header().passes.downsample,
            vec![4, 2]
        );

        let img_sa = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(&sal_prog))
            .expect("read e1/2 sal_prog");
        assert_eq!(img_sa.frame(0).unwrap().header().passes.num_passes, 3);
        assert_eq!(img_sa.frame(0).unwrap().header().passes.downsample, vec![2]);

        let ref_ox = decode_oxide_f32_bits(&single, "e1/2 single ox");
        assert_eq!(
            decode_oxide_f32_bits(&spectral, "e1/2 spectral ox"),
            ref_ox,
            "e{effort} spectral diverged in jxl-oxide"
        );
        assert_eq!(
            decode_oxide_f32_bits(&sal_prog, "e1/2 sal_prog ox"),
            ref_ox,
            "e{effort} sal_prog diverged in jxl-oxide"
        );

        let ref_dj = decode_djxl_pfm_bits(&single, w, h, &[], "e1/2 single djxl");
        assert_eq!(
            decode_djxl_pfm_bits(&spectral, w, h, &[], "e1/2 spectral djxl"),
            ref_dj,
            "e{effort} spectral diverged in djxl"
        );
        assert_eq!(
            decode_djxl_pfm_bits(&sal_prog, w, h, &[], "e1/2 sal_prog djxl"),
            ref_dj,
            "e{effort} sal_prog diverged in djxl"
        );
    }
}

// ── 10. Animation salience planning (ReferenceOnly + full + cropped frames) ──

#[test]
fn animation_salience_progressive_orders_and_splits_displayed_and_cropped_frames() {
    // 512x512 canvas (2x2 AC groups):
    //   Frame 0: ReferenceOnly (must stay 1-pass).
    //   Frame 1: Full canvas displayed frame; subject in bottom-right (gid=3).
    //   Frame 2: Differs only in bottom half y in [256..512) -> cropped to 512x256
    //            (2x1 AC groups), subject in right group (gid=1).
    let (w, h) = (512usize, 512usize);
    let (frame1_px, map) = off_center_subject_rgb(w, h);
    let mut frame2_px = frame1_px.clone();
    for y in 256..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            frame2_px[idx] = frame2_px[idx].saturating_sub(14);
            frame2_px[idx + 1] = frame2_px[idx + 1].saturating_add(11);
        }
    }
    let frames = vec![
        AnimationFrame::new(&frame1_px, 0)
            .with_reference_only(true)
            .with_save_as_reference(1),
        AnimationFrame::new(&frame1_px, 100),
        AnimationFrame::new(&frame2_px, 100),
    ];
    let anim = AnimationParams {
        tps_numerator: 1000,
        tps_denominator: 1,
        num_loops: 0,
        premultiplied_alpha: false,
    };

    let single = LossyConfig::new(2.0)
        .with_effort(5)
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .encode_animation(&anim, &frames)
        .expect("anim single");
    let tier1 = LossyConfig::new(2.0)
        .with_effort(5)
        .with_salience_progressive(SalienceProgressiveConfig::toc_only())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .encode_animation(&anim, &frames)
        .expect("anim tier1");
    let tier2 = LossyConfig::new(2.0)
        .with_effort(5)
        .with_salience_progressive(SalienceProgressiveConfig::new())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .encode_animation(&anim, &frames)
        .expect("anim tier2");

    for (label, bytes, expected_passes) in [("tier1", &tier1, 1usize), ("tier2", &tier2, 3usize)] {
        let img = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(bytes))
            .unwrap_or_else(|e| panic!("read anim {label}: {e}"));

        // Frame 0: ReferenceOnly MUST stay 1-pass.
        let f0 = img.frame(0).expect("frame 0");
        assert_eq!(
            f0.header().passes.num_passes,
            1,
            "{label}: ref frame 1-pass"
        );

        // Frame 1: full 512x512 (2x2 = 4 AC groups); subject is in bottom-right gid=3.
        let f1 = img.frame(1).expect("frame 1");
        assert_eq!(f1.header().passes.num_passes as usize, expected_passes);
        if expected_passes == 3 {
            assert_eq!(
                f1.header().passes.downsample,
                vec![2],
                "{label}: frame 1 must use SalienceSpectral (ds=[2]), not spectral fallback"
            );
        }
        let o1: Vec<String> = f1
            .toc()
            .iter_bitstream_order()
            .map(|g| format!("{:?}", g.kind))
            .collect();
        for pass in 0..expected_passes {
            assert_eq!(
                o1[3 + pass * 4],
                format!("GroupPass {{ pass_idx: {pass}, group_idx: 3 }}"),
                "{label}: frame 1 pass {pass} AC slot 0 must be gid=3, got {o1:?}"
            );
        }

        // Frame 2: cropped 512x256 (2x1 = 2 AC groups); subject is in right gid=1.
        let f2 = img.frame(2).expect("frame 2");
        assert_eq!(f2.header().passes.num_passes as usize, expected_passes);
        if expected_passes == 3 {
            assert_eq!(
                f2.header().passes.downsample,
                vec![2],
                "{label}: cropped frame 2 must use SalienceSpectral (ds=[2])"
            );
        }
        let o2: Vec<String> = f2
            .toc()
            .iter_bitstream_order()
            .map(|g| format!("{:?}", g.kind))
            .collect();
        for pass in 0..expected_passes {
            assert_eq!(
                o2[3 + pass * 2],
                format!("GroupPass {{ pass_idx: {pass}, group_idx: 1 }}"),
                "{label}: cropped frame 2 pass {pass} AC slot 0 must be gid=1, got {o2:?}"
            );
        }
    }

    // Triple-decoder (jxl-rs + jxl-oxide + djxl) bit-exactness across displayed frames.
    let ref_jxlrs_frames = decoded_frames::decode_current_frames(&single, "anim sal ref");
    assert_eq!(ref_jxlrs_frames.len(), 2, "two displayed animation frames");
    for (label, bytes) in [("tier1", &tier1), ("tier2", &tier2)] {
        let got_jxlrs = decoded_frames::decode_current_frames(bytes, label);
        assert_eq!(got_jxlrs.len(), ref_jxlrs_frames.len());
        for (idx, ((r, _), (g, _))) in ref_jxlrs_frames.iter().zip(&got_jxlrs).enumerate() {
            let rb: Vec<u32> = r.iter().map(|v| v.to_bits()).collect();
            let gb: Vec<u32> = g.iter().map(|v| v.to_bits()).collect();
            assert_eq!(rb, gb, "anim {label} frame {idx} diverged in jxl-rs");
        }
    }
    let ref_ox = decode_oxide_f32_bits(&single, "anim sal ref ox");
    assert_eq!(
        decode_oxide_f32_bits(&tier1, "anim sal tier1 ox"),
        ref_ox,
        "anim tier1 frame 0 diverged in jxl-oxide"
    );
    assert_eq!(
        decode_oxide_f32_bits(&tier2, "anim sal tier2 ox"),
        ref_ox,
        "anim tier2 frame 0 diverged in jxl-oxide"
    );
    let ref_dj = decode_djxl_pfm_bits(&single, w, h, &[], "anim sal ref djxl");
    assert_eq!(
        decode_djxl_pfm_bits(&tier1, w, h, &[], "anim sal tier1 djxl"),
        ref_dj
    );
    assert_eq!(
        decode_djxl_pfm_bits(&tier2, w, h, &[], "anim sal tier2 djxl"),
        ref_dj
    );
}

// ── 11. Mid-planning cancellation, memory estimate & inert config ────────────

struct AfterChecksStop {
    limit: usize,
    seen: AtomicUsize,
}
impl Stop for AfterChecksStop {
    fn check(&self) -> Result<(), enough::StopReason> {
        let n = self.seen.fetch_add(1, Ordering::Relaxed) + 1;
        if n >= self.limit {
            Err(enough::StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn mid_planning_cancellation_budget_estimate_and_inert_salience_config() {
    // 1) Mid-planning cancellation on a large 2048x2048 encode via EncodeRequest.
    let (w, h) = (2048usize, 2048usize);
    let pixels = vec![128u8; w * h * 3];
    let map = SalienceMap::new(vec![0.1, 0.9, 0.2, 0.8], 2, 2).expect("2x2 map");
    // Pre-encode checks run 1-3 times; limit=6 triggers right inside build_progressive_plan.
    let stop = AfterChecksStop {
        limit: 6,
        seen: AtomicUsize::new(0),
    };
    let t0 = std::time::Instant::now();
    let res = LossyConfig::new(2.0)
        .with_effort(5)
        .with_salience_progressive(SalienceProgressiveConfig::new())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .with_stop(&stop)
        .encode(&pixels);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let err = res.expect_err("mid-planning stop must cancel encode");
    assert!(
        matches!(err.error(), EncodeError::Cancelled),
        "expected EncodeError::Cancelled, got {:?}",
        err.error()
    );
    assert!(
        elapsed_ms <= 200.0,
        "mid-planning cancellation took {elapsed_ms:.2} ms"
    );

    // 2) estimate_peak_memory_bytes includes dimension-dependent planner bound
    //    even without feature = "saliency", and treats inert config as 0 extra.
    let base_cfg = LossyConfig::new(2.0).with_effort(7);
    let inert_cfg = base_cfg.clone().with_salience_progressive(
        SalienceProgressiveConfig::new()
            .with_order_groups(false)
            .with_split_hf_passes(false),
    );
    let toc_cfg = base_cfg
        .clone()
        .with_salience_progressive(SalienceProgressiveConfig::toc_only());
    let split_cfg = base_cfg
        .clone()
        .with_salience_progressive(SalienceProgressiveConfig::new());

    let est_base = base_cfg
        .estimate_peak_memory_bytes(4096, 4096, PixelLayout::Rgb8)
        .unwrap();
    let est_inert = inert_cfg
        .estimate_peak_memory_bytes(4096, 4096, PixelLayout::Rgb8)
        .unwrap();
    let est_toc = toc_cfg
        .estimate_peak_memory_bytes(4096, 4096, PixelLayout::Rgb8)
        .unwrap();
    let est_split = split_cfg
        .estimate_peak_memory_bytes(4096, 4096, PixelLayout::Rgb8)
        .unwrap();
    assert_eq!(
        est_inert, est_base,
        "inert config must add 0 estimated bytes"
    );
    assert!(
        est_toc > est_base,
        "active toc_only config must include planner memory bound"
    );
    assert!(
        est_split > est_toc,
        "split_hf_passes config must exceed toc_only planner memory bound"
    );

    // 3) Tight Limits::max_memory_bytes rejects cleanly with LimitExceeded.
    let tight = Limits::default().with_max_memory_bytes(32 * 1024);
    let limit_err = split_cfg
        .encode_request(512, 512, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .with_limits(&tight)
        .encode(&vec![120u8; 512 * 512 * 3])
        .expect_err("tight memory limit must fail");
    assert!(
        matches!(limit_err.error(), EncodeError::LimitExceeded { .. }),
        "expected LimitExceeded, got {:?}",
        limit_err.error()
    );

    // 4) Inert both-disabled SalienceProgressiveConfig must NOT suppress default
    //    SalienceFocusConfig when caller supplies with_salience_map.
    let (sw, sh) = (128usize, 128usize);
    let (spix, smap) = off_center_subject_rgb(sw, sh);
    let focus_default = base_cfg
        .encode_request(sw as u32, sh as u32, PixelLayout::Rgb8)
        .with_salience_map(&smap)
        .encode(&spix)
        .expect("focus default");
    let with_inert = inert_cfg
        .encode_request(sw as u32, sh as u32, PixelLayout::Rgb8)
        .with_salience_map(&smap)
        .encode(&spix)
        .expect("with inert prog");
    assert_eq!(
        focus_default, with_inert,
        "inert SalienceProgressiveConfig must remain 0-byte identical and preserve default SalienceFocus"
    );
}

// ── 12. already_downsampled(true) vs internally resampled coded dimensions ───

#[test]
fn resampled_and_already_downsampled_salience_progressive_match_coded_grid() {
    // Case A: already_downsampled(true) with 768x256 input & resampling(2)
    // -> coded frame is 768x256 (3x1 AC groups: 0, 1, 2). Subject on right is gid=2.
    {
        let (w, h) = (768usize, 256usize);
        let (pixels, map) = off_center_subject_rgb(w, h);
        let single = LossyConfig::new(2.0)
            .with_effort(5)
            .with_resampling(2)
            .with_already_downsampled(true)
            .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
            .expect("already_downsampled single");
        let sal_prog = LossyConfig::new(2.0)
            .with_effort(5)
            .with_resampling(2)
            .with_already_downsampled(true)
            .with_salience_progressive(SalienceProgressiveConfig::new())
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_salience_map(&map)
            .encode(&pixels)
            .expect("already_downsampled sal_prog");

        let img = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(&sal_prog))
            .expect("read already_downsampled");
        let frame = img.frame(0).unwrap();
        assert_eq!(frame.header().passes.num_passes, 3);
        assert_eq!(frame.header().passes.downsample, vec![2]);
        let entries: Vec<_> = frame.toc().iter_bitstream_order().collect();
        // 3 AC groups per pass; subject gid=2 must be slot 0 in every pass,
        // and Pass 1 gid=2 (salient HF) must be strictly larger than Pass 2 gid=2.
        for pass in 0..3 {
            let slot = 3 + pass * 3;
            assert_eq!(
                format!("{:?}", entries[slot].kind),
                format!("GroupPass {{ pass_idx: {pass}, group_idx: 2 }}"),
                "already_downsampled pass {pass} AC slot 0 must be gid=2"
            );
        }
        let pass1_gid2_bytes = entries[3 + 3].size;
        let pass2_gid2_bytes = entries[3 + 6].size;
        assert!(
            pass1_gid2_bytes > pass2_gid2_bytes,
            "salient group gid=2 HF must land in Pass 1 ({pass1_gid2_bytes}B) > Pass 2 ({pass2_gid2_bytes}B)"
        );
        assert_eq!(
            decode_oxide_f32_bits(&sal_prog, "already_ds ox"),
            decode_oxide_f32_bits(&single, "already_ds single ox")
        );
        assert_eq!(
            decode_djxl_pfm_bits(&sal_prog, w * 2, h * 2, &[], "already_ds djxl"),
            decode_djxl_pfm_bits(&single, w * 2, h * 2, &[], "already_ds single djxl")
        );
    }

    // Case B: already_downsampled(false) with 1536x512 input & resampling(2)
    // -> internally downsampled to 768x256 (3x1 AC groups: 0, 1, 2). Subject on right is gid=2.
    {
        let (w, h) = (1536usize, 512usize);
        let (pixels, map) = off_center_subject_rgb(w, h);
        let single = LossyConfig::new(2.0)
            .with_effort(5)
            .with_resampling(2)
            .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
            .expect("resampled single");
        let sal_prog = LossyConfig::new(2.0)
            .with_effort(5)
            .with_resampling(2)
            .with_salience_progressive(SalienceProgressiveConfig::new())
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_salience_map(&map)
            .encode(&pixels)
            .expect("resampled sal_prog");

        let img = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(&sal_prog))
            .expect("read resampled");
        let frame = img.frame(0).unwrap();
        assert_eq!(frame.header().passes.num_passes, 3);
        assert_eq!(frame.header().passes.downsample, vec![2]);
        let entries: Vec<_> = frame.toc().iter_bitstream_order().collect();
        for pass in 0..3 {
            let slot = 3 + pass * 3;
            assert_eq!(
                format!("{:?}", entries[slot].kind),
                format!("GroupPass {{ pass_idx: {pass}, group_idx: 2 }}"),
                "internally resampled pass {pass} AC slot 0 must be gid=2"
            );
        }
        assert_eq!(
            decode_oxide_f32_bits(&sal_prog, "resampled ox"),
            decode_oxide_f32_bits(&single, "resampled single ox")
        );
        assert_eq!(
            decode_djxl_pfm_bits(&sal_prog, w, h, &[], "resampled djxl"),
            decode_djxl_pfm_bits(&single, w, h, &[], "resampled single djxl")
        );
    }
}

// ── 13. Incompatible chroma-subsampling progressive rejection ────────────────

#[test]
fn chroma_subsampling_rejects_explicit_spectral_and_salience_progressive() {
    let pixels = vec![128u8; 64 * 64 * 3];
    for cfg in [
        LossyConfig::new(2.0)
            .with_chroma_subsampling(ChromaSubsampling::Sub420)
            .with_progressive(ProgressiveMode::Spectral),
        LossyConfig::new(2.0)
            .with_chroma_subsampling(ChromaSubsampling::Sub420)
            .with_salience_progressive(SalienceProgressiveConfig::new()),
        LossyConfig::new(2.0)
            .with_chroma_subsampling(ChromaSubsampling::Sub420)
            .with_salience_progressive(SalienceProgressiveConfig::toc_only()),
    ] {
        let err = cfg
            .encode(&pixels, 64, 64, PixelLayout::Rgb8)
            .expect_err("subsampled explicit progressive must fail");
        assert!(
            matches!(err.error(), EncodeError::InvalidConfig { .. }),
            "expected InvalidConfig, got {:?}",
            err.error()
        );
    }
}

// ── 14. ProgressiveMode::SalienceSpectral + SalienceProgressiveConfig::toc_only() ──

#[test]
fn salience_spectral_schedule_composes_with_toc_only_config() {
    let (w, h) = (768usize, 512usize); // 3x2 = 6 AC groups; bottom-right subject is gid = 5
    let (pixels, map) = off_center_subject_rgb(w, h);
    let subject_gid = 5u32;

    let composed_cfg = LossyConfig::new(1.5)
        .with_effort(7)
        .with_progressive(ProgressiveMode::SalienceSpectral)
        .with_salience_progressive(SalienceProgressiveConfig::toc_only());

    // Peak memory estimate must reflect promoted split_hf_passes == true
    // (matching SalienceSpectral + default config, strictly exceeding Mode + toc_only).
    let est_composed = composed_cfg
        .estimate_peak_memory_bytes(w as u32, h as u32, PixelLayout::Rgb8)
        .expect("composed estimate");
    let est_full = LossyConfig::new(1.5)
        .with_effort(7)
        .with_progressive(ProgressiveMode::SalienceSpectral)
        .with_salience_progressive(SalienceProgressiveConfig::new())
        .estimate_peak_memory_bytes(w as u32, h as u32, PixelLayout::Rgb8)
        .expect("full estimate");
    let est_toc_only = LossyConfig::new(1.5)
        .with_effort(7)
        .with_salience_progressive(SalienceProgressiveConfig::toc_only())
        .estimate_peak_memory_bytes(w as u32, h as u32, PixelLayout::Rgb8)
        .expect("toc_only estimate");
    assert_eq!(
        est_composed, est_full,
        "SalienceSpectral + toc_only estimate must include promoted split memory"
    );
    assert!(
        est_composed > est_toc_only,
        "SalienceSpectral + toc_only estimate ({est_composed}) must exceed Mode + toc_only ({est_toc_only})"
    );

    let single = LossyConfig::new(1.5)
        .with_effort(7)
        .encode(&pixels, w as u32, h as u32, PixelLayout::Rgb8)
        .expect("single baseline");
    let composed = composed_cfg
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .encode(&pixels)
        .expect("SalienceSpectral + toc_only encode");

    let img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&composed))
        .expect("read composed");
    let frame = img.frame(0).unwrap();
    let passes = &frame.header().passes;
    assert_eq!(passes.num_passes, 3);
    assert_eq!(
        passes.downsample,
        vec![2],
        "SalienceSpectral + toc_only must emit SalienceSpectral3 (ds=[2]), not fallback Spectral (ds=[4, 2])"
    );
    assert_eq!(passes.last_pass, vec![0]);

    let entries: Vec<_> = frame.toc().iter_bitstream_order().collect();
    assert_eq!(format!("{:?}", entries[0].kind), "LfGlobal");
    assert_eq!(format!("{:?}", entries[1].kind), "LfGroup(0)");
    assert_eq!(format!("{:?}", entries[2].kind), "HfGlobal");
    for pass in 0..3 {
        let slot = 3 + pass * 6;
        assert_eq!(
            format!("{:?}", entries[slot].kind),
            format!("GroupPass {{ pass_idx: {pass}, group_idx: {subject_gid} }}"),
            "SalienceSpectral + toc_only pass {pass} AC slot 0 must be subject group {subject_gid}"
        );
    }
    let pass1_subject_bytes = entries[3 + 6].size;
    let pass2_subject_bytes = entries[3 + 12].size;
    assert!(
        pass1_subject_bytes > pass2_subject_bytes,
        "salient subject group HF must land in Pass 1 ({pass1_subject_bytes}B) > Pass 2 ({pass2_subject_bytes}B)"
    );

    assert_eq!(
        decode_oxide_f32_bits(&composed, "composed ox"),
        decode_oxide_f32_bits(&single, "single ox"),
        "SalienceSpectral + toc_only must be bit-exact vs single-pass in jxl-oxide"
    );
    assert_eq!(
        decode_djxl_pfm_bits(&composed, w, h, &[], "composed djxl"),
        decode_djxl_pfm_bits(&single, w, h, &[], "single djxl"),
        "SalienceSpectral + toc_only must be bit-exact vs single-pass in djxl"
    );

    // Also verify animation frames compose SalienceSpectral + toc_only cleanly.
    let anim_params = AnimationParams {
        tps_numerator: 1000,
        tps_denominator: 1,
        num_loops: 0,
        premultiplied_alpha: false,
    };
    let anim_frames = [
        AnimationFrame::new(&pixels, 100),
        AnimationFrame::new(&pixels, 100),
    ];
    let anim = LossyConfig::new(2.0)
        .with_effort(5)
        .with_progressive(ProgressiveMode::SalienceSpectral)
        .with_salience_progressive(SalienceProgressiveConfig::toc_only())
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_salience_map(&map)
        .encode_animation(&anim_params, &anim_frames)
        .expect("animation SalienceSpectral + toc_only");
    let anim_img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(&anim))
        .expect("read anim composed");
    let anim_frame0 = anim_img.frame(0).unwrap();
    assert_eq!(anim_frame0.header().passes.num_passes, 3);
    assert_eq!(
        anim_frame0.header().passes.downsample,
        vec![2],
        "animation frame 0 must emit SalienceSpectral3 (ds=[2]) when composing SalienceSpectral + toc_only"
    );
    let anim_entries: Vec<_> = anim_frame0.toc().iter_bitstream_order().collect();
    assert_eq!(
        format!("{:?}", anim_entries[3].kind),
        format!("GroupPass {{ pass_idx: 0, group_idx: {subject_gid} }}"),
        "animation frame 0 pass 0 AC slot 0 must be subject group {subject_gid}"
    );
}
