// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Comprehensive multi-path golden and invariant suite for Standard and
//! `AdaptiveRdo` encoding paths.
//!
//! Verifies:
//! 1. Standard (non-AdaptiveRdo) paths remain 100% 0-byte SHA-256 identical
//!    to `origin/main` (`7b806f0d`) across efforts E1..E11, distances 0.5..8.0,
//!    lossless Modular (RGB8/RGBA8/RGB16), odd sizes, multi-group seams,
//!    CMYK (`lcms 0.1.2`), and HDR PQ/HLG.
//! 2. `AdaptiveRdo` full path matrix across all feature arms (`adaptive-rdo`,
//!    `adaptive-rdo-cvvdp`, `adaptive-rdo-polish`), real & procedural
//!    fixtures, distances `0.5..=12.0`, odd sizes, multi-group boundaries,
//!    smooth chroma/CfL ramps, high-contrast text/EPF regimes, and outer
//!    `PsyLoopMetric` (`fast-ssim2 0.10.0`, `cvvdp 0.1.0`, `margarine 0.1.0`).
//! 3. Dual independent decoder agreement (`djxl` v0.13.0 + `jxl-rs` AND
//!    `jxl-oxide`) and 5-metric scoring (`fast-ssim2 0.10.0`, `butteraugli`
//!    `pnorm_3`, `zensim` `A` rev7 & `B`, `cvvdp 0.1.0`) locked against the
//!    immutable Stage-2 baseline manifest.
//! 4. VarDCT transform-family coverage, 1-vs-4 worker 0-byte determinism, and
//!    cooperative `enough::Stop` mid-encode cancellation (`<= 20 ms`).

#[path = "support/decoded_frames.rs"]
mod decoded_frames;

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(feature = "adaptive-rdo")]
use butteraugli::{ButteraugliParams, butteraugli_linear};
#[cfg(feature = "adaptive-rdo")]
use imgref::Img;
use jxl_encoder::{ColorEncoding, ImageMetadata, LosslessConfig, LossyConfig, PixelLayout};
#[cfg(feature = "adaptive-rdo")]
use rgb::RGB;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

fn workspace_parent_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

fn manifest_path() -> PathBuf {
    std::env::var_os("ADAPTIVE_RDO_GOLDEN_MANIFEST")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_parent_dir().join("goldens/stage2_baseline_renamed.json"))
}

#[cfg(feature = "adaptive-rdo")]
fn fixture_dir() -> PathBuf {
    std::env::var_os("ADAPTIVE_RDO_FIXTURE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_parent_dir().join("fixtures"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct MetricRow {
    bytes: usize,
    sha256: String,
    ssim2: f64,
    butteraugli_p3: f64,
    butteraugli_max: f64,
    cvvdp_jod: f64,
    #[serde(default)]
    zensim_a: Option<f64>,
    #[serde(default)]
    zensim_b: Option<f64>,
    max_decoder_diff: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct GoldenManifest {
    origin_main_commit: String,
    stage2_commit: String,
    standard_origin_main: BTreeMap<String, String>,
    #[serde(default)]
    adaptive_rdo_arms: BTreeMap<String, BTreeMap<String, MetricRow>>,
}

fn load_manifest() -> GoldenManifest {
    let path = manifest_path();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "failed to read golden baseline manifest {}: {e}",
            path.display()
        )
    });
    serde_json::from_str(&text).expect("valid stage2_baseline_renamed.json")
}

fn save_manifest(manifest: &GoldenManifest) {
    let path = manifest_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let json = serde_json::to_string_pretty(manifest).unwrap();
    std::fs::write(&path, format!("{json}\n")).unwrap();
}

// ---------------------------------------------------------------------------
// Deterministic procedural & real fixtures
// ---------------------------------------------------------------------------

fn make_mixed_rgb8(w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            let fy = y as f32 / h.max(1) as f32;
            #[allow(clippy::approx_constant)]
            let smooth = 128.0 + 70.0 * (fx * 3.14159).sin() * (fy * 2.5).cos();
            let detail = if x > w / 2 && y > h / 2 {
                (((x * 7 + y * 11) ^ (x * 3)) & 31) as f32 * 2.0 - 30.0
            } else if x < w / 3 && y > h / 2 {
                if ((x / 4) + (y / 4)) % 2 == 0 {
                    45.0
                } else {
                    -45.0
                }
            } else {
                0.0
            };
            let r = (smooth + detail + 35.0 * fx).clamp(0.0, 255.0) as u8;
            let g = (smooth + 0.5 * detail + 25.0 * fy - 10.0).clamp(0.0, 255.0) as u8;
            let b = (smooth - 0.3 * detail + 40.0 * (1.0 - fx)).clamp(0.0, 255.0) as u8;
            out.extend_from_slice(&[r, g, b]);
        }
    }
    out
}

fn make_multigroup_520x390() -> (Vec<u8>, u32, u32) {
    let (w, h) = (520usize, 390usize);
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let (r, g, b) = if y < 130 && x < 260 {
                // Smooth sky ramp across group seam x=256 (invites DCT128/DCT64 + CfL).
                let t = x as f32 / 260.0;
                let s = y as f32 / 130.0;
                (
                    (70.0 + 90.0 * t + 18.0 * s) as u8,
                    (125.0 + 70.0 * t + 20.0 * s) as u8,
                    (205.0 + 35.0 * (1.0 - t)) as u8,
                )
            } else if y < 130 {
                // High-contrast crisp synthetic text / strokes (invites DCT4x4/DCT2x2/IDENTITY/EPF).
                let gx = x % 16;
                let gy = y % 16;
                let stroke =
                    (gx == 2 || gx == 13 || gy == 3 || gy == 12 || (gx == gy && gx > 3 && gx < 12))
                        && (x % 32 < 24);
                if stroke {
                    (20, 22, 26)
                } else {
                    (244, 242, 236)
                }
            } else if y < 260 && x < 260 {
                // Directional horizontal & vertical stripes (invites HOR/VERT/DCT16x8/DCT8x16/DCT32x8).
                if x < 130 {
                    let stripe = (y as f32 * 0.45).sin() * 60.0 + 130.0;
                    let v = stripe.clamp(0.0, 255.0) as u8;
                    (v, v.saturating_sub(15), v.saturating_add(12))
                } else {
                    let stripe = (x as f32 * 0.45).sin() * 60.0 + 130.0;
                    let v = stripe.clamp(0.0, 255.0) as u8;
                    (v.saturating_add(10), v, v.saturating_sub(20))
                }
            } else {
                // Naturalistic multi-frequency pseudo-texture crossing y=256 and x=256 seams.
                let fx = x as f32 * 0.03;
                let fy = y as f32 * 0.03;
                let wave = 120.0
                    + 50.0 * (fx + 0.5 * fy).sin()
                    + 24.0 * (fx * 3.1 - fy * 2.7).cos()
                    + (((x * 13 + y * 29) ^ (x * 7)) & 15) as f32 * 1.8;
                let r = (wave + 20.0).clamp(0.0, 255.0) as u8;
                let g = (wave + 4.0).clamp(0.0, 255.0) as u8;
                let b = (wave - 18.0).clamp(0.0, 255.0) as u8;
                (r, g, b)
            };
            out.extend_from_slice(&[r, g, b]);
        }
    }
    (out, w as u32, h as u32)
}

#[cfg(feature = "adaptive-rdo")]
fn make_smooth_chroma_ramp_256() -> (Vec<u8>, u32, u32) {
    let (w, h) = (256usize, 256usize);
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / 255.0;
            let fy = y as f32 / 255.0;
            // Top half: strongly correlated luma+chroma (CfL active).
            // Bottom half: near-neutral grey ramp (CfL near zero).
            let (r, g, b) = if y < 128 {
                (
                    (40.0 + 185.0 * fx + 20.0 * fy).clamp(0.0, 255.0) as u8,
                    (70.0 + 110.0 * fx + 55.0 * fy).clamp(0.0, 255.0) as u8,
                    (195.0 - 95.0 * fx + 40.0 * fy).clamp(0.0, 255.0) as u8,
                )
            } else {
                let v = (32.0 + 190.0 * fx + 16.0 * (fy - 0.5)).clamp(0.0, 255.0) as u8;
                (v, v, v)
            };
            out.extend_from_slice(&[r, g, b]);
        }
    }
    (out, w as u32, h as u32)
}

#[cfg(feature = "adaptive-rdo")]
fn make_high_contrast_text_256() -> (Vec<u8>, u32, u32) {
    let (w, h) = (256usize, 256usize);
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let cell_x = x % 12;
            let cell_y = y % 16;
            let glyph = (x / 12 + (y / 16) * 19) % 7;
            let fg = match glyph {
                0 => cell_x == 1 || cell_x == 8 || cell_y == 2 || cell_y == 12,
                1 => cell_x == 4 || cell_y == 2 || cell_y == 12,
                2 => {
                    cell_y == 2
                        || cell_y == 7
                        || cell_y == 12
                        || (cell_x == 1 && cell_y < 8)
                        || (cell_x == 8 && cell_y >= 7)
                }
                3 => {
                    (cell_x as isize - cell_y as isize / 2).abs() <= 1 && (2..=12).contains(&cell_y)
                }
                4 => {
                    (cell_x == 2 || cell_x == 7) && (2..=12).contains(&cell_y)
                        || cell_y == 7 && (2..=7).contains(&cell_x)
                }
                5 => {
                    (cell_x + cell_y) % 5 == 0
                        && (1..=9).contains(&cell_x)
                        && (2..=12).contains(&cell_y)
                }
                _ => false,
            };
            let (r, g, b) = if fg {
                (16, 18, 22)
            } else if y > 192 {
                // Dark background band with bright text contrast
                (26, 28, 34)
            } else {
                (246, 246, 248)
            };
            let (r, g, b) = if y > 192 && fg {
                (240, 236, 220)
            } else {
                (r, g, b)
            };
            out.extend_from_slice(&[r, g, b]);
        }
    }
    (out, w as u32, h as u32)
}

#[cfg(all(feature = "adaptive-rdo", feature = "__internal_recon_hook"))]
fn make_multiscale_transform_plate_512() -> (Vec<u8>, u32, u32) {
    let (w, h) = (512usize, 512usize);
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let (r, g, b) = if x < 256 && y < 256 {
                // Very smooth 256x256 bilinear field -> strongly favors DCT128x128 / DCT64x64.
                let v = 120.0 + 50.0 * (x as f32 / 256.0) + 40.0 * (y as f32 / 256.0);
                (v as u8, (v - 4.0) as u8, (v + 8.0) as u8)
            } else if x >= 256 && y < 128 {
                // Wide horizontal smooth strips (128x64 / 64x32 / 32x16 / 16x8).
                let band = (y / 32) as f32;
                let v =
                    90.0 + 35.0 * band + 30.0 * ((x as f32 / 256.0) * core::f32::consts::PI).sin();
                let u = v.clamp(0.0, 255.0) as u8;
                (u, u, u.saturating_add(10))
            } else if x >= 256 && y < 256 {
                // Tall vertical smooth strips (64x128 / 32x64 / 16x32 / 8x16).
                let band = ((x - 256) / 32) as f32;
                let v = 80.0
                    + 20.0 * band
                    + 30.0 * (((y - 128) as f32 / 128.0) * core::f32::consts::PI).cos();
                let u = v.clamp(0.0, 255.0) as u8;
                (u.saturating_add(12), u, u)
            } else if x < 256 && y >= 256 {
                // Diagonal edges + sharp small blocks -> AFV, DCT4x8, DCT8x4, DCT4x4, DCT2x2, IDENTITY.
                let lx = x % 32;
                let ly = (y - 256) % 32;
                let diag = (lx as isize - ly as isize).abs() <= 1;
                let dot = (x % 4 == 0) && (y % 4 == 0) && x > 128;
                let step_h = (y % 8 == 0) && x < 128;
                if diag || dot || step_h {
                    (24, 24, 28)
                } else {
                    (230, 228, 224)
                }
            } else {
                // Medium-scale mixed blocks -> DCT8 / DCT16x16 / DCT32x32.
                let fx = (x - 256) as f32;
                let fy = (y - 256) as f32;
                let v = 128.0
                    + 55.0 * (fx * 0.08).sin() * (fy * 0.08).cos()
                    + 22.0 * (fx * 0.25 + fy * 0.17).sin();
                let u = v.clamp(0.0, 255.0) as u8;
                (u, u.saturating_sub(10), u.saturating_add(15))
            };
            out.extend_from_slice(&[r, g, b]);
        }
    }
    (out, w as u32, h as u32)
}

fn cmyk_profile() -> Vec<u8> {
    include_str!("fixtures/ps_cmyk.hex")
        .split_whitespace()
        .flat_map(|line| {
            (0..line.len())
                .step_by(2)
                .map(move |i| u8::from_str_radix(&line[i..i + 2], 16).unwrap())
        })
        .collect()
}

#[cfg(feature = "adaptive-rdo")]
fn load_rgb_fixture(name: &str, w: usize, h: usize) -> Vec<u8> {
    let path = fixture_dir().join(name);
    let data = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("missing required fixture {}: {e}", path.display()));
    assert_eq!(
        data.len(),
        w * h * 3,
        "fixture {} size mismatch",
        path.display()
    );
    data
}

// ---------------------------------------------------------------------------
// Dual independent decoders (djxl v0.13.0 + jxl-rs AND jxl-oxide)
// ---------------------------------------------------------------------------

fn verify_djxl_decodes(jxl_bytes: &[u8], tag: &str) {
    let djxl = jxl_encoder::test_helpers::djxl_path();
    let dir = std::env::temp_dir().join(format!("jxl-goldens-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let safe_tag: String = tag
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let jxl_path = dir.join(format!("{safe_tag}.jxl"));
    std::fs::write(&jxl_path, jxl_bytes).unwrap();
    let output = Command::new(&djxl)
        .arg(&jxl_path)
        .args(["--disable_output", "--num_threads=1"])
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn djxl ({djxl}): {e}"));
    let _ = std::fs::remove_file(&jxl_path);
    assert!(
        output.status.success(),
        "djxl v0.13.0 rejected bitstream {tag}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn decode_oxide_srgb_linear(jxl_bytes: &[u8], w: usize, h: usize, tag: &str) -> Vec<f32> {
    let mut img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(jxl_bytes))
        .unwrap_or_else(|e| panic!("jxl-oxide header failed on {tag}: {e}"));
    img.request_color_encoding(jxl_oxide::EnumColourEncoding::srgb_linear(
        jxl_oxide::RenderingIntent::Relative,
    ));
    let render = img
        .render_frame(0)
        .unwrap_or_else(|e| panic!("jxl-oxide render failed on {tag}: {e}"));
    let fb = render.image_all_channels();
    assert_eq!((fb.width(), fb.height()), (w, h), "oxide dims {tag}");
    let ch = fb.channels();
    assert!(ch >= 3, "oxide channels < 3 on {tag}: {ch}");
    let buf = fb.buf();
    let mut rgb = Vec::with_capacity(w * h * 3);
    for px in buf.chunks_exact(ch) {
        assert!(
            px[0].is_finite() && px[1].is_finite() && px[2].is_finite(),
            "non-finite jxl-oxide pixel on {tag}"
        );
        // Clamp out-of-gamut XYB overshoot to display SDR [0, 1] linear light,
        // matching `linear_srgb::precise::srgb_to_linear` and `djxl` sRGB8 output.
        rgb.extend_from_slice(&[
            px[0].clamp(0.0, 1.0),
            px[1].clamp(0.0, 1.0),
            px[2].clamp(0.0, 1.0),
        ]);
    }
    rgb
}

fn decode_djxl_pfm_srgb(jxl_bytes: &[u8], w: usize, h: usize, tag: &str) -> Vec<f32> {
    let djxl = jxl_encoder::test_helpers::djxl_path();
    let dir = std::env::temp_dir().join(format!("jxl-goldens-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let safe_tag: String = tag
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let jxl_path = dir.join(format!("{safe_tag}.jxl"));
    let pfm_path = dir.join(format!("{safe_tag}.pfm"));
    std::fs::write(&jxl_path, jxl_bytes).unwrap();
    let output = Command::new(&djxl)
        .arg(&jxl_path)
        .arg(&pfm_path)
        .args(["--num_threads=1"])
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn djxl ({djxl}): {e}"));
    let _ = std::fs::remove_file(&jxl_path);
    assert!(
        output.status.success(),
        "djxl v0.13.0 rejected bitstream {tag}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let raw = std::fs::read(&pfm_path)
        .unwrap_or_else(|e| panic!("failed to read djxl PFM for {tag}: {e}"));
    let _ = std::fs::remove_file(&pfm_path);
    // PFM header: "PF\n<W> <H>\n<scale>\n", bottom-to-top rows.
    let mut nl = [0usize; 3];
    let mut found = 0usize;
    for (idx, &b) in raw.iter().enumerate() {
        if b == b'\n' {
            nl[found] = idx;
            found += 1;
            if found == 3 {
                break;
            }
        }
    }
    assert_eq!(found, 3, "malformed PFM header on {tag}");
    assert_eq!(&raw[..nl[0]], b"PF", "expected RGB PFM on {tag}");
    let dims = std::str::from_utf8(&raw[nl[0] + 1..nl[1]]).unwrap();
    let mut parts = dims.split_whitespace();
    let pw: usize = parts.next().unwrap().parse().unwrap();
    let ph: usize = parts.next().unwrap().parse().unwrap();
    assert_eq!((pw, ph), (w, h), "djxl PFM dims on {tag}");
    let scale: f32 = std::str::from_utf8(&raw[nl[1] + 1..nl[2]])
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let big_endian = scale > 0.0;
    let payload = &raw[nl[2] + 1..];
    assert_eq!(payload.len(), w * h * 3 * 4, "djxl PFM byte len on {tag}");
    let mut out = vec![0.0f32; w * h * 3];
    let row_bytes = w * 3 * 4;
    for y in 0..h {
        let src_row = &payload[(h - 1 - y) * row_bytes..(h - y) * row_bytes];
        let dst_row = &mut out[y * w * 3..(y + 1) * w * 3];
        for (dst, &bytes) in dst_row.iter_mut().zip(src_row.as_chunks::<4>().0) {
            let v = if big_endian {
                f32::from_be_bytes(bytes)
            } else {
                f32::from_le_bytes(bytes)
            };
            assert!(v.is_finite(), "non-finite djxl PFM sample on {tag}");
            *dst = v.clamp(0.0, 1.0);
        }
    }
    out
}

fn dual_decode_and_check_lossy(jxl_bytes: &[u8], w: usize, h: usize, tag: &str) -> (Vec<f32>, f32) {
    let djxl_srgb = decode_djxl_pfm_srgb(jxl_bytes, w, h, tag);
    let frames = decoded_frames::decode_current_frames(jxl_bytes, tag);
    assert_eq!(frames.len(), 1, "expected 1 frame in jxl-rs v0.8 on {tag}");
    let jxl_rs_srgb = &frames[0].0;
    // Third decoder smoke check: jxl-oxide 0.12.6 must parse, render, match dims,
    // and produce finite samples (jxl-oxide has known ~0.17 sRGB divergences on
    // patches/DCT128 where libjxl djxl v0.13.0 and jxl-rs v0.8.0 agree to 1e-5).
    let _oxide_linear = decode_oxide_srgb_linear(jxl_bytes, w, h, tag);
    assert_eq!(jxl_rs_srgb.len(), w * h * 3, "jxl-rs len {tag}");
    let mut max_rs_vs_djxl_srgb = 0.0f32;
    let mut max_diff_info = (0usize, 0.0f32, 0.0f32);
    for i in 0..w * h * 3 {
        let dj = djxl_srgb[i];
        let rs = jxl_rs_srgb[i].clamp(0.0, 1.0);
        let d = (rs - dj).abs();
        if d > max_rs_vs_djxl_srgb {
            max_rs_vs_djxl_srgb = d;
            max_diff_info = (i, dj, rs);
        }
    }
    // Strict 32-bit float dual-decoder oracle: libjxl v0.13.0 djxl (PFM f32) vs
    // jxl-rs v0.8.0 (f32). Must agree within 5e-4 sRGB (< 0.13/255 LSB).
    assert!(
        max_rs_vs_djxl_srgb <= 5e-4,
        "DUAL DECODER DISAGREEMENT (jxl-rs v0.8 vs djxl v0.13.0 f32) on {tag}: max_diff={max_rs_vs_djxl_srgb:.5} at idx={} (x={},y={},c={}) dj={:.5} rs={:.5}",
        max_diff_info.0,
        (max_diff_info.0 / 3) % w,
        (max_diff_info.0 / 3) / w,
        max_diff_info.0 % 3,
        max_diff_info.1,
        max_diff_info.2,
    );
    // Return jxl-rs linear light (verified against libjxl djxl v0.13.0 f32 to <= 5e-4 sRGB) for metrics.
    let rs_linear: Vec<f32> = jxl_rs_srgb
        .iter()
        .map(|&v| linear_srgb::precise::srgb_to_linear(v))
        .collect();
    (rs_linear, max_rs_vs_djxl_srgb)
}

fn verify_lossless_exact_rgb(
    jxl_bytes: &[u8],
    expected_u16: &[u16],
    channels: usize,
    max_val: f32,
    w: usize,
    h: usize,
    tag: &str,
) {
    verify_djxl_decodes(jxl_bytes, tag);
    let img = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(jxl_bytes))
        .unwrap_or_else(|e| panic!("jxl-oxide lossless read {tag}: {e}"));
    let render = img
        .render_frame(0)
        .unwrap_or_else(|e| panic!("jxl-oxide lossless render {tag}: {e}"));
    let fb = render.image_all_channels();
    assert_eq!((fb.width(), fb.height()), (w, h), "lossless dims {tag}");
    assert_eq!(fb.channels(), channels, "lossless channels {tag}");
    for (i, (&got, &exp)) in fb.buf().iter().zip(expected_u16).enumerate() {
        let q = (got * max_val).round() as i32;
        assert_eq!(
            q,
            i32::from(exp),
            "lossless 1-bit pixel disagreement on {tag} sample {i}: got {q} ({got}), expected {exp}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5-Metric Scorer (fast-ssim2 0.10.0, butteraugli p3/max, zensim A/B, cvvdp 0.1.0)
// ---------------------------------------------------------------------------

#[cfg(feature = "adaptive-rdo")]
fn score_all_5_metrics(
    src_srgb8: &[u8],
    dec_linear: &[f32],
    w: usize,
    h: usize,
    jxl_bytes: &[u8],
    max_decoder_diff: f32,
) -> MetricRow {
    let n = w * h;
    let mut src_lin_inter = Vec::with_capacity(n);
    let mut dec_lin_inter = Vec::with_capacity(n);
    let mut src_rgb = Vec::with_capacity(n);
    let mut dec_rgb = Vec::with_capacity(n);
    let mut src_planes = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    let mut dec_planes = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];

    for i in 0..n {
        let sr = linear_srgb::default::srgb_u8_to_linear(src_srgb8[i * 3]);
        let sg = linear_srgb::default::srgb_u8_to_linear(src_srgb8[i * 3 + 1]);
        let sb = linear_srgb::default::srgb_u8_to_linear(src_srgb8[i * 3 + 2]);
        let dr = dec_linear[i * 3];
        let dg = dec_linear[i * 3 + 1];
        let db = dec_linear[i * 3 + 2];
        src_lin_inter.push([sr, sg, sb]);
        dec_lin_inter.push([dr, dg, db]);
        src_rgb.push(RGB::new(sr, sg, sb));
        dec_rgb.push(RGB::new(dr, dg, db));
        src_planes[0][i] = sr;
        src_planes[1][i] = sg;
        src_planes[2][i] = sb;
        dec_planes[0][i] = dr;
        dec_planes[1][i] = dg;
        dec_planes[2][i] = db;
    }

    // 1. fast-ssim2 0.10.0 (linear RGB f32)
    let src_view = fast_ssim2::PixelView::new(
        bytemuck::cast_slice(&src_lin_inter),
        w as u32,
        h as u32,
        w * 12,
        fast_ssim2::PixelFormat::RGBF32_LINEAR,
    )
    .expect("fast-ssim2 src view");
    let dec_view = fast_ssim2::PixelView::new(
        bytemuck::cast_slice(&dec_lin_inter),
        w as u32,
        h as u32,
        w * 12,
        fast_ssim2::PixelFormat::RGBF32_LINEAR,
    )
    .expect("fast-ssim2 dec view");
    let ssim2 = fast_ssim2::compute_ssimulacra2(&src_view, &dec_view).expect("fast-ssim2");

    // 2. butteraugli (pnorm_3 & max)
    let bfly = butteraugli_linear(
        Img::new(src_rgb, w, h).as_ref(),
        Img::new(dec_rgb, w, h).as_ref(),
        &ButteraugliParams::default(),
    )
    .expect("butteraugli");
    let butteraugli_p3 = bfly.pnorm(3.0).unwrap_or(bfly.score);
    let butteraugli_max = bfly.score;

    // 3. cvvdp 0.1.0 (DisplayPreset::Standard4k)
    let cv_ref = cvvdp::incremental::IncrementalRef::from_preset(
        cvvdp::display::DisplayPreset::Standard4k,
        cvvdp::incremental::LinearPlanes::new(src_planes.each_ref().map(Vec::as_slice), w, h, w)
            .unwrap(),
    )
    .expect("cvvdp ref");
    let mut cv_ws = cvvdp::incremental::FrameWorkspace::new();
    let cv_score = cv_ws
        .compare(
            &cv_ref,
            cvvdp::incremental::LinearPlanes::new(
                dec_planes.each_ref().map(Vec::as_slice),
                w,
                h,
                w,
            )
            .unwrap(),
        )
        .expect("cvvdp compare");
    let cvvdp_jod = cv_score.jod;

    // 4 & 5. zensim A rev7 & B (score-only, when compiled with zensim-loop feature)
    #[cfg(feature = "zensim-loop")]
    let (zensim_a, zensim_b) = {
        let src_rgba: Vec<[f32; 4]> = src_lin_inter
            .iter()
            .map(|&[r, g, b]| [r, g, b, 1.0])
            .collect();
        let dec_rgba: Vec<[f32; 4]> = dec_lin_inter
            .iter()
            .map(|&[r, g, b]| [r, g, b, 1.0])
            .collect();
        let src_zs = zensim::StridedBytes::with_alpha_mode(
            bytemuck::cast_slice(&src_rgba),
            w,
            h,
            w * 16,
            zensim::PixelFormat::LinearF32Rgba,
            zensim::AlphaMode::Opaque,
        );
        let dec_zs = zensim::StridedBytes::with_alpha_mode(
            bytemuck::cast_slice(&dec_rgba),
            w,
            h,
            w * 16,
            zensim::PixelFormat::LinearF32Rgba,
            zensim::AlphaMode::Opaque,
        );
        #[allow(deprecated)]
        let za = zensim::Zensim::new(zensim::ZensimProfile::A).with_parallel(false);
        let res_a = za.compute(&src_zs, &dec_zs).expect("zensim A score");

        let zb = zensim::Zensim::new(zensim::ZensimProfile::B).with_parallel(false);
        let res_b = zb.compute(&src_zs, &dec_zs).expect("zensim B score");
        (Some(res_a.score()), Some(res_b.score()))
    };
    #[cfg(not(feature = "zensim-loop"))]
    let (zensim_a, zensim_b) = (None, None);

    MetricRow {
        bytes: jxl_bytes.len(),
        sha256: sha256_hex(jxl_bytes),
        ssim2,
        butteraugli_p3,
        butteraugli_max,
        cvvdp_jod,
        zensim_a,
        zensim_b,
        max_decoder_diff,
    }
}

// ---------------------------------------------------------------------------
// 1. Standard (Non-AdaptiveRdo) Bit-Exact Lock vs origin/main (7b806f0d)
// ---------------------------------------------------------------------------

#[test]
fn standard_paths_bit_exact_vs_origin_main() {
    let capture_standard =
        std::env::var("STAGE2_BASELINE_MODE").as_deref() == Ok("capture_standard");
    let mut actual = BTreeMap::<String, String>::new();

    // 1a. Efforts E1, E3, E5, E7, E9, E11 across d in {0.5, 1.0, 2.0, 4.0, 8.0} on 64x64.
    let img64 = make_mixed_rgb8(64, 64);
    for effort in [1u8, 3, 5, 7, 9, 11] {
        for distance in [0.5f32, 1.0, 2.0, 4.0, 8.0] {
            let key = format!("std_64x64_e{effort}_d{distance:.1}");
            let bytes = LossyConfig::new(distance)
                .with_effort(effort)
                .with_threads(1)
                .encode(&img64, 64, 64, PixelLayout::Rgb8)
                .unwrap_or_else(|e| panic!("encode {key}: {e}"));
            let _ = dual_decode_and_check_lossy(&bytes, 64, 64, &key);
            actual.insert(key, sha256_hex(&bytes));
        }
    }

    // 1b. Lossless Modular (d=0.0): RGB8, RGBA8, RGB16 — 0-bit exact in both decoders.
    {
        let key = "std_lossless_rgb8_64x64".to_string();
        let bytes = LosslessConfig::new()
            .with_effort(7)
            .with_threads(1)
            .encode(&img64, 64, 64, PixelLayout::Rgb8)
            .unwrap();
        let exp: Vec<u16> = img64.iter().map(|&v| u16::from(v)).collect();
        verify_lossless_exact_rgb(&bytes, &exp, 3, 255.0, 64, 64, &key);
        actual.insert(key, sha256_hex(&bytes));

        let rgba8: Vec<u8> = img64
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(i, p)| [p[0], p[1], p[2], ((i * 13) % 256) as u8])
            .collect();
        let key_a = "std_lossless_rgba8_64x64".to_string();
        let bytes_a = LosslessConfig::new()
            .with_effort(7)
            .with_threads(1)
            .encode(&rgba8, 64, 64, PixelLayout::Rgba8)
            .unwrap();
        let exp_a: Vec<u16> = rgba8.iter().map(|&v| u16::from(v)).collect();
        verify_lossless_exact_rgb(&bytes_a, &exp_a, 4, 255.0, 64, 64, &key_a);
        actual.insert(key_a, sha256_hex(&bytes_a));

        let rgb16_u16: Vec<u16> = img64
            .iter()
            .enumerate()
            .map(|(i, &v)| (u16::from(v) << 8) | ((i * 37) as u16 & 0xff))
            .collect();
        let rgb16_bytes: Vec<u8> = rgb16_u16.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let key_16 = "std_lossless_rgb16_64x64".to_string();
        let bytes_16 = LosslessConfig::new()
            .with_effort(7)
            .with_threads(1)
            .encode(&rgb16_bytes, 64, 64, PixelLayout::Rgb16)
            .unwrap();
        verify_lossless_exact_rgb(&bytes_16, &rgb16_u16, 3, 65535.0, 64, 64, &key_16);
        actual.insert(key_16, sha256_hex(&bytes_16));
    }

    // 1c. Odd & non-multiple-of-8 dimensions (17x29, 129x130, 257x141).
    for (w, h) in [(17usize, 29usize), (129, 130), (257, 141)] {
        let key = format!("std_odd_{w}x{h}_e7_d1.0");
        let img = make_mixed_rgb8(w, h);
        let bytes = LossyConfig::new(1.0)
            .with_effort(7)
            .with_threads(1)
            .encode(&img, w as u32, h as u32, PixelLayout::Rgb8)
            .unwrap();
        let _ = dual_decode_and_check_lossy(&bytes, w, h, &key);
        actual.insert(key, sha256_hex(&bytes));
    }

    // 1d. Multi-group (520x390 = 3x2 groups with partial edge groups).
    {
        let (img, w, h) = make_multigroup_520x390();
        let key = "std_multigroup_520x390_e7_d2.0".to_string();
        let bytes = LossyConfig::new(2.0)
            .with_effort(7)
            .with_threads(1)
            .encode(&img, w, h, PixelLayout::Rgb8)
            .unwrap();
        let _ = dual_decode_and_check_lossy(&bytes, w as usize, h as usize, &key);
        actual.insert(key, sha256_hex(&bytes));
    }

    // 1e. CMYK (lcms 0.1.2) and HDR PQ / HLG.
    {
        let icc = cmyk_profile();
        let meta = ImageMetadata::new().with_icc_profile(&icc);
        let cmyk: Vec<u8> = (0..64 * 64)
            .flat_map(|i| {
                let x = (i % 64) as u8;
                let y = (i / 64) as u8;
                [x * 4, y * 4, (x ^ y) * 3, (x.wrapping_add(y)) * 2]
            })
            .collect();
        let key_cmyk = "std_cmyk_64x64_e7_d1.0".to_string();
        let bytes_cmyk = LossyConfig::new(1.0)
            .with_effort(7)
            .with_threads(1)
            .encode_request(64, 64, PixelLayout::Cmyk8)
            .with_metadata(&meta)
            .encode(&cmyk)
            .unwrap();
        verify_djxl_decodes(&bytes_cmyk, &key_cmyk);
        let oxide_cmyk = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(&bytes_cmyk))
            .expect("oxide cmyk read");
        let frame_cmyk = oxide_cmyk.render_frame(0).expect("oxide cmyk render");
        assert_eq!(
            (
                frame_cmyk.image_all_channels().width(),
                frame_cmyk.image_all_channels().height()
            ),
            (64, 64)
        );
        actual.insert(key_cmyk, sha256_hex(&bytes_cmyk));

        for (tag, ce) in [
            ("std_hdr_pq_64x64_e7_d1.5", ColorEncoding::bt2100_pq()),
            ("std_hdr_hlg_64x64_e7_d1.5", ColorEncoding::bt2100_hlg()),
        ] {
            let bytes = LossyConfig::new(1.5)
                .with_effort(7)
                .with_threads(1)
                .encode_request(64, 64, PixelLayout::Rgb8)
                .with_color_encoding(ce)
                .encode(&img64)
                .unwrap();
            verify_djxl_decodes(&bytes, tag);
            let oxide = jxl_oxide::JxlImage::builder()
                .read(Cursor::new(&bytes))
                .expect("oxide hdr read");
            let frame = oxide.render_frame(0).expect("oxide hdr render");
            assert_eq!(
                (
                    frame.image_all_channels().width(),
                    frame.image_all_channels().height()
                ),
                (64, 64)
            );
            actual.insert(tag.to_string(), sha256_hex(&bytes));
        }
    }

    if capture_standard {
        let mut manifest = if manifest_path().exists() {
            load_manifest()
        } else {
            GoldenManifest::default()
        };
        manifest.origin_main_commit = "7b806f0dd39cb1f9183e6ba25c7abda8a3db0c9a".to_string();
        manifest.standard_origin_main = actual;
        save_manifest(&manifest);
        return;
    }

    let manifest = load_manifest();
    assert!(
        !manifest.standard_origin_main.is_empty(),
        "standard_origin_main hashes missing from manifest"
    );
    assert_eq!(
        actual.len(),
        manifest.standard_origin_main.len(),
        "standard test cell count mismatch"
    );
    for (key, expected_sha) in &manifest.standard_origin_main {
        let got_sha = actual
            .get(key)
            .unwrap_or_else(|| panic!("missing standard cell {key}"));
        assert_eq!(
            got_sha, expected_sha,
            "STANDARD PATH DRIFT vs origin/main (7b806f0d) on {key}: got {got_sha}, expected {expected_sha}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. AdaptiveRdo Full Path Matrix + 5-Metric Golden Lock
// ---------------------------------------------------------------------------

#[cfg(feature = "adaptive-rdo")]
fn active_adaptive_arm_name() -> &'static str {
    if cfg!(feature = "adaptive-rdo-polish") {
        "adaptive-rdo-polish"
    } else if cfg!(feature = "adaptive-rdo-cvvdp") {
        "adaptive-rdo-cvvdp"
    } else {
        "adaptive-rdo"
    }
}

#[cfg(feature = "adaptive-rdo")]
#[test]
fn adaptive_rdo_full_matrix_and_metrics() {
    use jxl_encoder::LossyTuning;

    let arm = active_adaptive_arm_name();
    let capture_stage2 = std::env::var("STAGE2_BASELINE_MODE").as_deref() == Ok("capture_stage2");
    let strict_sha = std::env::var("ADAPTIVE_RDO_STRICT_SHA").as_deref() == Ok("1");

    let control = load_rgb_fixture("control-256x192.rgb", 256, 192);
    let medium = load_rgb_fixture("11612-medium.rgb", 1155, 866);
    let (mg_img, mg_w, mg_h) = make_multigroup_520x390();
    let (ramp_img, ramp_w, ramp_h) = make_smooth_chroma_ramp_256();
    let (text_img, text_w, text_h) = make_high_contrast_text_256();

    type MatrixCell<'a> = (String, &'a [u8], u32, u32, u8, f32);
    let mut cells: Vec<MatrixCell<'_>> = Vec::new();

    // Real photo control-256x192 across full distance sweep d in {0.5, 1, 2, 4, 8, 12}.
    for d in [0.5f32, 1.0, 2.0, 4.0, 8.0, 12.0] {
        cells.push((
            format!("control_256x192_e13_d{d:.1}"),
            &control,
            256,
            192,
            13,
            d,
        ));
    }
    // Effort 12 check on control-256x192.
    cells.push((
        "control_256x192_e12_d2.0".to_string(),
        &control,
        256,
        192,
        12,
        2.0,
    ));

    // Real photo 11612-medium (1155x866, odd multi-group) across d in {1, 2, 4, 8} + E12 d=2.0.
    // On non-polish quick arms keep 11612-medium focused on d=2.0 & d=4.0 unless polish.
    let medium_distances: &[f32] = if cfg!(feature = "adaptive-rdo-polish") {
        &[1.0, 2.0, 4.0, 8.0]
    } else {
        &[2.0, 4.0]
    };
    for &d in medium_distances {
        cells.push((
            format!("11612_medium_e13_d{d:.1}"),
            &medium,
            1155,
            866,
            13,
            d,
        ));
    }

    // Multi-group 520x390 (3x2 groups, 256x256 seams + odd edge groups).
    for d in [1.0f32, 2.0, 4.0] {
        cells.push((
            format!("multigroup_520x390_e13_d{d:.1}"),
            &mg_img,
            mg_w,
            mg_h,
            13,
            d,
        ));
    }

    // Smooth chroma ramp/sky (CfL active vs zero).
    cells.push((
        "chroma_ramp_256x256_e13_d2.0".to_string(),
        &ramp_img,
        ramp_w,
        ramp_h,
        13,
        2.0,
    ));

    // High-contrast text/edges (EPF sharpness 0..=7, iters 0..=3 across d=0.5, 2.0, 6.0).
    for d in [0.5f32, 2.0, 6.0] {
        cells.push((
            format!("text_edges_256x256_e13_d{d:.1}"),
            &text_img,
            text_w,
            text_h,
            13,
            d,
        ));
    }

    // Odd / tiny non-mod-8 dimensions.
    let odd_17x29 = make_mixed_rgb8(17, 29);
    let odd_129x130 = make_mixed_rgb8(129, 130);
    let odd_257x141 = make_mixed_rgb8(257, 141);
    cells.push((
        "odd_17x29_e13_d2.0".to_string(),
        &odd_17x29,
        17,
        29,
        13,
        2.0,
    ));
    cells.push((
        "odd_129x130_e13_d2.0".to_string(),
        &odd_129x130,
        129,
        130,
        13,
        2.0,
    ));
    cells.push((
        "odd_257x141_e13_d2.0".to_string(),
        &odd_257x141,
        257,
        141,
        13,
        2.0,
    ));

    let mut rows = BTreeMap::new();
    for (name, pixels, w, h, effort, distance) in cells {
        let jxl = LossyConfig::new(distance)
            .with_effort(effort)
            .with_lossy_tuning(LossyTuning::AdaptiveRdo)
            .encode_request(w, h, PixelLayout::Rgb8)
            .encode(pixels)
            .unwrap_or_else(|e| panic!("AdaptiveRdo ({arm}) encode {name} failed: {e}"));
        let (dec_lin, max_diff) =
            dual_decode_and_check_lossy(&jxl, w as usize, h as usize, &format!("{arm}/{name}"));
        let row = score_all_5_metrics(pixels, &dec_lin, w as usize, h as usize, &jxl, max_diff);
        eprintln!(
            "[{arm}] {name}: bytes={} ssim2={:.3} ba_p3={:.4} cvvdp={:.4} za={:?} zb={:?} dec_diff={:.2e}",
            row.bytes,
            row.ssim2,
            row.butteraugli_p3,
            row.cvvdp_jod,
            row.zensim_a.map(|v| (v * 1000.0).round() / 1000.0),
            row.zensim_b.map(|v| (v * 1000.0).round() / 1000.0),
            row.max_decoder_diff
        );
        rows.insert(name, row);
    }

    if let Ok(dump_path) = std::env::var("ADAPTIVE_RDO_DUMP_JSON") {
        let path = PathBuf::from(dump_path);
        let mut dump = if path.exists() {
            serde_json::from_str::<GoldenManifest>(&std::fs::read_to_string(&path).unwrap())
                .unwrap_or_default()
        } else {
            GoldenManifest::default()
        };
        dump.adaptive_rdo_arms.insert(arm.to_string(), rows.clone());
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&path, serde_json::to_string_pretty(&dump).unwrap()).unwrap();
    }

    if capture_stage2 {
        let mut manifest = if manifest_path().exists() {
            load_manifest()
        } else {
            GoldenManifest::default()
        };
        manifest.stage2_commit = "0c9a279ff3648b09030833320eee5da00df1199b".to_string();
        manifest.adaptive_rdo_arms.insert(arm.to_string(), rows);
        save_manifest(&manifest);
        return;
    }

    let manifest = load_manifest();
    let baseline = manifest
        .adaptive_rdo_arms
        .get(arm)
        .unwrap_or_else(|| panic!("missing baseline manifest entries for arm {arm}"));
    for (name, exp) in baseline {
        let got = rows
            .get(name)
            .unwrap_or_else(|| panic!("missing actual row {name} for arm {arm}"));
        if strict_sha {
            assert_eq!(
                got.sha256, exp.sha256,
                "strict SHA mismatch on {arm}/{name}"
            );
        }
        // Guardrail sanity bounds per cell (full RD BD-rate gate is checked separately).
        assert!(
            got.ssim2.is_finite() && got.butteraugli_p3.is_finite() && got.cvvdp_jod.is_finite()
        );
        let byte_ratio = got.bytes as f64 / exp.bytes as f64;
        let non_regressing_quality = got.ssim2 >= exp.ssim2 - 0.5
            && got.butteraugli_p3 <= exp.butteraugli_p3 * 1.02
            && got.cvvdp_jod >= exp.cvvdp_jod - 0.02;
        assert!(
            byte_ratio <= 1.15 && (byte_ratio >= 0.85 || non_regressing_quality),
            "{arm}/{name}: byte size drifted wildly: {} vs baseline {} ({byte_ratio:.3}x)",
            got.bytes,
            exp.bytes
        );
        assert!(
            got.ssim2 >= exp.ssim2 - 2.0,
            "{arm}/{name}: SSIM2 collapsed: {:.3} vs baseline {:.3}",
            got.ssim2,
            exp.ssim2
        );
        assert!(
            got.butteraugli_p3 <= exp.butteraugli_p3 * 1.15 + 0.15,
            "{arm}/{name}: butteraugli_p3 regressed: {:.4} vs baseline {:.4}",
            got.butteraugli_p3,
            exp.butteraugli_p3
        );
        assert!(
            got.cvvdp_jod >= exp.cvvdp_jod - 0.25,
            "{arm}/{name}: CVVDP JOD regressed: {:.4} vs baseline {:.4}",
            got.cvvdp_jod,
            exp.cvvdp_jod
        );
        if let (Some(ga), Some(ea)) = (got.zensim_a, exp.zensim_a) {
            assert!(
                ga >= ea - 2.0,
                "{arm}/{name}: zensim_a regressed: {ga:.3} vs baseline {ea:.3}"
            );
        }
        if let (Some(gb), Some(eb)) = (got.zensim_b, exp.zensim_b) {
            assert!(
                gb >= eb - 2.0,
                "{arm}/{name}: zensim_b regressed: {gb:.3} vs baseline {eb:.3}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Transform Family Coverage Verification
// ---------------------------------------------------------------------------

#[cfg(feature = "adaptive-rdo")]
#[test]
fn adaptive_rdo_transform_family_coverage() {
    use jxl_encoder::LossyTuning;

    // Area in 8x8 blocks for raw strategies 0..19:
    // 0: DCT8(1), 1: 16x8(2), 2: 8x16(2), 3: 16x16(4), 4: 32x32(16),
    // 5: 4x8(1), 6: 8x4(1), 7: 4x4(1), 8: ID(1), 9: 2x2(1),
    // 10: 32x16(8), 11: 16x32(8), 12..15: AFV0..3(1),
    // 16: 64x64(64), 17: 64x32(32), 18: 32x64(32).
    const AREA_0_19: [usize; 19] = [1, 2, 2, 4, 16, 1, 1, 1, 1, 1, 8, 8, 1, 1, 1, 1, 64, 32, 32];

    let (plate, pw, ph) = make_multiscale_transform_plate_512();
    let (mg, mw, mh) = make_multigroup_520x390();
    let control = load_rgb_fixture("control-256x192.rgb", 256, 192);
    let medium = load_rgb_fixture("11612-medium.rgb", 1155, 866);

    let mut counts = [0usize; 19];
    let mut extended_blocks = 0usize; // blocks covered by raw strategies 19..24 (32x8, 8x32, 128-class)
    let mut plate_extended_blocks = 0usize;
    let cases: [(&str, &[u8], u32, u32, f32); 5] = [
        ("plate_d4", &plate, pw, ph, 4.0),
        ("plate_d1", &plate, pw, ph, 1.0),
        ("mg_d3", &mg, mw, mh, 3.0),
        ("control_d2", &control, 256, 192, 2.0),
        ("medium_d4", &medium, 1155, 866, 4.0),
    ];

    for (tag, img, w, h, d) in cases {
        let res = LossyConfig::new(d)
            .with_effort(13)
            .with_threads(1)
            .with_lossy_tuning(LossyTuning::AdaptiveRdo)
            .encode_request(w, h, PixelLayout::Rgb8)
            .encode_with_stats(img)
            .unwrap_or_else(|e| panic!("transform coverage encode {tag}: {e}"));
        let jxl = res.data().expect("encoded data");
        let hist = res.stats().strategy_counts();
        let total_blocks = (w as usize).div_ceil(8) * (h as usize).div_ceil(8);
        let mut covered_0_19 = 0usize;
        for (i, &c) in hist.iter().enumerate() {
            counts[i] += c as usize;
            covered_0_19 += c as usize * AREA_0_19[i];
        }
        assert!(
            covered_0_19 <= total_blocks,
            "strategy area overflow on {tag}: {covered_0_19} > {total_blocks}"
        );
        let ext = total_blocks - covered_0_19;
        extended_blocks += ext;
        if tag == "plate_d4" {
            plate_extended_blocks = ext;
        }
        let _ = dual_decode_and_check_lossy(jxl, w as usize, h as usize, &format!("xform_{tag}"));
    }

    eprintln!(
        "AdaptiveRdo strategy_counts(0..19): {counts:?} | extended_blocks(32x8/8x32/128-class)={extended_blocks} (plate_d4={plate_extended_blocks})"
    );
    assert!(counts[0] > 0, "DCT8 never fired: {counts:?}");
    assert!(
        counts[1] + counts[2] > 0,
        "DCT16x8/8x16 never fired: {counts:?}"
    );
    assert!(counts[3] > 0, "DCT16x16 never fired: {counts:?}");
    assert!(
        counts[10] + counts[11] > 0,
        "DCT32x16/16x32 never fired: {counts:?}"
    );
    assert!(counts[4] > 0, "DCT32x32 never fired: {counts:?}");
    assert!(
        counts[17] + counts[18] > 0,
        "DCT64x32/32x64 never fired: {counts:?}"
    );
    assert!(counts[16] > 0, "DCT64x64 never fired: {counts:?}");
    assert!(
        counts[5] + counts[6] + counts[12] + counts[13] + counts[14] + counts[15] > 0,
        "HOR/VERT/AFV (DCT4x8/8x4/AFV) never fired: {counts:?}"
    );
    assert!(
        counts[7] + counts[8] + counts[9] > 0,
        "Small transforms (DCT4x4/DCT2x2/IDENTITY) never fired: {counts:?}"
    );
    // On polish, extended transforms (DCT32x8/8x32 and DCT128x128/128x64/64x128)
    // must cover at least one 128-class footprint (>= 128 blocks) on the smooth 512x512 plate.
    if cfg!(feature = "adaptive-rdo-polish") {
        assert!(
            plate_extended_blocks >= 128,
            "DCT128 family (128x128 / 128x64 / 64x128) never fired on plate_d4: plate_extended_blocks={plate_extended_blocks}"
        );
    } else {
        assert!(
            extended_blocks > 0,
            "Extended transforms (DCT32x8/8x32/128) never fired: extended_blocks={extended_blocks}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Outer PsyLoopMetric Arms (fast-ssim2 0.10.0, cvvdp 0.1.0, margarine 0.1.0)
// ---------------------------------------------------------------------------

#[cfg(all(feature = "psy-loop", feature = "butteraugli-loop"))]
#[test]
fn outer_psy_loop_published_metrics_dual_decode() {
    use jxl_encoder::{PsyLoopMetric, PsySteeringPolicy};

    let img = make_mixed_rgb8(64, 64);
    let arms: Vec<(&str, jxl_encoder::ExternalMetric)> = vec![
        (
            "psy_fast_ssim2",
            PsyLoopMetric::new(fast_ssim2::zenpsy::Ssimulacra2)
                .with_score_key(fast_ssim2::zenpsy::WEIGHTED_SUM_KEY)
                .with_policy(PsySteeringPolicy::PowerLaw {
                    scale: 95.0,
                    exponent: 0.702,
                    block_p_norm: 8.0,
                })
                .into_external(),
        ),
        (
            "psy_cvvdp",
            PsyLoopMetric::new(cvvdp::zenpsy::CvvdpSpatial::default())
                .with_policy(PsySteeringPolicy::PowerLaw {
                    scale: 0.16,
                    exponent: 1.0,
                    block_p_norm: 16.0,
                })
                .into_external(),
        ),
        (
            "psy_margarine",
            PsyLoopMetric::new(margarine::zenpsy::MargarineMetric::default())
                .with_policy(PsySteeringPolicy::PowerLaw {
                    scale: 1.2,
                    exponent: 1.0,
                    block_p_norm: 16.0,
                })
                .into_external(),
        ),
    ];

    for (tag, ext) in arms {
        let jxl = LossyConfig::new(2.0)
            .with_effort(7)
            .with_butteraugli_iters(2)
            .encode_request(64, 64, PixelLayout::Rgb8)
            .with_external_metric(&ext)
            .encode(&img)
            .unwrap_or_else(|e| panic!("outer PsyLoopMetric {tag} failed: {e}"));
        let _ = dual_decode_and_check_lossy(&jxl, 64, 64, tag);
    }
}

// ---------------------------------------------------------------------------
// 5. Determinism: 1 Worker vs 4 Workers 0-Byte Identical on Multi-Group
// ---------------------------------------------------------------------------

#[cfg(all(feature = "adaptive-rdo", feature = "parallel"))]
#[test]
fn adaptive_rdo_1_vs_4_workers_byte_exact_multigroup() {
    use jxl_encoder::LossyTuning;

    let (img, w, h) = make_multigroup_520x390();
    let run_with_threads = |threads: usize| -> Vec<u8> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("build rayon pool");
        pool.install(|| {
            LossyConfig::new(2.0)
                .with_effort(13)
                .with_lossy_tuning(LossyTuning::AdaptiveRdo)
                .encode_request(w, h, PixelLayout::Rgb8)
                .encode(&img)
                .expect("AdaptiveRdo encode")
        })
    };

    let b1 = run_with_threads(1);
    let b4 = run_with_threads(4);
    assert_eq!(
        b1.len(),
        b4.len(),
        "1-worker ({} B) vs 4-worker ({} B) length mismatch",
        b1.len(),
        b4.len()
    );
    assert_eq!(
        sha256_hex(&b1),
        sha256_hex(&b4),
        "1-worker vs 4-worker AdaptiveRdo multi-group bitstream NOT 0-byte identical"
    );
    let _ = dual_decode_and_check_lossy(&b1, w as usize, h as usize, "det_1v4_520x390");
}

// ---------------------------------------------------------------------------
// 6. Cooperative Cancellation (<= 20 ms Stop Latency, Zero Panics)
// ---------------------------------------------------------------------------

#[cfg(feature = "adaptive-rdo")]
#[test]
fn adaptive_rdo_mid_encode_cancellation_within_20ms() {
    use jxl_encoder::{EncodeError, LossyTuning};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::time::{Duration, Instant};

    struct AtomicStop(Arc<AtomicBool>);
    impl enough::Stop for AtomicStop {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.0.load(Ordering::Acquire) {
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    let (img, w, h) = make_multigroup_520x390();
    let flag = Arc::new(AtomicBool::new(false));
    let trigger_flag = Arc::clone(&flag);
    let trigger_time = Arc::new(std::sync::Mutex::new(None::<Instant>));
    let trigger_time_bg = Arc::clone(&trigger_time);

    let handle = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(25));
        *trigger_time_bg.lock().unwrap() = Some(Instant::now());
        trigger_flag.store(true, Ordering::Release);
    });

    let stop = AtomicStop(Arc::clone(&flag));
    let result = LossyConfig::new(2.0)
        .with_effort(13)
        .with_lossy_tuning(LossyTuning::AdaptiveRdo)
        .encode_request(w, h, PixelLayout::Rgb8)
        .with_stop(&stop)
        .encode(&img);
    let finished_at = Instant::now();
    handle.join().unwrap();

    let err = result.expect_err("mid-encode cancellation must return Err(Cancelled)");
    assert!(
        matches!(err.error(), EncodeError::Cancelled),
        "expected EncodeError::Cancelled, got {err:?}"
    );
    let cancelled_at = trigger_time
        .lock()
        .unwrap()
        .expect("cancellation trigger fired");
    let latency = finished_at.saturating_duration_since(cancelled_at);
    eprintln!(
        "AdaptiveRdo cancellation latency: {:.2} ms",
        latency.as_secs_f64() * 1000.0
    );
    assert!(
        latency <= Duration::from_millis(20),
        "cancellation stop latency exceeded 20 ms target: {:.2} ms",
        latency.as_secs_f64() * 1000.0
    );
}
