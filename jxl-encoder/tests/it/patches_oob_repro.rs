// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Regression for an OOB index panic in `vardct/patches.rs`
//! `find_text_like_patches` (DoS vector — same class as the LZ77 panic
//! patched in commit 1498053).
//!
//! Surfaced in zen-metrics sweep v11 on
//! `size-dense-renders/4cd...sz1280.png` after a butteraugli NaN
//! cascade left a corrupted BFS queue:
//!
//! ```text
//! thread '...' panicked at vardct/patches.rs:558:
//! index out of bounds: the len is 817920 but the index is 1073835134
//! ```
//!
//! The bad index `1073835134 = 0x4000B6BE` has bit 30 set — the same
//! corruption pattern as the LZ77 crash, suggesting a shared upstream
//! cause (NaN/Inf flowing into integer casts, possibly via the
//! `unsafe-performance` MaybeUninit scratch buffers — see
//! `vardct/common.rs`).
//!
//! ## Fix
//!
//! Three layers of defense added in this branch:
//!
//! 1. BFS pop in `find_text_like_patches` validates queue items at
//!    extraction time (commit 1498053).
//! 2. DFS pop in the same fn now does the same (this branch).
//! 3. NaN/Inf in XYB planes is sanitized to 0.0 before patches /
//!    splines / quant see them. The butteraugli loop also clamps NaN
//!    in `quant_field_float` after each iteration (this branch).
//!
//! The test below exercises the patches code path with the configurations
//! and content shapes that v11 reproduced on. It does NOT include the
//! exact `_sz1280.png` fixture (binary too large for inline inclusion;
//! tracked separately for fuzz-corpus pickup).

use jxl_encoder::{LossyConfig, PixelLayout};

/// Build a 1280×800 RGB8 image whose content shape triggers patches
/// detection (large flat areas, periodic repeats, hard edges) and is
/// known to push the butteraugli loop into the divergent regime that
/// previously cascaded NaN through to patches.
fn make_patches_trigger(width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            // Five-band layout: large solid background + repeated small
            // squares + alternating stripes + a soft gradient + noise.
            let band = x / 256;
            let (r, g, b) = match band % 5 {
                0 => (240u8, 240, 240), // background flat
                1 => {
                    // Periodic 16×16 squares (patch-friendly)
                    if (x / 16 + y / 16) & 1 == 0 {
                        (32, 32, 32)
                    } else {
                        (224, 224, 224)
                    }
                }
                2 => {
                    // 1-px stripes (high frequency, butteraugli-stressing)
                    if y & 1 == 0 { (255, 0, 0) } else { (0, 0, 255) }
                }
                3 => {
                    // Smooth gradient
                    let t = ((x % 256) as u32 * 255 / 255) as u8;
                    (t, t, t)
                }
                _ => {
                    // Pseudo-random per-pixel noise (deterministic)
                    let n = ((x * 31 + y * 17) ^ 0x55) as u8;
                    (n, n.wrapping_add(0x40), n.wrapping_add(0x80))
                }
            };
            out[i] = r;
            out[i + 1] = g;
            out[i + 2] = b;
        }
    }
    out
}

#[test]
fn patches_does_not_panic_on_high_freq_trigger() {
    let (w, h) = (1280u32, 800u32);
    let pixels = make_patches_trigger(w, h);

    // Exact configuration shape from the v11 sweep: high distance +
    // butteraugli iterations + e9 = the divergent regime where NaN
    // had been observed to reach patches detection.
    let bytes = LossyConfig::new(4.0)
        .with_effort(9)
        .with_butteraugli_iters(2)
        .encode(&pixels, w, h, PixelLayout::Rgb8)
        .expect("encode panicked or errored on patches trigger");
    assert_eq!(&bytes[..2], &[0xFF, 0x0A], "missing JXL signature");
}

#[test]
fn patches_does_not_panic_across_distance_grid() {
    // Sweep across the distance × effort grid that v11 reproduced on.
    let (w, h) = (256u32, 256u32);
    let pixels = make_patches_trigger(w, h);
    for distance in [0.5f32, 1.0, 2.0, 4.0, 8.0] {
        for effort in [5u8, 7, 9] {
            let bytes = LossyConfig::new(distance)
                .with_effort(effort)
                .encode(&pixels, w, h, PixelLayout::Rgb8)
                .unwrap_or_else(|e| panic!("encode failed for d={distance} e={effort}: {e:?}"));
            assert_eq!(
                &bytes[..2],
                &[0xFF, 0x0A],
                "missing JXL signature for d={distance} e={effort}",
            );
        }
    }
}

#[test]
fn patches_handles_all_zero_input() {
    // All-zero RGB → XYB(0, 0, 0) (cbrt(bias) - cbrt(bias) = 0). This is
    // a finite, well-defined "all black" image — the encoder should
    // produce a valid bitstream without exercising any NaN-handling
    // path. Asserts upgraded in debug builds: `sanitize_xyb_planes`
    // would fire its debug_assert! if the XYB transform leaked
    // non-finite values for this input. (Originally written as a
    // "NaN-inducing" test under the mistaken belief that `log(0) = -Inf`
    // would fire — the real opsin transform is `cbrt(mixed + bias)`,
    // which is finite at zero. Renamed and re-purposed as a
    // "finite-input-stays-finite" smoke test.)
    let (w, h) = (256u32, 256u32);
    let pixels = vec![0u8; (w * h * 3) as usize];
    let bytes = LossyConfig::new(2.0)
        .with_effort(9)
        .with_butteraugli_iters(2)
        .encode(&pixels, w, h, PixelLayout::Rgb8)
        .expect("encode failed on all-zero (all-black) input");
    assert_eq!(&bytes[..2], &[0xFF, 0x0A], "missing JXL signature");
}

#[cfg(feature = "adaptive-rdo")]
#[test]
fn adaptive_rdo_dual_pass_patches_shrink_and_roundtrip() {
    use jxl_encoder::LossyTuning;

    let (w, h) = (256u32, 256u32);
    let (wu, hu) = (w as usize, h as usize);
    let paint_glyph = |buf: &mut [u8], x0: usize, y0: usize, c: [u8; 3]| {
        for dy in 0..10 {
            for dx in [0usize, 1, 6, 7] {
                let i = ((y0 + dy) * wu + (x0 + dx)) * 3;
                buf[i..i + 3].copy_from_slice(&c);
            }
        }
        for dy in 4..6 {
            for dx in 0..8 {
                let i = ((y0 + dy) * wu + (x0 + dx)) * 3;
                buf[i..i + 3].copy_from_slice(&c);
            }
        }
    };

    // Regime 1: Light flat UI with anti-aliased kerning fringe joining glyphs
    // across each row (exact-pass wins over gentle-pass).
    let mut light_ui = vec![248u8; wu * hu * 3];
    for gy in 0..8 {
        let y0 = 16 + gy * 28;
        for x in 16..180 {
            let i = ((y0 + 5) * wu + x) * 3;
            light_ui[i..i + 3].copy_from_slice(&[224, 224, 224]);
        }
        for gx in 0..6 {
            paint_glyph(&mut light_ui, 20 + gx * 24, y0, [16, 16, 16]);
        }
    }

    // Regime 2: Dark UI with bright + dim glyphs (gentle-pass wins over
    // exact-pass because exact BFS swallows the low-contrast dim glyphs).
    let mut dark_ui = vec![28u8; wu * hu * 3];
    for gy in 0..3 {
        for gx in 0..6 {
            paint_glyph(&mut dark_ui, 16 + gx * 36, 16 + gy * 28, [230, 230, 230]);
        }
    }
    for gy in 4..8 {
        for gx in 0..6 {
            paint_glyph(&mut dark_ui, 16 + gx * 36, 16 + gy * 28, [56, 56, 56]);
        }
    }

    // Regime 3: Subtle sRGB8 blue-channel ripple (1/255 step every 2 rows).
    // Every 4x4 block spans both b=240 and b=241 so exact-only finds zero flat
    // seeds (`e9_on == e9_off`), while the weighted XYB step (~0.0038) stays
    // below `GENTLE_STEP_MAX = 0.006` so gentle-gradient BFS seeds the whole
    // background and recovers every glyph.
    let mut grad_doc = vec![0u8; wu * hu * 3];
    for y in 0..hu {
        let b = 240u8 + (((y / 2) & 1) as u8);
        for x in 0..wu {
            let i = (y * wu + x) * 3;
            grad_doc[i] = 240;
            grad_doc[i + 1] = 240;
            grad_doc[i + 2] = b;
        }
    }
    for gy in 0..8 {
        for gx in 0..6 {
            paint_glyph(&mut grad_doc, 16 + gx * 36, 16 + gy * 28, [18, 18, 18]);
        }
    }

    // Verify Regime 3 truly exercises the gentle fallback (not exact): standard
    // effort 9 uses exact-only patches and must produce identical bytes with
    // patches on vs off on `grad_doc`.
    let e9_on = LossyConfig::new(1.0)
        .with_effort(9)
        .with_patches(true)
        .encode(&grad_doc, w, h, PixelLayout::Rgb8)
        .expect("e9 grad_doc patches on");
    let e9_off = LossyConfig::new(1.0)
        .with_effort(9)
        .with_patches(false)
        .encode(&grad_doc, w, h, PixelLayout::Rgb8)
        .expect("e9 grad_doc patches off");
    assert_eq!(
        e9_on, e9_off,
        "grad_doc must have zero exact flat seeds so only the gentle pass fires"
    );

    for (label, pixels) in [
        ("light_aa_ui", &light_ui),
        ("dark_low_contrast_ui", &dark_ui),
        ("smooth_grad_doc", &grad_doc),
    ] {
        let bytes = LossyConfig::new(1.0)
            .with_effort(12)
            .with_lossy_tuning(LossyTuning::AdaptiveRdo)
            .with_patches(true)
            .encode(pixels, w, h, PixelLayout::Rgb8)
            .unwrap_or_else(|e| panic!("AdaptiveRdo encode failed for {label}: {e:?}"));
        let bytes_no_patches = LossyConfig::new(1.0)
            .with_effort(12)
            .with_lossy_tuning(LossyTuning::AdaptiveRdo)
            .with_patches(false)
            .encode(pixels, w, h, PixelLayout::Rgb8)
            .unwrap_or_else(|e| panic!("AdaptiveRdo no-patches encode failed for {label}: {e:?}"));
        assert_eq!(
            &bytes[..2],
            &[0xFF, 0x0A],
            "missing JXL signature ({label})"
        );
        assert!(
            bytes.len() < bytes_no_patches.len(),
            "{label}: patches must fire and shrink the file (on={} B vs off={} B)",
            bytes.len(),
            bytes_no_patches.len()
        );

        let img = jxl_oxide::JxlImage::builder()
            .read(std::io::Cursor::new(&bytes))
            .unwrap_or_else(|e| panic!("jxl-oxide read failed ({label}): {e:?}"));
        assert_eq!(
            (img.width(), img.height()),
            (w, h),
            "dims mismatch ({label})"
        );
        let render = img
            .render_frame(0)
            .unwrap_or_else(|e| panic!("jxl-oxide render failed ({label}): {e:?}"));
        let dec = render.image_all_channels();
        let buf = dec.buf();
        assert_eq!(buf.len(), wu * hu * 3, "channel count mismatch ({label})");
        let mae: f64 = buf
            .iter()
            .zip(pixels.iter())
            .map(|(&d, &s)| (f64::from(d.clamp(0.0, 1.0)) * 255.0 - f64::from(s)).abs())
            .sum::<f64>()
            / buf.len() as f64;
        assert!(
            mae < 4.0,
            "{label}: decoded MAE {mae:.3} too high (patches/VarDCT mismatch?)"
        );
    }
}
