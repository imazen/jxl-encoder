// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Convenience functions for encoding pixel buffers to JPEG XL.
//!
//! These functions wrap [`LossyConfig`] and [`LosslessConfig`] with typed
//! pixel-format helpers so callers can encode an [`ImgRef`] in a single call
//! without manually extracting bytes or choosing a [`PixelLayout`].
//!
//! Enable the `convenience` feature to use this module.

use alloc::vec::Vec;

use imgref::ImgRef;
use rgb::alt::BGRA;
use rgb::{Gray, Rgb, Rgba};

use crate::api::{At, EncodeError, LosslessConfig, LossyConfig, PixelLayout};

/// Encode RGB8 pixels to lossy JXL.
pub fn encode_rgb8(img: ImgRef<Rgb<u8>>, config: &LossyConfig) -> Result<Vec<u8>, At<EncodeError>> {
    let (buf, w, h) = img.to_contiguous_buf();
    let bytes: &[u8] = bytemuck::cast_slice(&buf);
    config.encode(bytes, w as u32, h as u32, PixelLayout::Rgb8)
}

/// Encode RGBA8 pixels to lossy JXL.
pub fn encode_rgba8(
    img: ImgRef<Rgba<u8>>,
    config: &LossyConfig,
) -> Result<Vec<u8>, At<EncodeError>> {
    let (buf, w, h) = img.to_contiguous_buf();
    let bytes: &[u8] = bytemuck::cast_slice(&buf);
    config.encode(bytes, w as u32, h as u32, PixelLayout::Rgba8)
}

/// Encode Gray8 pixels to lossy JXL (expanded to RGB).
pub fn encode_gray8(
    img: ImgRef<Gray<u8>>,
    config: &LossyConfig,
) -> Result<Vec<u8>, At<EncodeError>> {
    let (buf, w, h) = img.to_contiguous_buf();
    let bytes = gray_to_rgb_bytes(&buf);
    config.encode(&bytes, w as u32, h as u32, PixelLayout::Rgb8)
}

/// Encode BGRA8 pixels to lossy JXL (native BGRA path, no swizzle).
pub fn encode_bgra8(
    img: ImgRef<BGRA<u8>>,
    config: &LossyConfig,
) -> Result<Vec<u8>, At<EncodeError>> {
    let (buf, w, h) = img.to_contiguous_buf();
    let bytes: &[u8] = bytemuck::cast_slice(&buf);
    config.encode(bytes, w as u32, h as u32, PixelLayout::Bgra8)
}

/// Encode RGB8 pixels to lossless JXL.
pub fn encode_rgb8_lossless(
    img: ImgRef<Rgb<u8>>,
    config: &LosslessConfig,
) -> Result<Vec<u8>, At<EncodeError>> {
    let (buf, w, h) = img.to_contiguous_buf();
    let bytes: &[u8] = bytemuck::cast_slice(&buf);
    config.encode(bytes, w as u32, h as u32, PixelLayout::Rgb8)
}

/// Encode lossless RGB8, trying extra configurations for low-color or near-gray images.
///
/// Most images use a single effort-9 encode. For images with at most 256 colors
/// or at least 99% near-gray pixels, try three more configurations and return
/// the shortest complete codestream. Ties favor the first candidate. Any
/// encoding failure is returned to the caller.
///
/// This experimental policy can change between versions. Use
/// [`encode_rgb8_lossless`] to select a specific configuration.
#[cfg(feature = "__expert")]
pub fn encode_rgb8_lossless_trials(img: ImgRef<'_, Rgb<u8>>) -> Result<Vec<u8>, At<EncodeError>> {
    use crate::LosslessInternalParams;

    // Pack strided input once for both classification and all trials.
    let (pixels, w, h) = img.to_contiguous_buf();
    let encode = |config: LosslessConfig| {
        config.encode(
            bytemuck::cast_slice(&pixels),
            w as u32,
            h as u32,
            PixelLayout::Rgb8,
        )
    };
    let lloyd = LosslessInternalParams {
        lloyd_max_buckets: Some(true),
        ..Default::default()
    };
    let mut best = encode(
        LosslessConfig::new()
            .with_effort(9)
            .with_internal_params(lloyd.clone())
            .with_modular_palette_colors(Some(0)),
    )?;
    if !needs_extra_trials(&pixels) {
        return Ok(best);
    }

    for config in [
        LosslessConfig::new()
            .with_effort(9)
            .with_internal_params(LosslessInternalParams {
                tree_learn_seeds: Some(2),
                ..Default::default()
            }),
        LosslessConfig::new()
            .with_effort(10)
            .with_internal_params(lloyd)
            .with_modular_palette_colors(Some(0)),
        LosslessConfig::new()
            .with_effort(10)
            .with_internal_params(LosslessInternalParams {
                tree_sample_fraction: Some(0.0),
                tree_max_samples_fixed: Some(8192),
                ..Default::default()
            }),
    ] {
        let candidate = encode(config)?;
        if candidate.len() < best.len() {
            best = candidate;
        }
    }
    Ok(best)
}

#[cfg(feature = "__expert")]
fn needs_extra_trials(pixels: &[Rgb<u8>]) -> bool {
    let mut colors = alloc::collections::BTreeSet::new();
    let mut chromatic = 0;
    for &Rgb { r, g, b } in pixels {
        if colors.len() <= 256 {
            colors.insert((r, g, b));
        }
        if r.max(g).max(b) - r.min(g).min(b) > 8 {
            chromatic += 1;
        }
        if colors.len() > 256 && chromatic > pixels.len() / 100 {
            return false;
        }
    }
    true
}

/// Encode RGBA8 pixels to lossless JXL.
pub fn encode_rgba8_lossless(
    img: ImgRef<Rgba<u8>>,
    config: &LosslessConfig,
) -> Result<Vec<u8>, At<EncodeError>> {
    let (buf, w, h) = img.to_contiguous_buf();
    let bytes: &[u8] = bytemuck::cast_slice(&buf);
    config.encode(bytes, w as u32, h as u32, PixelLayout::Rgba8)
}

/// Encode BGRA8 pixels to lossless JXL (native BGRA path, no swizzle).
pub fn encode_bgra8_lossless(
    img: ImgRef<BGRA<u8>>,
    config: &LosslessConfig,
) -> Result<Vec<u8>, At<EncodeError>> {
    let (buf, w, h) = img.to_contiguous_buf();
    let bytes: &[u8] = bytemuck::cast_slice(&buf);
    config.encode(bytes, w as u32, h as u32, PixelLayout::Bgra8)
}

/// Encode Gray8 pixels to lossless JXL.
pub fn encode_gray8_lossless(
    img: ImgRef<Gray<u8>>,
    config: &LosslessConfig,
) -> Result<Vec<u8>, At<EncodeError>> {
    let (buf, w, h) = img.to_contiguous_buf();
    let bytes: &[u8] = bytemuck::cast_slice(&buf);
    config.encode(bytes, w as u32, h as u32, PixelLayout::Gray8)
}

/// Expand grayscale pixels to RGB bytes (3 bytes per pixel).
pub(crate) fn gray_to_rgb_bytes(pixels: &[Gray<u8>]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(pixels.len() * 3);
    for g in pixels {
        let v = g.value();
        bytes.push(v);
        bytes.push(v);
        bytes.push(v);
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "__expert")]
    #[test]
    fn lossless_trial_boundaries() {
        let mut pixels: Vec<_> = (0..=255).map(|r| Rgb::new(r, 0, 255)).collect();
        assert!(needs_extra_trials(&pixels));
        pixels.push(Rgb::new(0, 0, 254));
        assert!(!needs_extra_trials(&pixels));

        // More than 256 colors, exactly 99% within the inclusive spread of 8.
        let mut pixels: Vec<_> = (0..300)
            .map(|i| {
                let v = (i % 200) as u8;
                Rgb::new(v, v + (i / 200) as u8, v + 8)
            })
            .collect();
        pixels[..3].fill(Rgb::new(0, 0, 9));
        assert!(needs_extra_trials(&pixels));
        pixels[3] = Rgb::new(9, 0, 0);
        assert!(!needs_extra_trials(&pixels));
    }

    #[cfg(feature = "__expert")]
    #[test]
    fn strided_lossless_trials_preserve_rgb() {
        for palette in [true, false] {
            let pixels: Vec<_> = (0..33 * 48)
                .map(|i| {
                    let x = (i % 48) as u8;
                    let y = (i / 48) as u8;
                    if palette && x < 41 {
                        Rgb::new(x % 5, y % 3, 128)
                    } else {
                        Rgb::new(x, y, 255)
                    }
                })
                .collect();
            let img = ImgRef::new_stride(&pixels, 41, 33, 48);
            let encoded = encode_rgb8_lossless_trials(img).unwrap();
            let decoded = zenjxl_decoder::decode(&encoded).unwrap();
            assert_eq!(
                (decoded.width, decoded.height, decoded.channels),
                (41, 33, 4)
            );
            let expected: Vec<_> = img.pixels().flat_map(|p| [p.r, p.g, p.b, 255]).collect();
            assert_eq!(decoded.data, expected);
        }
    }

    /// Regression guard for the convenience wrappers' trace preservation.
    /// Each `encode_*` now returns `*Config::encode(...)`'s `At<EncodeError>`
    /// DIRECTLY (no `.map_err(|e| e.decompose().0)`), so any encode error must
    /// carry the whereat trace. We exercise that delegated method with a buffer
    /// too small for the claimed dimensions (`InvalidInput`) and assert the
    /// trace survives. (A convenience fn can't be driven to error through
    /// `ImgRef`, which rejects degenerate dimensions at construction.)
    #[test]
    fn convenience_encode_error_preserves_whereat_trace() {
        let cfg = LossyConfig::new(1.0);
        // 3 bytes cannot hold a 4×4 RGB image (needs 48) → InvalidInput.
        let err = cfg.encode(&[0u8; 3], 4, 4, PixelLayout::Rgb8).unwrap_err();
        assert!(
            err.frame_count() >= 1,
            "whereat trace lost on encode error: {err:?}"
        );
    }
}
