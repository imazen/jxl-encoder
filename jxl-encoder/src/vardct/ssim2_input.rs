// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Shared linear-RGB `f32` input adaptation for published `fast-ssim2`.

/// Wrap a tightly packed linear-sRGB `RGBF32` raster as a self-describing
/// `fast-ssim2` pixel view.
pub(crate) fn linear_rgbf32_view(
    pixels: &[[f32; 3]],
    width: usize,
    height: usize,
) -> Result<fast_ssim2::PixelView<'_>, fast_ssim2::Ssimulacra2Error> {
    let w = u32::try_from(width).map_err(|_| {
        fast_ssim2::Ssimulacra2Error::InvalidConfiguration("linear RGB width overflow")
    })?;
    let h = u32::try_from(height).map_err(|_| {
        fast_ssim2::Ssimulacra2Error::InvalidConfiguration("linear RGB height overflow")
    })?;
    let expected =
        width
            .checked_mul(height)
            .ok_or(fast_ssim2::Ssimulacra2Error::InvalidConfiguration(
                "linear RGB dimensions overflow",
            ))?;
    if pixels.len() < expected {
        return Err(fast_ssim2::Ssimulacra2Error::InvalidConfiguration(
            "linear RGB buffer shorter than width * height",
        ));
    }
    let stride = width.checked_mul(core::mem::size_of::<[f32; 3]>()).ok_or(
        fast_ssim2::Ssimulacra2Error::InvalidConfiguration("linear RGB stride overflow"),
    )?;
    fast_ssim2::PixelView::new(
        bytemuck::cast_slice(&pixels[..expected]),
        w,
        h,
        stride,
        fast_ssim2::PixelFormat::RGBF32_LINEAR,
    )
    .map_err(|_| fast_ssim2::Ssimulacra2Error::InvalidConfiguration("invalid linear RGB raster"))
}
