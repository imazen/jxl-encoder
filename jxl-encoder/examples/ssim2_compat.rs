//! Compatibility helpers for the repo's imgref-based SSIMULACRA2 harnesses.
//!
//! fast-ssim2 0.10 takes self-describing `PixelView`s. The historical test and
//! benchmark harnesses pass `imgref` images and use its documented convention:
//! integer samples are encoded sRGB, while floating-point samples are linear.

use fast_ssim2::{PixelView, Ssimulacra2Error};
use imgref::ImgRef;
use zenpixels_convert::{ColorSpace, PixelElement};

fn imgref_view<'a, T: PixelElement>(img: ImgRef<'a, T>) -> Result<PixelView<'a>, Ssimulacra2Error> {
    let color = if T::LAYOUT.sample().is_float() {
        ColorSpace::LINEAR_SRGB
    } else {
        ColorSpace::SRGB
    };
    PixelView::from_imgref(img, color)
        .map_err(|_| Ssimulacra2Error::InvalidConfiguration("invalid imgref image geometry"))
}

#[allow(dead_code)]
pub fn compute_imgref_ssimulacra2<S: PixelElement, D: PixelElement>(
    source: ImgRef<'_, S>,
    distorted: ImgRef<'_, D>,
) -> Result<f64, Ssimulacra2Error> {
    let source = imgref_view(source)?;
    let distorted = imgref_view(distorted)?;
    fast_ssim2::compute_ssimulacra2(&source, &distorted)
}

/// Compare two encoded-sRGB `f32` RGB rasters.
///
/// The pre-0.10 frame API represented transfer explicitly. These harnesses
/// store 0..1 encoded sRGB samples in `f32`; do not use this helper for linear
/// float rasters (`compute_imgref_ssimulacra2` already treats those as linear).
#[allow(dead_code)]
pub fn compute_encoded_rgbf32_ssimulacra2(
    source: &[[f32; 3]],
    distorted: &[[f32; 3]],
    width: usize,
    height: usize,
) -> Result<f64, Ssimulacra2Error> {
    let format = zenpixels_convert::PixelFormat::new(
        zenpixels_convert::SampleLayout::RGBF32,
        ColorSpace::SRGB,
    )
    .expect("valid encoded sRGB f32 format");
    let source = PixelView::new(
        bytemuck::cast_slice(source),
        width as u32,
        height as u32,
        width * 12,
        &format,
    )
    .map_err(|_| Ssimulacra2Error::InvalidConfiguration("invalid source raster"))?;
    let distorted = PixelView::new(
        bytemuck::cast_slice(distorted),
        width as u32,
        height as u32,
        width * 12,
        &format,
    )
    .map_err(|_| Ssimulacra2Error::InvalidConfiguration("invalid distorted raster"))?;
    fast_ssim2::compute_ssimulacra2(&source, &distorted)
}
