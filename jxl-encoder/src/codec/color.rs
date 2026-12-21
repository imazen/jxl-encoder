// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use alloc::{borrow::Cow, string::ToString};
use zencodec::{Metadata, UnsupportedOperation, encode::EncodePolicy};
use zenpixels::{
    ChannelOrder, ColorOrigin, ColorSpace, HdrMetadata, PixelFormat, SampleLayout, SampleType,
    Transfer,
};

use super::{CodecFailure, JXL_ENCODE_CAPS, invalid, unsupported};
use crate::PixelLayout;

/// Map a packed pixel format to its native JPEG XL input layout.
///
/// Padding-channel RGBX views are handled by the raster adapter.
pub(super) fn native_pixel_layout(desc: &PixelFormat) -> Result<PixelLayout, CodecFailure> {
    if !desc.layout().packing().is_full() {
        return Err(unsupported(UnsupportedOperation::PixelFormat));
    }
    let layout = desc.layout().order();
    let ct = desc.layout().sample();
    match (layout, ct) {
        // U8
        (ChannelOrder::Rgb, SampleType::U8) => Ok(PixelLayout::Rgb8),
        (ChannelOrder::Rgba, SampleType::U8) => Ok(PixelLayout::Rgba8),
        (ChannelOrder::Bgra, SampleType::U8) => Ok(PixelLayout::Bgra8),
        (ChannelOrder::Gray, SampleType::U8) => Ok(PixelLayout::Gray8),
        (ChannelOrder::GrayAlpha, SampleType::U8) => Ok(PixelLayout::GrayAlpha8),
        // U16
        (ChannelOrder::Rgb, SampleType::U16) => Ok(PixelLayout::Rgb16),
        (ChannelOrder::Rgba, SampleType::U16) => Ok(PixelLayout::Rgba16),
        (ChannelOrder::Gray, SampleType::U16) => Ok(PixelLayout::Gray16),
        (ChannelOrder::GrayAlpha, SampleType::U16) => Ok(PixelLayout::GrayAlpha16),
        // F32: map explicit transfer functions to jxl-encoder float layouts;
        // ICC-only color spaces (`transfer() == None`) use linear-f32 storage.
        (ChannelOrder::Rgb, SampleType::F32) => match desc.color().transfer() {
            Some(Transfer::Linear) | None => Ok(PixelLayout::RgbLinearF32),
            Some(Transfer::Pq) => Ok(PixelLayout::RgbPqF32),
            Some(Transfer::Hlg(_)) => Ok(PixelLayout::RgbHlgF32),
            Some(Transfer::Bt709) => Ok(PixelLayout::RgbBt709F32),
            Some(_) => Err(unsupported(UnsupportedOperation::PixelFormat)),
        },
        (ChannelOrder::Rgba, SampleType::F32) => match desc.color().transfer() {
            Some(Transfer::Linear) | None => Ok(PixelLayout::RgbaLinearF32),
            Some(Transfer::Pq) => Ok(PixelLayout::RgbaPqF32),
            Some(Transfer::Hlg(_)) => Ok(PixelLayout::RgbaHlgF32),
            Some(Transfer::Bt709) => Ok(PixelLayout::RgbaBt709F32),
            Some(_) => Err(unsupported(UnsupportedOperation::PixelFormat)),
        },
        (ChannelOrder::Gray, SampleType::F32)
            if matches!(desc.color().transfer(), Some(Transfer::Linear) | None) =>
        {
            Ok(PixelLayout::GrayLinearF32)
        }
        (ChannelOrder::GrayAlpha, SampleType::F32)
            if matches!(desc.color().transfer(), Some(Transfer::Linear) | None) =>
        {
            Ok(PixelLayout::GrayAlphaLinearF32)
        }
        _ => Err(unsupported(UnsupportedOperation::PixelFormat)),
    }
}
pub(super) fn default_pixel_color(gray: bool, floating_point: bool) -> ColorSpace {
    let color = if gray {
        ColorSpace::GRAY_SRGB
    } else {
        ColorSpace::SRGB
    };
    color.with_transfer(if floating_point {
        Transfer::Linear
    } else {
        Transfer::Srgb
    })
}

pub(super) fn strip_diffuse_white(color: &mut ColorSpace) {
    if let ColorSpace::Rgb { diffuse_white, .. }
    | ColorSpace::RgbCustom { diffuse_white, .. }
    | ColorSpace::Gray { diffuse_white, .. } = color
    {
        // The luminance envelope belongs to HDR metadata.
        *diffuse_white = None;
    }
}

enum JxlColorCarrier<'a> {
    Default,
    Native(crate::ColorEncoding),
    Icc(Cow<'a, [u8]>),
}

struct ColorContext<'a, 'b> {
    metadata: Option<&'a Metadata>,
    color: &'b ColorSpace,
    origin: Option<&'b ColorOrigin>,
    policy: EncodePolicy,
}

/// Prepared metadata and color signaling for a native pixel request.
pub struct PreparedPixelMetadata<'a> {
    source_metadata: Option<&'a Metadata>,
    carrier: JxlColorCarrier<'a>,
    hdr: HdrMetadata,
    hdr_bytes: [u8; 28],
    hdr_len: usize,
}

impl PreparedPixelMetadata<'_> {
    /// Native metadata borrowing the prepared ICC and HDR payloads.
    pub fn metadata(&self) -> crate::ImageMetadata<'_> {
        let mut metadata = crate::ImageMetadata::new();
        if let JxlColorCarrier::Icc(icc) = &self.carrier {
            metadata = metadata.with_icc_profile(icc.as_ref());
        }
        if let Some(meta) = &self.source_metadata {
            metadata = metadata.with_orientation(meta.orientation);
            if let Some(exif) = &meta.exif {
                metadata = metadata.with_exif(exif.strip_prefix(b"Exif\0\0").unwrap_or(exif));
            }
            if let Some(xmp) = &meta.xmp {
                metadata = metadata.with_xmp(xmp);
            }
        }
        if self.hdr_len != 0 {
            metadata = metadata.with_hcdr_payload(&self.hdr_bytes[..self.hdr_len]);
        }
        // JXL's native headroom and measured content levels are distinct.
        // Legacy inputs may only carry a peak, which still drives the tone mapping.
        if let Some(peak) = self.hdr.mastering.map(|m| m.max_luminance).or_else(|| {
            self.hdr
                .content_light_level
                .map(|cll| f32::from(cll.max_content_light_level))
        }) && peak > 0.0
        {
            metadata = metadata.with_intensity_target(peak);
        }
        metadata
    }

    /// Native color fields when color uses an enum description.
    pub fn color_encoding(&self) -> Option<&crate::ColorEncoding> {
        match &self.carrier {
            JxlColorCarrier::Native(color) => Some(color),
            _ => None,
        }
    }
}

/// Prepare native source color and metadata without reading or converting samples.
///
/// Explicit metadata takes precedence over the pixel view's HDR fields. ICC
/// and CICP provenance determine the native color carrier.
pub(super) fn prepare_native_pixel_metadata<'a>(
    layout: PixelLayout,
    color: &ColorSpace,
    origin: Option<&ColorOrigin>,
    metadata: Option<&'a Metadata>,
    hdr: HdrMetadata,
    policy: EncodePolicy,
) -> Result<PreparedPixelMetadata<'a>, CodecFailure> {
    let context = ColorContext {
        metadata,
        color,
        origin,
        policy,
    };
    let carrier = context.resolve_jxl_color(layout)?;
    let hdr = HdrMetadata::new(
        metadata
            .and_then(|meta| meta.content_light_level)
            .or(hdr.content_light_level),
        metadata
            .and_then(|meta| meta.mastering_display)
            .or(hdr.mastering),
    );
    let (hdr_bytes, hdr_len) = encode_hdr(hdr.clone())
        .ok_or_else(|| invalid("HDR mastering display is outside the hCdR grid".into()))?;
    Ok(PreparedPixelMetadata {
        source_metadata: metadata,
        carrier,
        hdr,
        hdr_bytes,
        hdr_len,
    })
}

impl<'a> ColorContext<'a, '_> {
    fn resolve_jxl_color(&self, layout: PixelLayout) -> Result<JxlColorCarrier<'a>, CodecFailure> {
        use zencodec::SourceColor;
        use zencodec::color::{ColorEmitPolicy, IccDisposition, resolve_color_emit};
        use zencodec::decode::ColorAuthority;
        use zenpixels_convert::icc_profiles::SynthesizedIcc;

        let gray = layout.is_grayscale();
        let channel_count = if gray { 1 } else { 3 };
        let mut source = SourceColor::default().with_channel_count(channel_count);
        let metadata_icc = self.metadata.and_then(|m| m.icc_profile.as_ref());
        let metadata_cicp = self.metadata.and_then(|m| m.cicp);
        let fallback = default_pixel_color(gray, layout.is_f32());
        let mut color = self.color.clone();
        if let Some(icc) = metadata_icc {
            source = source.with_icc_profile(icc.clone());
        }
        // The with_unfiltered_metadata entry point can explicitly supply the color
        // of caller-provided bytes. Checked callers reconcile those claims upstream.
        if let Some(cicp) = metadata_cicp {
            if cicp.matrix_coefficients != 0 || !cicp.full_range {
                return Err(unsupported(UnsupportedOperation::PixelFormat));
            }
            source = source
                .with_cicp(cicp)
                .with_color_authority(ColorAuthority::Cicp);
        }
        let metadata_is_provenance = self.origin.is_some_and(|origin| {
            metadata_cicp.is_some_and(|cicp| origin.cicp() == Some(cicp))
                || metadata_icc.is_some_and(|icc| origin.icc() == Some(icc))
        });
        if !metadata_is_provenance && (metadata_cicp.is_some() || metadata_icc.is_some()) {
            let samples = if gray {
                SampleLayout::GRAY8
            } else {
                SampleLayout::RGB8
            };
            color = zencodec::helpers::pixel_format_for_decoded_pixels(samples, &source, None)
                .map_err(|e| invalid(e.to_string()))?
                .color()
                .clone();
        } else if let ColorSpace::Icc { profile, .. } = &color {
            source = source.with_icc_profile(profile.clone());
        }
        strip_diffuse_white(&mut color);
        if source.cicp.is_none() {
            source.cicp = color.to_cicp_lossy();
        }
        if metadata_cicp.is_none()
            && source.icc_profile.is_none()
            && color.clone().with_alpha(zenpixels::AlphaMode::None) == fallback
        {
            return Ok(JxlColorCarrier::Default);
        }

        let plan = resolve_color_emit(
            &source,
            &color,
            &JXL_ENCODE_CAPS,
            self.policy.resolve_color(ColorEmitPolicy::Balanced),
        )
        .map_err(|e| invalid(e.to_string()))?;
        let color_encoding = plan
            .cicp
            .as_ref()
            .and_then(Self::cicp_to_jxl_color_encoding);
        let icc = match plan.icc {
            IccDisposition::Drop => None,
            IccDisposition::KeepSource => metadata_icc
                .map(|p| Cow::Borrowed(p.as_ref()))
                .or_else(|| source.icc_profile.as_ref().map(|p| Cow::Owned(p.to_vec()))),
            IccDisposition::SynthesizeFrom(cicp) | IccDisposition::SynthesizeGrayFrom(cicp) => {
                let synthesized = if gray {
                    SynthesizedIcc::for_gray_cicp(cicp)
                } else {
                    SynthesizedIcc::for_cicp(cicp)
                };
                match synthesized {
                    SynthesizedIcc::Profile(profile) => Some(profile),
                    SynthesizedIcc::NotNeeded => None,
                    _ => {
                        return Err(unsupported(UnsupportedOperation::MetadataRetention));
                    }
                }
            }
            _ => {
                return Err(unsupported(UnsupportedOperation::MetadataRetention));
            }
        };
        if let Some(icc) = icc {
            Ok(JxlColorCarrier::Icc(icc))
        } else if let Some(encoding) = color_encoding {
            Ok(JxlColorCarrier::Native(encoding))
        } else if color.with_alpha(zenpixels::AlphaMode::None) == fallback {
            Ok(JxlColorCarrier::Default)
        } else {
            Err(unsupported(UnsupportedOperation::PixelFormat))
        }
    }

    /// Map a CICP color description to a jxl-encoder enum [`ColorEncoding`],
    /// when the primaries and transfer are both expressible in JXL's enums
    /// (else `None` → keep the ICC). Rendering intent defaults to Perceptual
    /// (CICP carries none); `want_icc = false` (the enum is authoritative).
    fn cicp_to_jxl_color_encoding(cicp: &zencodec::Cicp) -> Option<crate::ColorEncoding> {
        // jxl-encoder 0.4.0 (#76) privatized `headers`; the color-encoding
        // enums live on the supported crate-root surface.
        use crate::{
            ColorEncoding, ColorSpace, Primaries, RenderingIntent, TransferFunction, WhitePoint,
        };
        let primaries = match cicp.color_primaries {
            1 => Primaries::Srgb,
            9 => Primaries::Bt2100,
            11 | 12 => Primaries::P3,
            _ => return None,
        };
        let transfer_function = match cicp.transfer_characteristics {
            1 => TransferFunction::Bt709,
            8 => TransferFunction::Linear,
            13 => TransferFunction::Srgb,
            16 => TransferFunction::Pq,
            17 => TransferFunction::Dci,
            18 => TransferFunction::Hlg,
            _ => return None,
        };
        // CICP primaries 11 = DCI-P3 (DCI white); 12 = Display-P3 (D65).
        let white_point = if cicp.color_primaries == 11 {
            WhitePoint::Dci
        } else {
            WhitePoint::D65
        };
        Some(ColorEncoding {
            color_space: ColorSpace::Rgb,
            white_point,
            custom_white_point: None,
            primaries,
            custom_primaries: None,
            transfer_function,
            rendering_intent: RenderingIntent::Relative,
            want_icc: false,
            gamma: None,
        })
    }
}
fn encode_hdr(hdr: HdrMetadata) -> Option<([u8; 28], usize)> {
    let mut payload = [0; 28];
    let mut len = 0;
    if let Some(mastering) = hdr.mastering {
        let xy = mastering
            .primaries_xy
            .into_iter()
            .flatten()
            .chain(mastering.white_point_xy);
        for (dst, value) in payload[..16].as_chunks_mut::<2>().0.iter_mut().zip(xy) {
            if !(0.0..=1.0).contains(&value) {
                return None;
            }
            *dst = ((f64::from(value) * 50_000.0 + 0.5) as u16).to_be_bytes();
        }
        for (dst, value) in payload[16..24]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip([mastering.max_luminance, mastering.min_luminance])
        {
            let units = f64::from(value) * 10_000.0 + 0.5;
            if !(0.0..=f64::from(u32::MAX)).contains(&units) {
                return None;
            }
            *dst = (units as u32).to_be_bytes();
        }
        len = 24;
    }
    if let Some(cll) = hdr.content_light_level {
        payload[len..len + 2].copy_from_slice(&cll.max_content_light_level.to_be_bytes());
        payload[len + 2..len + 4].copy_from_slice(&cll.max_frame_average_light_level.to_be_bytes());
        len += 4;
    }
    Some((payload, len))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LosslessConfig, TransferFunction};
    use zenpixels::ContentLightLevel;

    #[test]
    fn native_metadata_keeps_the_default_and_writes_pq_and_hdr() {
        let profile = prepare_native_pixel_metadata(
            PixelLayout::Rgb8,
            PixelFormat::RGB8_SRGB.color(),
            None,
            None,
            HdrMetadata::default(),
            EncodePolicy::none(),
        )
        .unwrap();
        assert!(profile.color_encoding().is_none());
        assert!(profile.metadata().icc_profile().is_none());
        let mut metadata = Metadata::default();
        metadata.content_light_level = Some(ContentLightLevel::new(530, 123));
        let pq = PixelFormat::RGB16_BT2100_PQ;
        let profile = prepare_native_pixel_metadata(
            native_pixel_layout(&pq).unwrap(),
            pq.color(),
            None,
            Some(&metadata),
            HdrMetadata::new(Some(ContentLightLevel::new(700, 100)), None),
            EncodePolicy::none(),
        )
        .unwrap();
        assert_eq!(
            profile.color_encoding().unwrap().transfer_function,
            TransferFunction::Pq
        );
        assert_eq!(profile.metadata().intensity_target(), Some(530.0));
    }

    #[test]
    fn default_metadata_preserves_a_strided_request() {
        let format = PixelFormat::RGB8_SRGB;
        let layout = native_pixel_layout(&format).unwrap();
        let prepared = prepare_native_pixel_metadata(
            layout,
            format.color(),
            None,
            None,
            HdrMetadata::default(),
            EncodePolicy::none(),
        )
        .unwrap();
        let metadata = prepared.metadata();
        let data = [1, 2, 3, 4, 5, 6, 127, 127, 7, 8, 9, 10, 11, 12, 127, 127];
        let cfg = LosslessConfig::new().with_threads(1);
        let request = || cfg.encode_request(2, 2, layout).with_row_stride(8);
        assert_eq!(
            request().with_metadata(&metadata).encode(&data).unwrap(),
            request().encode(&data).unwrap()
        );
    }
}
