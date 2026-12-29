// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Lossy Modular encoder (`LossyConfig::with_modular(true)` / `cjxl -m 1`).
//!
//! Provides two lossy modular engines controlled by `LossyConfig::with_modular_squeeze`:
//!
//! 1. **XYB Haar Squeeze + Subband Deadzone + Modular EPF + XYB Patches**
//!    ([`squeeze_xyb`]; default for images with area `> 144` pixels, all
//!    float/HDR inputs, and `modular_squeeze = Some(true)`):
//!    - Converts linear RGB -> XYB (`xyb_encoded = true`), preserving Display P3,
//!      BT.2020, PQ/HLG HDR, and ICC metadata.
//!    - Uses fast content analysis ([`analysis`]) to tune deadzone thresholds,
//!      per-group UI/photo deadzones, XYB patch dictionary extraction, LZ77
//!      gating, and Modular EPF strength.
//!    - Applies SIMD Haar Squeeze (`jxl-encoder-simd`) + per-subband quantizers
//!      ([`quant`]), parallel per-box MA-tree learning with cross-channel
//!      reference properties and homogeneous multi-predictor selection
//!      ([`tree_skeleton`], [`tree_learn`], [`tree_collect`]), and parallel
//!      section encoding across `LfGlobal`, `LfGroups`, and `PassGroups`
//!      ([`framing`]).
//!
//! 2. **Closed-Loop Predictive Quantization** ([`closed_loop`]; default for
//!    tiny integer images with area `<= 144` pixels, or explicitly selected via
//!    `modular_squeeze = Some(false)` on integer pixel layouts):
//!    - Operates in native RGB/Gray (`xyb_encoded = false`) with lossless YCoCg RCT.
//!    - Quantizes in raster order using reconstructed neighbors
//!      (`pred = Gradient(recon_neighbors)`, `recon = pred + k * q`) so error
//!      does not drift across scanlines.

mod analysis;
mod closed_loop;
mod framing;
mod quant;
mod squeeze_xyb;
mod tree_collect;
mod tree_learn;
mod tree_skeleton;

pub(crate) use analysis::analyze_content_u8;
pub(crate) use closed_loop::encode_lossy_modular_closed_loop;
pub(crate) use squeeze_xyb::{SqueezeRgbInput, encode_lossy_modular_squeeze_xyb};

use super::channel::Channel;
use crate::entropy_coding::lz77::Lz77Method;
use crate::error::{Error, Result};
use crate::headers::color_encoding::{ColorEncoding, TransferFunction};
use crate::headers::extra_channels::ExtraChannelInfo;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

/// Content classification driving lossy modular deadzone, EPF, patch, and LZ77 tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LossyModularClass {
    Photo,
    ScreenUiText,
    FlatVectorArt,
    Hybrid,
}

/// Fast physical content summary computed in `< 0.5 ms` on source pixels.
#[derive(Debug, Clone)]
pub(crate) struct ContentAnalysis {
    pub class: LossyModularClass,
    pub group_is_ui: Vec<bool>,
    pub has_text_edges: bool,
}

impl ContentAnalysis {
    /// Default photographic analysis for layouts that skip the 8-bit content probe.
    pub(crate) fn photo(num_groups: usize) -> Self {
        Self {
            class: LossyModularClass::Photo,
            group_is_ui: vec![false; num_groups],
            has_text_edges: false,
        }
    }
}

/// Resolved request parameters passed into the lossy modular encoder.
pub(crate) struct LossyModularRequest<'a> {
    pub width: usize,
    pub height: usize,
    pub distance: f32,
    pub effort: u8,
    pub modular_squeeze: Option<bool>,
    pub group_size_shift: Option<u8>,
    pub alpha_distance: Option<f32>,
    pub epf_level: i32,
    pub patches_override: Option<bool>,
    pub lz77_override: Option<bool>,
    pub lz77_method: Lz77Method,
    pub is_grayscale: bool,
    pub bit_depth: u32,
    pub float_sample: bool,
    pub exponent_bits: u32,
    /// Original input float bit depth `(float_sample, bits_per_sample, exponent_bits)`
    /// when caller supplied float pixels (`Some` for f16/f32 layouts, `None` for integer).
    pub source_bit_depth: Option<(bool, u32, u32)>,
    pub color_encoding: ColorEncoding,
    pub icc_profile: Option<&'a [u8]>,
    pub orientation: crate::headers::file_header::Orientation,
    pub intensity_target: f32,
    pub min_nits: f32,
    pub relative_to_max_display: bool,
    pub linear_below: f32,
    pub intrinsic_size: Option<(u32, u32)>,
    pub extra_channel_infos: Vec<ExtraChannelInfo>,
    pub content_hint: Option<crate::effort::ImageContentClass>,
    pub budget: Option<&'a Arc<crate::budget::MemoryBudget>>,
    pub stop: Option<&'a dyn enough::Stop>,
}

/// Choose modular `group_size_shift` (`0=128, 1=256, 2=512, 3=1024`).
pub(crate) fn resolve_group_size_shift(w: usize, h: usize, explicit: Option<u8>) -> u32 {
    if let Some(s) = explicit {
        return (s.min(3)) as u32;
    }
    if w <= 128 && h <= 128 {
        0
    } else if w <= 256 && h <= 256 {
        1
    } else if w <= 400 && h <= 400 {
        2
    } else {
        1
    }
}

/// Returns `true` if any sample in `ch` falls outside the signed 16-bit range.
#[inline]
pub(super) fn channel_exceeds_i16(ch: &Channel) -> bool {
    ch.data()
        .iter()
        .any(|&v| v < i16::MIN as i32 || v > i16::MAX as i32)
}

/// Choose whether to run Engine 1 (XYB Squeeze + Patches + EPF) or Engine 2
/// (Closed-Loop Predictive in native RGB/YCoCg).
pub(crate) fn should_use_squeeze_xyb(
    req: &LossyModularRequest<'_>,
    has_integer_source: bool,
) -> bool {
    if let Some(forced) = req.modular_squeeze {
        return forced;
    }
    if !has_integer_source
        || req.float_sample
        || matches!(
            req.color_encoding.transfer_function,
            TransferFunction::Pq | TransferFunction::Hlg
        )
    {
        return true;
    }
    // Tiny images (area <= 144 px, including <= 12x12 and thin 1xN strips):
    // closed-loop predictive avoids multi-level Squeeze quality loss and overhead.
    req.width.saturating_mul(req.height) > 144
}

/// Convert `ExtraChannel` slices into modular `Channel` planes for lossy modular encoding.
pub(crate) fn extra_channels_to_modular(
    extras: &[crate::api::ExtraChannel<'_>],
    w: usize,
    h: usize,
    budget: Option<&Arc<crate::budget::MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Vec<Channel>> {
    let mut out = Vec::with_capacity(extras.len());
    for ec in extras {
        crate::error::check_stop(stop)?;
        let (ec_w, ec_h) = ec.downsampled_dims(w, h);
        let shift = ec.info().dim_shift;
        let mut ch = Channel::new_with_budget(ec_w, ec_h, budget)?;
        ch.hshift = shift;
        ch.vshift = shift;
        let dst = ch.data_mut();
        match ec.data() {
            crate::api::ExtraChannelBuf::U8(d) => {
                if d.len() != ec_w * ec_h {
                    return Err(Error::InvalidInput(
                        "extra channel u8 length mismatch".into(),
                    ));
                }
                for (o, &v) in dst.iter_mut().zip(d.iter()) {
                    *o = v as i32;
                }
            }
            crate::api::ExtraChannelBuf::U16(d) => {
                if d.len() != ec_w * ec_h {
                    return Err(Error::InvalidInput(
                        "extra channel u16 length mismatch".into(),
                    ));
                }
                for (o, &v) in dst.iter_mut().zip(d.iter()) {
                    *o = v as i32;
                }
            }
            crate::api::ExtraChannelBuf::F32(d) => {
                if d.len() != ec_w * ec_h {
                    return Err(Error::InvalidInput(
                        "extra channel f32 length mismatch".into(),
                    ));
                }
                if ec.info().bit_depth.float_sample {
                    for (o, &v) in dst.iter_mut().zip(d.iter()) {
                        *o = super::float_pack::float_to_int_sample(
                            v,
                            ec.info().bit_depth.bits_per_sample,
                            ec.info().bit_depth.exponent_bits,
                        )
                        .map_err(|e| Error::InvalidInput(alloc::format!("{e:?}")))?;
                    }
                } else {
                    let scale = ((1u64 << ec.info().bit_depth.bits_per_sample.min(24)) - 1) as f32;
                    for (o, &v) in dst.iter_mut().zip(d.iter()) {
                        *o = (v.clamp(0.0, 1.0) * scale + 0.5) as i32;
                    }
                }
            }
        }
        out.push(ch);
    }
    Ok(out)
}
