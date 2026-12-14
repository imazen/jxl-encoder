// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Visual salience focus configuration, externally supplied or auto-detected
//! saliency maps (`zensally` + `zensally-micro`), and per-block encoder weights.

use alloc::format;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "saliency")]
use super::PixelLayout;
use super::{EncodeError, Result};
use whereat::at;

/// Configuration for salience-guided perceptual bit allocation in lossy VarDCT
/// encoding.
///
/// When active (via [`crate::LossyConfig::with_salience_focus`] or
/// [`crate::EncodeRequest::with_salience_map`]), the encoder shifts quantization
/// precision gently toward visually salient foreground subjects and faces while
/// preserving the frame's geometric-mean quantizer budget so total file size
/// stays close to the requested distance.
///
/// Uniform or flat scenes (such as text or UI screenshots without a distinct
/// focal subject) are automatically detected via low salience contrast and left
/// untouched.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SalienceFocusConfig {
    strength: f32,
    face_boost: f32,
    max_background_relax: f32,
    protect_skin_chroma: bool,
}

impl Default for SalienceFocusConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl SalienceFocusConfig {
    /// Create a salience focus configuration with calibrated defaults:
    /// - `strength = 0.35`
    /// - `face_boost = 0.45`
    /// - `max_background_relax = 0.18`
    /// - `protect_skin_chroma = true`
    pub const fn new() -> Self {
        Self {
            strength: 0.35,
            face_boost: 0.45,
            max_background_relax: 0.18,
            protect_skin_chroma: true,
        }
    }

    /// Overall strength of salience-guided bit allocation in `0.0..=1.0`.
    ///
    /// `0.0` disables salience modulation; `0.35` is the default balanced
    /// strength; values up to `1.0` concentrate more bits on focal regions.
    pub const fn with_strength(mut self, strength: f32) -> Self {
        self.strength = clamp_f32(strength, 0.0, 1.0);
        self
    }

    /// Additional salience boost applied over detected or supplied faces in
    /// `0.0..=1.0` (default `0.45`).
    pub const fn with_face_boost(mut self, face_boost: f32) -> Self {
        self.face_boost = clamp_f32(face_boost, 0.0, 1.0);
        self
    }

    /// Maximum fractional quantizer relaxation permitted on low-salience
    /// background blocks in `0.0..=0.45` (default `0.18`).
    ///
    /// Capping background relaxation prevents visible blocking or banding in
    /// out-of-focus regions.
    pub const fn with_max_background_relax(mut self, max_relax: f32) -> Self {
        self.max_background_relax = clamp_f32(max_relax, 0.0, 0.45);
        self
    }

    /// Whether to cap blue/skin chroma quantization scaling when faces or a
    /// prominent foreground person are present (default `true`).
    pub const fn with_protect_skin_chroma(mut self, protect: bool) -> Self {
        self.protect_skin_chroma = protect;
        self
    }

    /// Configured salience modulation strength in `0.0..=1.0`.
    pub const fn strength(&self) -> f32 {
        self.strength
    }

    /// Configured face salience boost in `0.0..=1.0`.
    pub const fn face_boost(&self) -> f32 {
        self.face_boost
    }

    /// Configured maximum background relaxation fraction in `0.0..=0.45`.
    pub const fn max_background_relax(&self) -> f32 {
        self.max_background_relax
    }

    /// Whether skin/portrait chroma protection is enabled.
    pub const fn protect_skin_chroma(&self) -> bool {
        self.protect_skin_chroma
    }
}

/// Configuration for saliency-prioritized progressive JPEG XL delivery.
///
/// Controls two orthogonal, 100% standard ISO/IEC 18181-1 mechanisms:
/// - **Tier 1 (`order_groups`):** TOC group permutation ordering `256×256` AC
///   groups (and `2048×2048` DC groups on images larger than 2048 px) by visual
///   salience and face coverage while keeping `LfGlobal` and `HfGlobal` early.
/// - **Tier 2 (`split_hf_passes`):** Spatially-disjoint 3-pass Spectral +
///   Salient-vs-Background coefficient splitting (global 4×4 LF preview, then
///   full-resolution salient/face HF, then background HF).
///
/// Final reconstructed pixels are bit-identical to single-pass encoding unless
/// combined separately with [`SalienceFocusConfig`]. Setting both
/// `order_groups` and `split_hf_passes` to `false` makes the config completely
/// inert (no saliency detection, planning, or delivery changes).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SalienceProgressiveConfig {
    salient_fraction: f32,
    face_boost: f32,
    order_groups: bool,
    split_hf_passes: bool,
}

impl Default for SalienceProgressiveConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl SalienceProgressiveConfig {
    /// Create a salience-progressive configuration with calibrated defaults:
    /// - `salient_fraction = 0.32`
    /// - `face_boost = 0.55`
    /// - `order_groups = true` (Tier 1 salience-ordered TOC groups)
    /// - `split_hf_passes = true` (Tier 2 spatially-disjoint HF passes)
    pub const fn new() -> Self {
        Self {
            salient_fraction: 0.32,
            face_boost: 0.55,
            order_groups: true,
            split_hf_passes: true,
        }
    }

    /// Tier 1 only: salience-ordered TOC group permutation without splitting
    /// AC coefficients into multiple passes (zero multi-pass overhead).
    pub const fn toc_only() -> Self {
        Self {
            salient_fraction: 0.32,
            face_boost: 0.55,
            order_groups: true,
            split_hf_passes: false,
        }
    }

    /// Target fraction of 8×8 blocks placed in the salient HF pass in
    /// `0.05..=0.85` (default `0.32`). Confident face boxes (expanded by 15%
    /// margin) are always included even if they exceed this target.
    pub const fn with_salient_fraction(mut self, fraction: f32) -> Self {
        self.salient_fraction = clamp_f32(fraction, 0.05, 0.85);
        self
    }

    /// Additional importance boost applied over detected or supplied faces in
    /// `0.0..=1.0` (default `0.55`).
    pub const fn with_face_boost(mut self, face_boost: f32) -> Self {
        self.face_boost = clamp_f32(face_boost, 0.0, 1.0);
        self
    }

    /// Whether to emit a salience-ordered TOC group permutation (default `true`).
    pub const fn with_order_groups(mut self, order_groups: bool) -> Self {
        self.order_groups = order_groups;
        self
    }

    /// Whether to split HF AC coefficients into disjoint salient-first and
    /// background passes (default `true`). Set `false` for Tier 1 TOC-only
    /// ordering.
    pub const fn with_split_hf_passes(mut self, split_hf_passes: bool) -> Self {
        self.split_hf_passes = split_hf_passes;
        self
    }

    /// Target fraction of 8×8 blocks prioritized into the salient HF pass.
    pub const fn salient_fraction(&self) -> f32 {
        self.salient_fraction
    }

    /// Configured face importance boost in `0.0..=1.0`.
    pub const fn face_boost(&self) -> f32 {
        self.face_boost
    }

    /// Whether salience-ordered TOC group permutation is enabled.
    pub const fn order_groups(&self) -> bool {
        self.order_groups
    }

    /// Whether spatially-disjoint salient/background HF pass splitting is enabled.
    pub const fn split_hf_passes(&self) -> bool {
        self.split_hf_passes
    }

    /// Returns `true` when at least one progressive delivery mechanism
    /// (`order_groups` or `split_hf_passes`) is enabled.
    pub(crate) const fn is_active(&self) -> bool {
        self.order_groups || self.split_hf_passes
    }

    /// Checked conservative upper bound (in bytes) on peak working-set memory
    /// used by [`SalienceMap::build_progressive_plan`] at `(width, height)`.
    ///
    /// Returns `Some(0)` when `!self.is_active()` or either dimension is zero,
    /// and `None` only on `u64` overflow.
    pub(crate) fn planner_memory_bytes(&self, width: u32, height: u32) -> Option<u64> {
        if !self.is_active() || width == 0 || height == 0 {
            return Some(0);
        }
        let xb = u64::from(width).div_ceil(8);
        let yb = u64::from(height).div_ceil(8);
        let n = xb.checked_mul(yb)?;
        // Transient: importance (f32 = 4B) + in_face_margin (bool = 1B).
        // Retained (when split_hf_passes): salient_blocks (bool = 1B).
        let per_block: u64 = if self.split_hf_passes { 6 } else { 5 };
        let block_bytes = n.checked_mul(per_block)?;
        let tile_bytes = if self.order_groups {
            let ac_tiles = xb.div_ceil(32).checked_mul(yb.div_ceil(32))?;
            let dc_tiles = xb.div_ceil(256).checked_mul(yb.div_ceil(256))?;
            let total_tiles = ac_tiles.checked_add(dc_tiles)?;
            // Per tile: scored (u32, f64, f64) = 24B + output Vec<u32> = 4B.
            total_tiles.checked_mul(28)?
        } else {
            0
        };
        // Small exact-sort tie buffer capped at 4096 entries of (usize, f32, f64).
        let tie_scratch: u64 = if self.split_hf_passes {
            4096 * core::mem::size_of::<(usize, f32, f64)>() as u64
        } else {
            0
        };
        block_bytes
            .checked_add(tile_bytes)?
            .checked_add(tie_scratch)
    }
}

/// A face bounding box expressed as percentage coordinates (`0.0..=100.0`) of
/// the source image dimensions.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SalienceFaceRect {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    confidence: f32,
}

impl SalienceFaceRect {
    /// Construct a face rectangle from percentage bounds `0.0..=100.0` and
    /// detection confidence `0.0..=1.0`.
    pub const fn new(x1: f32, y1: f32, x2: f32, y2: f32, confidence: f32) -> Self {
        let cx1 = clamp_f32(x1, 0.0, 100.0);
        let cy1 = clamp_f32(y1, 0.0, 100.0);
        let cx2 = clamp_f32(x2, 0.0, 100.0);
        let cy2 = clamp_f32(y2, 0.0, 100.0);
        let (lx1, lx2) = if cx1 <= cx2 { (cx1, cx2) } else { (cx2, cx1) };
        let (ly1, ly2) = if cy1 <= cy2 { (cy1, cy2) } else { (cy2, cy1) };
        Self {
            x1: lx1,
            y1: ly1,
            x2: lx2,
            y2: ly2,
            confidence: clamp_f32(confidence, 0.0, 1.0),
        }
    }

    /// Left edge as a percentage of image width (`0.0..=100.0`).
    pub const fn x1(&self) -> f32 {
        self.x1
    }

    /// Top edge as a percentage of image height (`0.0..=100.0`).
    pub const fn y1(&self) -> f32 {
        self.y1
    }

    /// Right edge as a percentage of image width (`0.0..=100.0`).
    pub const fn x2(&self) -> f32 {
        self.x2
    }

    /// Bottom edge as a percentage of image height (`0.0..=100.0`).
    pub const fn y2(&self) -> f32 {
        self.y2
    }

    /// Detection confidence (`0.0..=1.0`).
    pub const fn confidence(&self) -> f32 {
        self.confidence
    }
}

/// Caller-supplied or automatically detected visual salience map.
///
/// Values are row-major `f32` intensities in `0.0..=1.0` at any positive
/// resolution (the encoder resamples the map onto its 8×8 block grid). Optional
/// person-segmentation matte and face rectangles further refine portrait focus
/// and skin-chroma protection.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SalienceMap {
    data: Vec<f32>,
    width: u32,
    height: u32,
    person_matte: Option<(Vec<f32>, u32, u32)>,
    faces: Vec<SalienceFaceRect>,
}

impl SalienceMap {
    /// Create a salience map from row-major `f32` values (`0.0..=1.0`).
    ///
    /// Fails if dimensions are zero, `data.len() != width * height`, or any
    /// sample is non-finite. Out-of-range finite values are clamped to
    /// `0.0..=1.0`.
    pub fn new(
        mut data: Vec<f32>,
        width: u32,
        height: u32,
    ) -> core::result::Result<Self, EncodeError> {
        validate_map_buffer("salience map", &mut data, width, height)?;
        Ok(Self {
            data,
            width,
            height,
            person_matte: None,
            faces: Vec::new(),
        })
    }

    /// Attach a row-major foreground person matte (`0.0..=1.0`) at any positive
    /// resolution.
    pub fn with_person_matte(
        mut self,
        mut matte: Vec<f32>,
        width: u32,
        height: u32,
    ) -> core::result::Result<Self, EncodeError> {
        validate_map_buffer("person matte", &mut matte, width, height)?;
        self.person_matte = Some((matte, width, height));
        Ok(self)
    }

    /// Attach detected or caller-supplied face rectangles.
    pub fn with_faces(mut self, faces: Vec<SalienceFaceRect>) -> Self {
        self.faces = faces;
        self
    }

    /// Row-major salience samples in `0.0..=1.0`.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Map width in samples.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Map height in samples.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Attached face rectangles.
    pub fn faces(&self) -> &[SalienceFaceRect] {
        &self.faces
    }

    /// Whether a foreground person matte is attached.
    pub fn has_person_matte(&self) -> bool {
        self.person_matte.is_some()
    }

    /// Detect visual salience (`W24` 128×128), foreground person matte
    /// (`SelfieSeg` 256×256), and face boxes (`YuNet`) from 8-bit sRGB pixels
    /// using pure-Rust SIMD `zensally-micro`.
    ///
    /// Supports [`PixelLayout::Rgb8`], [`PixelLayout::Rgba8`],
    /// [`PixelLayout::Bgra8`], and [`PixelLayout::Bgr8`].
    #[cfg(feature = "saliency")]
    #[track_caller]
    pub fn detect_srgb8(
        pixels: &[u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        layout: PixelLayout,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        check_salience_stop(stop)?;
        if width == 0 || height == 0 {
            return Err(at!(EncodeError::InvalidInput {
                message: format!(
                    "salience detection requires non-zero dimensions, got {width}x{height}"
                ),
            }));
        }
        let bpp = layout.bytes_per_pixel();
        let row_bytes = (width as usize).checked_mul(bpp).ok_or_else(|| {
            at!(EncodeError::InvalidInput {
                message: format!("salience row size overflow for {width}x{height}"),
            })
        })?;
        if stride_bytes < row_bytes {
            return Err(at!(EncodeError::InvalidInput {
                message: format!(
                    "salience stride {stride_bytes} smaller than row bytes {row_bytes}"
                ),
            }));
        }
        let needed = (height as usize - 1)
            .checked_mul(stride_bytes)
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or_else(|| {
                at!(EncodeError::InvalidInput {
                    message: format!("salience buffer size overflow for {width}x{height}"),
                })
            })?;
        if pixels.len() < needed {
            return Err(at!(EncodeError::InvalidInput {
                message: format!(
                    "salience input buffer too small: {} < {needed} for {width}x{height}",
                    pixels.len()
                ),
            }));
        }

        let mut bgr_scratch: Vec<u8> = Vec::new();
        let img_ref = match layout {
            PixelLayout::Rgb8 => zensally::ImageRef::new_strided(
                pixels,
                width,
                height,
                stride_bytes,
                zensally::PixelFormat::Rgb,
            ),
            PixelLayout::Rgba8 => zensally::ImageRef::new_strided(
                pixels,
                width,
                height,
                stride_bytes,
                zensally::PixelFormat::Rgba,
            ),
            PixelLayout::Bgra8 => zensally::ImageRef::new_strided(
                pixels,
                width,
                height,
                stride_bytes,
                zensally::PixelFormat::Bgra,
            ),
            PixelLayout::Bgr8 => {
                let w = width as usize;
                let h = height as usize;
                bgr_scratch.resize(w * h * 3, 0);
                for y in 0..h {
                    let src_row = &pixels[y * stride_bytes..y * stride_bytes + w * 3];
                    let dst_row = &mut bgr_scratch[y * w * 3..(y + 1) * w * 3];
                    for (s, d) in src_row
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(dst_row.as_chunks_mut::<3>().0.iter_mut())
                    {
                        d[0] = s[2];
                        d[1] = s[1];
                        d[2] = s[0];
                    }
                }
                zensally::ImageRef::new(&bgr_scratch, width, height, zensally::PixelFormat::Rgb)
            }
            other => {
                return Err(at!(EncodeError::UnsupportedPixelLayout(other)));
            }
        }
        .map_err(|e| {
            at!(EncodeError::InvalidInput {
                message: format!("salience image view failed: {e}"),
            })
        })?;

        let mut nhwc_256 = vec![0.0f32; 256 * 256 * 3];
        zensally_micro::preprocess_image_256x256_nhwc(&img_ref, &mut nhwc_256);
        check_salience_stop(stop)?;

        let sal_model = zensally_micro::W24MicroModel::new().map_err(|e| {
            at!(EncodeError::Internal {
                message: format!("zensally-micro W24 model init failed: {e}"),
            })
        })?;
        let mut sal_ws = zensally_micro::W24Workspace::new();
        let mut sal_128 = vec![0.0f32; 128 * 128];
        sal_model.forward_nhwc(&nhwc_256, &mut sal_ws, &mut sal_128);
        for v in &mut sal_128 {
            *v = if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        drop(sal_ws);
        drop(sal_model);
        check_salience_stop(stop)?;

        let mut seg = zensally_micro::SelfieSegMicro::new().map_err(|e| {
            at!(EncodeError::Internal {
                message: format!("zensally-micro SelfieSeg init failed: {e}"),
            })
        })?;
        let mut matte_256 = vec![0.0f32; 256 * 256];
        seg.forward_from_nhwc_256_into(&nhwc_256, &mut matte_256);
        for v in &mut matte_256 {
            *v = if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        drop(seg);
        drop(nhwc_256);
        check_salience_stop(stop)?;

        let mut face_det = zensally_micro::YuNetMicroDetector::new().map_err(|e| {
            at!(EncodeError::Internal {
                message: format!("zensally-micro YuNet init failed: {e}"),
            })
        })?;
        let detected = <zensally_micro::YuNetMicroDetector as zensally::FaceDetector>::detect(
            &mut face_det,
            &img_ref,
        );
        check_salience_stop(stop)?;

        let faces: Vec<SalienceFaceRect> = detected
            .into_iter()
            .map(|f| SalienceFaceRect::new(f.x1, f.y1, f.x2, f.y2, f.confidence))
            .collect();

        Ok(Self {
            data: sal_128,
            width: 128,
            height: 128,
            person_matte: Some((matte_256, 256, 256)),
            faces,
        })
    }

    /// Project this salience map onto the VarDCT 8×8 block grid for Roles 1, 3,
    /// and 4. Returns `None` when salience focus is disabled or the scene lacks
    /// focal contrast (flat/UI protection).
    pub(crate) fn build_block_salience(
        &self,
        img_w: usize,
        img_h: usize,
        cfg: SalienceFocusConfig,
    ) -> Option<BlockSalience> {
        if cfg.strength <= 0.0 || img_w == 0 || img_h == 0 {
            return None;
        }
        let xb = img_w.div_ceil(8);
        let yb = img_h.div_ceil(8);
        let n = xb.checked_mul(yb)?;
        if n == 0 {
            return None;
        }

        let mut importance = vec![0.0f32; n];
        let mut matte_sum = 0.0f64;
        let mut matte_max = 0.0f32;
        let has_matte = self.person_matte.is_some();

        for by in 0..yb {
            let py = (((by * 8 + 4).min(img_h)) as f32 - 0.5).max(0.0);
            let v = (py + 0.5) / img_h as f32;
            let pct_y = v * 100.0;
            for bx in 0..xb {
                let px = (((bx * 8 + 4).min(img_w)) as f32 - 0.5).max(0.0);
                let u = (px + 0.5) / img_w as f32;
                let pct_x = u * 100.0;

                let w24 =
                    sample_bilinear(&self.data, self.width as usize, self.height as usize, u, v);
                let base = if let Some((ref matte, mw, mh)) = self.person_matte {
                    let m = sample_bilinear(matte, mw as usize, mh as usize, u, v);
                    matte_sum += f64::from(m);
                    if m > matte_max {
                        matte_max = m;
                    }
                    (0.60 * w24 + 0.40 * m).clamp(0.0, 1.0)
                } else {
                    w24
                };

                let mut face_g = 0.0f32;
                for face in &self.faces {
                    if face.confidence < 0.45 {
                        continue;
                    }
                    let fw = (face.x2 - face.x1).max(1.0);
                    let fh = (face.y2 - face.y1).max(1.0);
                    let cx = 0.5 * (face.x1 + face.x2);
                    let cy = 0.5 * (face.y1 + face.y2);
                    let dx = (pct_x - cx) / (0.45 * fw);
                    let dy = (pct_y - cy) / (0.55 * fh);
                    let d2 = dx * dx + dy * dy;
                    if d2 < 9.0 {
                        let g = (-0.5 * d2).exp() * face.confidence;
                        if g > face_g {
                            face_g = g;
                        }
                    }
                }
                importance[by * xb + bx] = (base + cfg.face_boost * face_g).clamp(0.0, 1.4);
            }
        }

        let inv_n = 1.0 / n as f64;
        let mean_i = importance.iter().map(|&x| f64::from(x)).sum::<f64>() * inv_n;
        let var_i = importance
            .iter()
            .map(|&x| {
                let d = f64::from(x) - mean_i;
                d * d
            })
            .sum::<f64>()
            * inv_n;
        let std_i = var_i.max(0.0).sqrt() as f32;

        // Flat / UI / uniform-texture safety: require distinct focal separation.
        let contrast_gate = ((std_i - 0.03) / 0.05).clamp(0.0, 1.0);
        if contrast_gate <= 1e-4 {
            return None;
        }
        let eff_s = cfg.strength * contrast_gate;
        let lo_qf = (1.0 - cfg.max_background_relax).clamp(0.55, 1.0);
        let hi_qf_1 = 1.0 + 1.25 * eff_s;
        let hi_qf_2 = 1.0 + 1.35 * eff_s;

        // Role 1: geometric-mean-preserving initial quant_field multiplier.
        let mut qf_gain = vec![1.0f32; n];
        let mut ln_sum = 0.0f64;
        for (slot, &imp) in qf_gain.iter_mut().zip(&importance) {
            let centered = imp - mean_i as f32;
            let raw = (eff_s * 1.15 * centered).exp().clamp(lo_qf, hi_qf_1);
            *slot = raw;
            ln_sum += f64::from(raw).ln();
        }
        let scale1 = (-(ln_sum * inv_n)).exp() as f32;
        let mut ln_sum2 = 0.0f64;
        for g in &mut qf_gain {
            *g = (*g * scale1).clamp(lo_qf, hi_qf_2);
            ln_sum2 += f64::from(*g).ln();
        }
        let scale2 = (-(ln_sum2 * inv_n)).exp() as f32;
        for g in &mut qf_gain {
            *g *= scale2;
        }

        // Role 3: arithmetic-mean-normalized site merit weight.
        let lo_merit = (1.0 - 0.75 * cfg.max_background_relax).clamp(0.60, 1.0);
        let hi_merit = 1.0 + 1.45 * eff_s;
        let mut merit_weight = vec![1.0f32; n];
        let mut m_sum = 0.0f64;
        for (slot, &imp) in merit_weight.iter_mut().zip(&importance) {
            let centered = imp - mean_i as f32;
            let raw = (1.0 + eff_s * 1.35 * centered).clamp(lo_merit, hi_merit);
            *slot = raw;
            m_sum += f64::from(raw);
        }
        let m_norm = (n as f64 / m_sum.max(1e-9)) as f32;
        for w in &mut merit_weight {
            *w *= m_norm;
        }

        let matte_mean = if has_matte {
            (matte_sum * inv_n) as f32
        } else {
            0.0
        };
        let has_confident_face = self.faces.iter().any(|f| f.confidence >= 0.45);
        let protect_chroma = cfg.protect_skin_chroma
            && (has_confident_face || (matte_max >= 0.35 && matte_mean >= 0.03));

        Some(BlockSalience {
            qf_gain,
            merit_weight,
            protect_chroma,
            xsize_blocks: xb,
            ysize_blocks: yb,
        })
    }

    /// Build a spatially-disjoint progressive pass mask and salience-ranked
    /// TOC group orders from this salience map for a full image of size
    /// `(img_w, img_h)`.
    ///
    /// Returns `Ok(None)` when `!cfg.is_active()` or when the image lacks
    /// distinct focal contrast (`std <= 0.03` with no confident faces), so
    /// flat/UI/uniform images fall back cleanly to standard spectral
    /// progressive with zero empty-pass bloat.
    ///
    /// Polls `stop` frequently (`<= 2048` blocks) to stay well within the
    /// `<= 20 ms` cancellation budget even on large (`>= 8192×8192`) images,
    /// reserves transient and retained buffers against `budget`, and uses
    /// fallible allocation (`try_reserve_exact`).
    pub(crate) fn build_progressive_plan(
        &self,
        img_w: usize,
        img_h: usize,
        cfg: SalienceProgressiveConfig,
        budget: Option<&Arc<crate::budget::MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Option<SalienceProgressivePlan>> {
        self.build_progressive_plan_for_region(0, 0, img_w, img_h, img_w, img_h, cfg, budget, stop)
    }

    /// Build a [`SalienceProgressivePlan`] for a coded sub-region
    /// `(crop_x0, crop_y0, frame_w, frame_h)` within a `(canvas_w, canvas_h)`
    /// canvas to which this `SalienceMap` corresponds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_progressive_plan_for_region(
        &self,
        crop_x0: usize,
        crop_y0: usize,
        frame_w: usize,
        frame_h: usize,
        canvas_w: usize,
        canvas_h: usize,
        cfg: SalienceProgressiveConfig,
        budget: Option<&Arc<crate::budget::MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Option<SalienceProgressivePlan>> {
        check_salience_stop(stop)?;
        if !cfg.is_active() || frame_w == 0 || frame_h == 0 || canvas_w == 0 || canvas_h == 0 {
            return Ok(None);
        }
        let xb = frame_w.div_ceil(8);
        let yb = frame_h.div_ceil(8);
        let n = xb.checked_mul(yb).ok_or_else(|| {
            at!(EncodeError::LimitExceeded {
                message: format!(
                    "salience progressive block grid overflow for {frame_w}x{frame_h}"
                ),
            })
        })?;
        if n == 0 {
            return Ok(None);
        }

        let n_u64 = n as u64;
        let ac_tiles = (xb.div_ceil(32) as u64)
            .checked_mul(yb.div_ceil(32) as u64)
            .ok_or_else(|| {
                at!(EncodeError::LimitExceeded {
                    message: format!(
                        "salience progressive AC tile count overflow for {frame_w}x{frame_h}"
                    ),
                })
            })?;
        let dc_tiles = (xb.div_ceil(256) as u64)
            .checked_mul(yb.div_ceil(256) as u64)
            .ok_or_else(|| {
                at!(EncodeError::LimitExceeded {
                    message: format!(
                        "salience progressive DC tile count overflow for {frame_w}x{frame_h}"
                    ),
                })
            })?;
        let total_tiles = ac_tiles.checked_add(dc_tiles).ok_or_else(|| {
            at!(EncodeError::LimitExceeded {
                message: format!(
                    "salience progressive tile count overflow for {frame_w}x{frame_h}"
                ),
            })
        })?;

        // Precompute expanded face boxes (15% margin on each side) in canvas % coords.
        struct ExpandedFace {
            ex1: f32,
            ey1: f32,
            ex2: f32,
            ey2: f32,
            cx: f32,
            cy: f32,
            fw: f32,
            fh: f32,
            conf: f32,
        }

        // Reserve transient scratch + retained plan memory against MemoryBudget.
        const TIE_EXACT_LIMIT: usize = 4096;
        let tie_scratch_bytes: u64 = if cfg.split_hf_passes {
            (TIE_EXACT_LIMIT * core::mem::size_of::<(usize, f32, f64)>()) as u64
        } else {
            0
        };
        let face_scratch_bytes = (self.faces.len() as u64)
            .checked_mul(core::mem::size_of::<ExpandedFace>() as u64)
            .ok_or_else(|| {
                at!(EncodeError::LimitExceeded {
                    message: format!(
                        "salience face scratch overflow for {} faces",
                        self.faces.len()
                    ),
                })
            })?;
        let tile_scratch_bytes = if cfg.order_groups {
            total_tiles
                .checked_mul(core::mem::size_of::<(u32, f64, f64)>() as u64)
                .ok_or_else(|| {
                    at!(EncodeError::LimitExceeded {
                        message: format!("salience tile scratch overflow for {frame_w}x{frame_h}"),
                    })
                })?
        } else {
            0
        };
        let transient_bytes = n_u64
            .checked_mul(5)
            .and_then(|b| b.checked_add(face_scratch_bytes))
            .and_then(|b| b.checked_add(tile_scratch_bytes))
            .and_then(|b| b.checked_add(tie_scratch_bytes))
            .ok_or_else(|| {
                at!(EncodeError::LimitExceeded {
                    message: format!("salience planner scratch overflow for {frame_w}x{frame_h}"),
                })
            })?;
        let retained_bytes = (if cfg.split_hf_passes { n_u64 } else { 0 })
            .checked_add(if cfg.order_groups {
                total_tiles.saturating_mul(4)
            } else {
                0
            })
            .ok_or_else(|| {
                at!(EncodeError::LimitExceeded {
                    message: format!(
                        "salience planner retained size overflow for {frame_w}x{frame_h}"
                    ),
                })
            })?;

        let _transient_guard = crate::budget::MemoryBudget::reserve_opt(budget, transient_bytes)
            .map_err(|e| at!(EncodeError::from(e)))?;
        let retained_guard = crate::budget::MemoryBudget::reserve_opt(budget, retained_bytes)
            .map_err(|e| at!(EncodeError::from(e)))?;

        let mut importance = try_vec_filled(n, 0.0f32)?;
        let mut in_face_margin = try_vec_filled(n, false)?;
        let mut has_confident_face = false;

        let mut expanded_faces: Vec<ExpandedFace> = Vec::new();
        if !self.faces.is_empty() {
            expanded_faces
                .try_reserve_exact(self.faces.len())
                .map_err(|_| {
                    at!(EncodeError::LimitExceeded {
                        message: format!(
                            "salience face buffer allocation failed for {} faces",
                            self.faces.len()
                        ),
                    })
                })?;
        }
        for (fi, face) in self.faces.iter().enumerate() {
            if fi & 255 == 0 {
                check_salience_stop(stop)?;
            }
            if face.confidence < 0.45 {
                continue;
            }
            has_confident_face = true;
            let fw = (face.x2 - face.x1).max(1.0);
            let fh = (face.y2 - face.y1).max(1.0);
            let mx = 0.15 * fw;
            let my = 0.15 * fh;
            expanded_faces.push(ExpandedFace {
                ex1: (face.x1 - mx).max(0.0),
                ey1: (face.y1 - my).max(0.0),
                ex2: (face.x2 + mx).min(100.0),
                ey2: (face.y2 + my).min(100.0),
                cx: 0.5 * (face.x1 + face.x2),
                cy: 0.5 * (face.y1 + face.y2),
                fw,
                fh,
                conf: face.confidence,
            });
        }

        let mut imp_sum = 0.0f64;
        let mut w_cx_sum = 0.0f64;
        let mut w_cy_sum = 0.0f64;
        let canvas_w_f = canvas_w as f32;
        let canvas_h_f = canvas_h as f32;

        // Pass 1: per-block importance & expanded face mask with work-bounded Stop polling
        // (at most 4096 block/face evaluations between Stop checks, keeping cancel latency < 2 ms
        // even with thousands of caller-supplied face rectangles).
        check_salience_stop(stop)?;
        let mut ops_since_poll = 0usize;
        let face_tail_ops = 1 + (expanded_faces.len() & 255);
        for by in 0..yb {
            let local_py = (by * 8 + 4).min(frame_h);
            let py = ((crop_y0.saturating_add(local_py)).min(canvas_h) as f32 - 0.5).max(0.0);
            let v = (py + 0.5) / canvas_h_f;
            let pct_y = v * 100.0;
            let row = by * xb;
            for bx in 0..xb {
                let local_px = (bx * 8 + 4).min(frame_w);
                let px = ((crop_x0.saturating_add(local_px)).min(canvas_w) as f32 - 0.5).max(0.0);
                let u = (px + 0.5) / canvas_w_f;
                let pct_x = u * 100.0;

                let w24 =
                    sample_bilinear(&self.data, self.width as usize, self.height as usize, u, v);
                let base = if let Some((ref matte, mw, mh)) = self.person_matte {
                    let m = sample_bilinear(matte, mw as usize, mh as usize, u, v);
                    (0.60 * w24 + 0.40 * m).clamp(0.0, 1.0)
                } else {
                    w24
                };

                let mut face_g = 0.0f32;
                let mut face_hit = false;
                for (fi, f) in expanded_faces.iter().enumerate() {
                    if (fi & 255) == 255 {
                        ops_since_poll += 256;
                        if ops_since_poll >= 4096 {
                            check_salience_stop(stop)?;
                            ops_since_poll = 0;
                        }
                    }
                    if pct_x >= f.ex1 && pct_x <= f.ex2 && pct_y >= f.ey1 && pct_y <= f.ey2 {
                        face_hit = true;
                    }
                    let dx = (pct_x - f.cx) / (0.45 * f.fw);
                    let dy = (pct_y - f.cy) / (0.55 * f.fh);
                    let d2 = dx * dx + dy * dy;
                    if d2 < 9.0 {
                        let g = (-0.5 * d2).exp() * f.conf;
                        if g > face_g {
                            face_g = g;
                        }
                    }
                }
                ops_since_poll += face_tail_ops;
                if ops_since_poll >= 4096 {
                    check_salience_stop(stop)?;
                    ops_since_poll = 0;
                }
                let imp = (base + cfg.face_boost * face_g).clamp(0.0, 1.4);
                let idx = row + bx;
                importance[idx] = imp;
                in_face_margin[idx] = face_hit;
                let w = f64::from(imp);
                imp_sum += w;
                w_cx_sum += w * (bx as f64 + 0.5);
                w_cy_sum += w * (by as f64 + 0.5);
            }
        }

        let inv_n = 1.0 / n as f64;
        let mean_i = imp_sum * inv_n;
        let mut var_sum = 0.0f64;
        for (chunk_idx, chunk) in importance.chunks(2048).enumerate() {
            if chunk_idx & 3 == 0 {
                check_salience_stop(stop)?;
            }
            for &x in chunk {
                let d = f64::from(x) - mean_i;
                var_sum += d * d;
            }
        }
        let std_i = (var_sum * inv_n).max(0.0).sqrt() as f32;

        // Contrast gate: flat / UI / uniform scenes without confident faces
        // fall back cleanly to standard spectral progressive.
        if std_i <= 0.03 && !has_confident_face {
            return Ok(None);
        }

        let (cx_sal, cy_sal) = if imp_sum > 1e-9 {
            (w_cx_sum / imp_sum, w_cy_sum / imp_sum)
        } else {
            (xb as f64 * 0.5, yb as f64 * 0.5)
        };

        // O(N) cancellable, bounded-memory per-block selection.
        // Skipped completely for Tier 1 (`!cfg.split_hf_passes`, e.g. `toc_only()`).
        let (salient_blocks, has_disjoint_split) = if cfg.split_hf_passes {
            const BINS: usize = 1024;
            const INV_MAX_IMP: f32 = (BINS - 1) as f32 / 1.4;
            #[inline]
            fn imp_bin(imp: f32) -> usize {
                ((imp * INV_MAX_IMP) + 0.5).clamp(0.0, (BINS - 1) as f32) as usize
            }

            let mut salient = try_vec_filled(n, false)?;
            let mut salient_count = 0usize;
            let mut hist = [0usize; BINS];
            for idx in 0..n {
                if idx & 2047 == 0 {
                    check_salience_stop(stop)?;
                }
                if in_face_margin[idx] {
                    salient[idx] = true;
                    salient_count += 1;
                } else {
                    hist[imp_bin(importance[idx])] += 1;
                }
            }

            if n >= 2 {
                let target_count = ((n as f32 * cfg.salient_fraction).round() as usize)
                    .clamp(1, n.saturating_sub(1));
                if salient_count < target_count {
                    let need = target_count - salient_count;
                    let mut above = 0usize;
                    let mut cut_bin = 0usize;
                    for b in (0..BINS).rev() {
                        if above + hist[b] >= need {
                            cut_bin = b;
                            break;
                        }
                        above += hist[b];
                    }

                    // Mark all non-face blocks strictly above `cut_bin`.
                    for idx in 0..n {
                        if idx & 2047 == 0 {
                            check_salience_stop(stop)?;
                        }
                        if !salient[idx] && imp_bin(importance[idx]) > cut_bin {
                            salient[idx] = true;
                            salient_count += 1;
                        }
                    }

                    // Fill remaining quota from `cut_bin` with deterministic tie-breaking.
                    let rem = target_count.saturating_sub(salient_count);
                    let bin_total = hist[cut_bin];
                    if rem > 0 {
                        if rem >= bin_total {
                            for idx in 0..n {
                                if idx & 2047 == 0 {
                                    check_salience_stop(stop)?;
                                }
                                if !salient[idx] && imp_bin(importance[idx]) == cut_bin {
                                    salient[idx] = true;
                                    salient_count += 1;
                                }
                            }
                        } else if bin_total <= TIE_EXACT_LIMIT {
                            let mut ties: Vec<(usize, f32, f64)> = Vec::new();
                            ties.try_reserve_exact(bin_total).map_err(|_| {
                                at!(EncodeError::LimitExceeded {
                                    message: format!(
                                        "salience tie buffer allocation failed for {bin_total} blocks"
                                    ),
                                })
                            })?;
                            for idx in 0..n {
                                if idx & 2047 == 0 {
                                    check_salience_stop(stop)?;
                                }
                                if !salient[idx] && imp_bin(importance[idx]) == cut_bin {
                                    let bx = idx % xb;
                                    let by = idx / xb;
                                    let dx = (bx as f64 + 0.5) - cx_sal;
                                    let dy = (by as f64 + 0.5) - cy_sal;
                                    ties.push((idx, importance[idx], dx * dx + dy * dy));
                                }
                            }
                            check_salience_stop(stop)?;
                            ties.sort_unstable_by(|a, b| {
                                b.1.total_cmp(&a.1)
                                    .then_with(|| a.2.total_cmp(&b.2))
                                    .then_with(|| a.0.cmp(&b.0))
                            });
                            for &(idx, _, _) in ties.iter().take(rem) {
                                salient[idx] = true;
                                salient_count += 1;
                            }
                        } else {
                            // Large boundary bin: zero-heap 2nd-level O(N) histogram
                            // sub-selection by importance (or centroid distance when flat).
                            let mut min_imp = f32::INFINITY;
                            let mut max_imp = f32::NEG_INFINITY;
                            let mut min_d2 = f64::INFINITY;
                            let mut max_d2 = f64::NEG_INFINITY;
                            for idx in 0..n {
                                if idx & 2047 == 0 {
                                    check_salience_stop(stop)?;
                                }
                                if !salient[idx] && imp_bin(importance[idx]) == cut_bin {
                                    let imp = importance[idx];
                                    if imp < min_imp {
                                        min_imp = imp;
                                    }
                                    if imp > max_imp {
                                        max_imp = imp;
                                    }
                                    let bx = idx % xb;
                                    let by = idx / xb;
                                    let dx = (bx as f64 + 0.5) - cx_sal;
                                    let dy = (by as f64 + 0.5) - cy_sal;
                                    let d2 = dx * dx + dy * dy;
                                    if d2 < min_d2 {
                                        min_d2 = d2;
                                    }
                                    if d2 > max_d2 {
                                        max_d2 = d2;
                                    }
                                }
                            }
                            let use_imp = (max_imp - min_imp) > 1e-7;
                            let imp_span = (max_imp - min_imp).max(1e-7);
                            let d2_span = (max_d2 - min_d2).max(1e-9);
                            let sub_bin = |idx: usize| -> usize {
                                if use_imp {
                                    let t = (importance[idx] - min_imp) / imp_span;
                                    ((t * (BINS - 1) as f32) + 0.5).clamp(0.0, (BINS - 1) as f32)
                                        as usize
                                } else {
                                    let bx = idx % xb;
                                    let by = idx / xb;
                                    let dx = (bx as f64 + 0.5) - cx_sal;
                                    let dy = (by as f64 + 0.5) - cy_sal;
                                    let t = 1.0 - ((dx * dx + dy * dy - min_d2) / d2_span);
                                    ((t * (BINS - 1) as f64) + 0.5).clamp(0.0, (BINS - 1) as f64)
                                        as usize
                                }
                            };
                            let mut sub_hist = [0usize; BINS];
                            for idx in 0..n {
                                if idx & 2047 == 0 {
                                    check_salience_stop(stop)?;
                                }
                                if !salient[idx] && imp_bin(importance[idx]) == cut_bin {
                                    sub_hist[sub_bin(idx)] += 1;
                                }
                            }
                            let mut sub_above = 0usize;
                            let mut sub_cut = 0usize;
                            for b in (0..BINS).rev() {
                                if sub_above + sub_hist[b] >= rem {
                                    sub_cut = b;
                                    break;
                                }
                                sub_above += sub_hist[b];
                            }
                            for idx in 0..n {
                                if idx & 2047 == 0 {
                                    check_salience_stop(stop)?;
                                }
                                if !salient[idx]
                                    && imp_bin(importance[idx]) == cut_bin
                                    && sub_bin(idx) > sub_cut
                                {
                                    salient[idx] = true;
                                    salient_count += 1;
                                }
                            }
                            for idx in 0..n {
                                if salient_count >= target_count {
                                    break;
                                }
                                if idx & 2047 == 0 {
                                    check_salience_stop(stop)?;
                                }
                                if !salient[idx]
                                    && imp_bin(importance[idx]) == cut_bin
                                    && sub_bin(idx) == sub_cut
                                {
                                    salient[idx] = true;
                                    salient_count += 1;
                                }
                            }
                        }
                    }
                }
            }

            let disjoint = salient_count > 0 && salient_count < n;
            (salient, disjoint)
        } else {
            (Vec::new(), false)
        };

        // Zero-heap O(N) tile ranking via 256-bin stack histogram for top-10% mean.
        let rank_tile_grid = |tile_blocks: usize| -> Result<Vec<u32>> {
            const TBINS: usize = 256;
            const INV_T: f32 = (TBINS - 1) as f32 / 1.4;
            let gx_count = xb.div_ceil(tile_blocks);
            let gy_count = yb.div_ceil(tile_blocks);
            let num_tiles = gx_count * gy_count;
            if num_tiles <= 1 {
                return Ok((0..num_tiles as u32).collect());
            }
            let mut scored: Vec<(u32, f64, f64)> = Vec::new();
            scored.try_reserve_exact(num_tiles).map_err(|_| {
                at!(EncodeError::LimitExceeded {
                    message: format!("salience tile score allocation failed for {num_tiles} tiles"),
                })
            })?;
            for gy in 0..gy_count {
                let by0 = gy * tile_blocks;
                let by1 = (by0 + tile_blocks).min(yb);
                for gx in 0..gx_count {
                    check_salience_stop(stop)?;
                    let bx0 = gx * tile_blocks;
                    let bx1 = (bx0 + tile_blocks).min(xb);
                    let mut thist = [0u32; TBINS];
                    let mut sum = 0.0f64;
                    let mut face_cnt = 0usize;
                    let mut cnt = 0usize;
                    for by in by0..by1 {
                        if by != by0 && (by - by0) & 15 == 0 {
                            check_salience_stop(stop)?;
                        }
                        let row = by * xb;
                        for bx in bx0..bx1 {
                            let idx = row + bx;
                            let imp = importance[idx];
                            let b = ((imp * INV_T) + 0.5).clamp(0.0, (TBINS - 1) as f32) as usize;
                            thist[b] += 1;
                            sum += f64::from(imp);
                            if in_face_margin[idx] {
                                face_cnt += 1;
                            }
                            cnt += 1;
                        }
                    }
                    let cnt = cnt.max(1);
                    let top_k = (cnt / 10).max(1);
                    let mut rem_k = top_k;
                    let mut top_sum = 0.0f64;
                    for b in (0..TBINS).rev() {
                        let c = thist[b] as usize;
                        if c == 0 {
                            continue;
                        }
                        let take = c.min(rem_k);
                        let bin_val = (b as f64 / (TBINS - 1) as f64) * 1.4;
                        top_sum += take as f64 * bin_val;
                        rem_k -= take;
                        if rem_k == 0 {
                            break;
                        }
                    }
                    let top10_mean = top_sum / top_k as f64;
                    let mean = sum / cnt as f64;
                    let face_overlap = if face_cnt > 0 {
                        (0.35 + 0.65 * (face_cnt as f64 / cnt as f64)).min(1.0)
                    } else {
                        0.0
                    };
                    let score = 0.55 * top10_mean + 0.30 * mean + 0.85 * face_overlap;
                    let gcx = 0.5 * (bx0 + bx1) as f64;
                    let gcy = 0.5 * (by0 + by1) as f64;
                    let dx = gcx - cx_sal;
                    let dy = gcy - cy_sal;
                    let dist2 = dx * dx + dy * dy;
                    let gid = (gy * gx_count + gx) as u32;
                    scored.push((gid, score, dist2));
                }
            }
            check_salience_stop(stop)?;
            scored.sort_unstable_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| a.2.total_cmp(&b.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            let mut order: Vec<u32> = Vec::new();
            order.try_reserve_exact(num_tiles).map_err(|_| {
                at!(EncodeError::LimitExceeded {
                    message: format!("salience tile order allocation failed for {num_tiles} tiles"),
                })
            })?;
            order.extend(scored.into_iter().map(|(gid, _, _)| gid));
            Ok(order)
        };

        let (ac_group_order, dc_group_order) = if cfg.order_groups {
            let ac = rank_tile_grid(32)?; // 256×256 px = 32×32 blocks
            let num_dc_groups = xb.div_ceil(256) * yb.div_ceil(256);
            let dc = if num_dc_groups > 1 {
                Some(rank_tile_grid(256)?)
            } else {
                None
            };
            (Some(ac), dc)
        } else {
            (None, None)
        };

        Ok(Some(SalienceProgressivePlan {
            salient_blocks,
            xsize_blocks: xb,
            ysize_blocks: yb,
            has_disjoint_split,
            ac_group_order,
            dc_group_order,
            _budget_guard: retained_guard,
        }))
    }
}

/// Precomputed per-8×8-block salience progressive mask and TOC group orders.
#[derive(Debug)]
pub(crate) struct SalienceProgressivePlan {
    /// Row-major mask (`xsize_blocks * ysize_blocks`): `true` => salient HF pass.
    /// Empty when `!split_hf_passes` (`toc_only()`).
    pub salient_blocks: Vec<bool>,
    pub xsize_blocks: usize,
    pub ysize_blocks: usize,
    /// `true` iff at least one block is salient and at least one is background.
    pub has_disjoint_split: bool,
    /// On-disk order of `256×256` AC groups (`ac_group_order[on_disk] = orig_gid`).
    pub ac_group_order: Option<Vec<u32>>,
    /// On-disk order of `2048×2048` DC groups (`dc_group_order[on_disk] = orig_dc_gid`)
    /// when `num_dc_groups > 1`.
    pub dc_group_order: Option<Vec<u32>>,
    /// Tracks retained plan allocations against the encode's [`MemoryBudget`].
    _budget_guard: crate::budget::BudgetGuard,
}

impl SalienceProgressivePlan {
    /// Returns `true` iff ANY 8×8 block covered by the transform footprint
    /// `[bx..bx+covered_x) × [by..by+covered_y)` is marked salient.
    #[inline]
    pub(crate) fn is_transform_salient(
        &self,
        bx: usize,
        by: usize,
        covered_x: usize,
        covered_y: usize,
    ) -> bool {
        if !self.has_disjoint_split || self.salient_blocks.is_empty() {
            return false;
        }
        let x0 = bx.min(self.xsize_blocks);
        let y0 = by.min(self.ysize_blocks);
        let x1 = bx.saturating_add(covered_x).min(self.xsize_blocks);
        let y1 = by.saturating_add(covered_y).min(self.ysize_blocks);
        for y in y0..y1 {
            let row = y * self.xsize_blocks;
            for x in x0..x1 {
                if self.salient_blocks[row + x] {
                    return true;
                }
            }
        }
        false
    }
}

/// Precomputed per-8×8-block salience weights consumed by VarDCT Roles 1, 3,
/// and 4.
#[derive(Clone, Debug)]
pub(crate) struct BlockSalience {
    /// Geometric-mean-normalized initial `quant_field` multiplier (`prod^(1/N) ≈ 1.0`).
    pub qf_gain: Vec<f32>,
    /// Arithmetic-mean-normalized RDO site merit weight (`mean ≈ 1.0`).
    #[allow(dead_code)]
    pub merit_weight: Vec<f32>,
    /// Whether skin/portrait blue-chroma quantization scaling should be capped.
    pub protect_chroma: bool,
    #[allow(dead_code)]
    pub xsize_blocks: usize,
    #[allow(dead_code)]
    pub ysize_blocks: usize,
}

impl BlockSalience {
    /// Arithmetic mean of `merit_weight` over the block rectangle `[x..x+w) × [y..y+h)`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn site_merit_weight(&self, x: usize, y: usize, w: usize, h: usize) -> f32 {
        let x0 = x.min(self.xsize_blocks);
        let y0 = y.min(self.ysize_blocks);
        let x1 = x.saturating_add(w).min(self.xsize_blocks);
        let y1 = y.saturating_add(h).min(self.ysize_blocks);
        if x1 <= x0 || y1 <= y0 {
            return 1.0;
        }
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for by in y0..y1 {
            let row = by * self.xsize_blocks;
            for bx in x0..x1 {
                sum += f64::from(self.merit_weight[row + bx]);
                count += 1;
            }
        }
        if count == 0 {
            1.0
        } else {
            (sum / count as f64) as f32
        }
    }
}

#[inline]
const fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else if !v.is_nan() {
        v
    } else {
        lo
    }
}

fn validate_map_buffer(
    label: &str,
    data: &mut [f32],
    width: u32,
    height: u32,
) -> core::result::Result<(), EncodeError> {
    if width == 0 || height == 0 {
        return Err(EncodeError::InvalidInput {
            message: format!("{label} requires non-zero dimensions, got {width}x{height}"),
        });
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| EncodeError::InvalidInput {
            message: format!("{label} dimensions overflow usize: {width}x{height}"),
        })?;
    if data.len() != expected {
        return Err(EncodeError::InvalidInput {
            message: format!(
                "{label} length mismatch: expected {expected} ({width}x{height}), got {}",
                data.len()
            ),
        });
    }
    for v in data.iter_mut() {
        if !v.is_finite() {
            return Err(EncodeError::InvalidInput {
                message: format!("{label} contains non-finite value"),
            });
        }
        *v = v.clamp(0.0, 1.0);
    }
    Ok(())
}

#[inline]
fn sample_bilinear(buf: &[f32], w: usize, h: usize, u: f32, v: f32) -> f32 {
    let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let c00 = buf[y0 * w + x0];
    let c10 = buf[y0 * w + x1];
    let c01 = buf[y1 * w + x0];
    let c11 = buf[y1 * w + x1];
    let top = c00 + (c10 - c00) * tx;
    let bot = c01 + (c11 - c01) * tx;
    top + (bot - top) * ty
}

#[inline]
fn try_vec_filled<T: Copy>(len: usize, val: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        at!(EncodeError::LimitExceeded {
            message: format!("salience planner allocation failed for {len} elements"),
        })
    })?;
    v.resize(len, val);
    Ok(v)
}

#[inline]
fn check_salience_stop(stop: Option<&dyn enough::Stop>) -> Result<()> {
    if let Some(s) = stop {
        s.check().map_err(|_| at!(EncodeError::Cancelled))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct CancelAfterChecks {
        limit: usize,
        seen: AtomicUsize,
    }

    impl enough::Stop for CancelAfterChecks {
        fn check(&self) -> core::result::Result<(), enough::StopReason> {
            let n = self.seen.fetch_add(1, Ordering::Relaxed) + 1;
            if n >= self.limit {
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn progressive_planner_cancels_mid_scan_at_8192x8192_within_20ms() {
        let map = SalienceMap::new(vec![0.1, 0.9, 0.2, 0.8], 2, 2).expect("2x2 map");
        let stop = CancelAfterChecks {
            limit: 6,
            seen: AtomicUsize::new(0),
        };
        #[cfg(feature = "std")]
        let t0 = std::time::Instant::now();
        let err = map
            .build_progressive_plan(
                8192,
                8192,
                SalienceProgressiveConfig::new(),
                None,
                Some(&stop),
            )
            .expect_err("mid-scan stop must cancel");
        assert!(
            matches!(err.error(), EncodeError::Cancelled),
            "expected EncodeError::Cancelled, got {:?}",
            err.error()
        );
        assert!(
            stop.seen.load(Ordering::Relaxed) >= 6,
            "stop must be polled mid-planning"
        );
        #[cfg(feature = "std")]
        {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(
                elapsed_ms <= 20.0,
                "mid-planning cancel at 8192x8192 took {elapsed_ms:.2} ms (> 20 ms)"
            );
        }
    }

    #[test]
    fn progressive_planner_honors_budget_toc_only_and_inert_config() {
        let map = SalienceMap::new(vec![0.05, 0.95, 0.05, 0.95], 2, 2).expect("2x2 map");

        // Inert both-disabled config returns Ok(None) and 0 planned bytes.
        let inert = SalienceProgressiveConfig::new()
            .with_order_groups(false)
            .with_split_hf_passes(false);
        assert!(!inert.is_active());
        assert_eq!(inert.planner_memory_bytes(8192, 8192), Some(0));
        assert!(
            map.build_progressive_plan(1024, 1024, inert, None, None)
                .expect("inert plan")
                .is_none()
        );

        // Tight budget rejects cleanly with LimitExceeded.
        let tight = crate::budget::MemoryBudget::with_alloc_policy(1024, true);
        let err = map
            .build_progressive_plan(
                1024,
                1024,
                SalienceProgressiveConfig::new(),
                Some(&tight),
                None,
            )
            .expect_err("tight budget must reject");
        assert!(
            matches!(err.error(), EncodeError::LimitExceeded { .. }),
            "expected LimitExceeded, got {:?}",
            err.error()
        );

        // toc_only skips salient_blocks completely and releases transient scratch on exit.
        let cap = SalienceProgressiveConfig::toc_only()
            .planner_memory_bytes(2048, 2048)
            .unwrap();
        let budget = crate::budget::MemoryBudget::with_alloc_policy(cap, true);
        let plan = map
            .build_progressive_plan(
                2048,
                2048,
                SalienceProgressiveConfig::toc_only(),
                Some(&budget),
                None,
            )
            .expect("toc_only plan")
            .expect("non-flat map produces plan");
        assert!(plan.salient_blocks.is_empty());
        assert!(!plan.has_disjoint_split);
        assert!(plan.ac_group_order.is_some());
        drop(plan);
        assert_eq!(budget.used(), 0, "plan drop must release budget");

        // Full 8192x8192 O(N) split plan succeeds within planner_memory_bytes bound.
        let big_cap = SalienceProgressiveConfig::new()
            .planner_memory_bytes(8192, 8192)
            .unwrap();
        let big_budget = crate::budget::MemoryBudget::with_alloc_policy(big_cap, true);
        let big_plan = map
            .build_progressive_plan(
                8192,
                8192,
                SalienceProgressiveConfig::new(),
                Some(&big_budget),
                None,
            )
            .expect("8192x8192 plan")
            .expect("non-flat 8192x8192 plan");
        assert!(big_plan.has_disjoint_split);
        assert_eq!(big_plan.salient_blocks.len(), 1024 * 1024);
        assert_eq!(big_plan.ac_group_order.as_ref().map(Vec::len), Some(1024));
        assert_eq!(big_plan.dc_group_order.as_ref().map(Vec::len), Some(16));
        drop(big_plan);
        assert_eq!(big_budget.used(), 0);
    }

    #[test]
    fn progressive_planner_cancels_mid_scan_with_2048_faces_within_20ms() {
        let faces: Vec<SalienceFaceRect> = (0..2048)
            .map(|i| {
                let x = (i % 64) as f32 * 1.4;
                let y = (i / 64) as f32 * 2.5;
                SalienceFaceRect::new(x, y, x + 8.0, y + 10.0, 0.95)
            })
            .collect();
        let map = SalienceMap::new(vec![0.1, 0.9, 0.2, 0.8], 2, 2)
            .expect("2x2 map")
            .with_faces(faces);

        // 1 entry poll + 8 face-build polls + 1 pass-1 start poll = 10; limit 25
        // verifies repeated polls well inside the Pass 1 block/face scan.
        #[cfg(feature = "std")]
        struct TimedCancel {
            limit: usize,
            seen: AtomicUsize,
            t0: std::time::Instant,
            prev_ns: core::sync::atomic::AtomicU64,
            max_gap_ns: core::sync::atomic::AtomicU64,
        }
        #[cfg(feature = "std")]
        impl enough::Stop for TimedCancel {
            fn check(&self) -> core::result::Result<(), enough::StopReason> {
                let now_ns = self.t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                let prev = self.prev_ns.swap(now_ns, Ordering::Relaxed);
                let gap = now_ns.saturating_sub(prev);
                self.max_gap_ns.fetch_max(gap, Ordering::Relaxed);
                let n = self.seen.fetch_add(1, Ordering::Relaxed) + 1;
                if n >= self.limit {
                    Err(enough::StopReason::Cancelled)
                } else {
                    Ok(())
                }
            }
        }

        #[cfg(feature = "std")]
        let stop = TimedCancel {
            limit: 25,
            seen: AtomicUsize::new(0),
            t0: std::time::Instant::now(),
            prev_ns: core::sync::atomic::AtomicU64::new(0),
            max_gap_ns: core::sync::atomic::AtomicU64::new(0),
        };
        #[cfg(not(feature = "std"))]
        let stop = CancelAfterChecks {
            limit: 25,
            seen: AtomicUsize::new(0),
        };

        let err = map
            .build_progressive_plan(
                8192,
                256,
                SalienceProgressiveConfig::new(),
                None,
                Some(&stop),
            )
            .expect_err("mid-scan stop with 2048 faces must cancel");
        assert!(
            matches!(err.error(), EncodeError::Cancelled),
            "expected EncodeError::Cancelled, got {:?}",
            err.error()
        );
        assert!(
            stop.seen.load(Ordering::Relaxed) >= 25,
            "stop must be polled inside the Pass 1 face scan"
        );
        #[cfg(feature = "std")]
        {
            let elapsed_ms = stop.t0.elapsed().as_secs_f64() * 1000.0;
            let max_gap_ms = stop.max_gap_ns.load(Ordering::Relaxed) as f64 / 1_000_000.0;
            assert!(
                elapsed_ms <= 20.0,
                "mid-scan cancel with 2048 faces on 8192x256 took {elapsed_ms:.2} ms (> 20 ms)"
            );
            assert!(
                max_gap_ms <= 20.0,
                "max inter-poll gap with 2048 faces on 8192x256 was {max_gap_ms:.2} ms (> 20 ms)"
            );
        }
    }

    #[test]
    fn progressive_planner_accounts_for_expanded_faces_in_budget() {
        let faces: Vec<SalienceFaceRect> = (0..2048)
            .map(|i| {
                let x = (i % 64) as f32 * 1.4;
                let y = (i / 64) as f32 * 2.5;
                SalienceFaceRect::new(x, y, x + 5.0, y + 5.0, 0.9)
            })
            .collect();
        let map = SalienceMap::new(vec![0.05, 0.95, 0.05, 0.95], 2, 2)
            .expect("2x2 map")
            .with_faces(faces);

        let cfg = SalienceProgressiveConfig::toc_only();
        let base_cap = cfg.planner_memory_bytes(64, 64).unwrap();
        // Without face scratch allowance, MemoryBudget must reject the 2048-face plan.
        let tight = crate::budget::MemoryBudget::with_alloc_policy(base_cap, true);
        let err = map
            .build_progressive_plan(64, 64, cfg, Some(&tight), None)
            .expect_err("budget lacking expanded_faces allowance must reject");
        assert!(
            matches!(err.error(), EncodeError::LimitExceeded { .. }),
            "expected LimitExceeded, got {:?}",
            err.error()
        );
        assert_eq!(tight.used(), 0);

        // With face scratch included (2048 * 36 bytes = 73_728 bytes), planning succeeds
        // and releases both transient face scratch and retained plan memory cleanly.
        let exact_face_bytes = 2048u64 * 36;
        let ok_budget =
            crate::budget::MemoryBudget::with_alloc_policy(base_cap + exact_face_bytes, true);
        let plan = map
            .build_progressive_plan(64, 64, cfg, Some(&ok_budget), None)
            .expect("budget with expanded_faces allowance must succeed")
            .expect("non-flat map produces plan");
        drop(plan);
        assert_eq!(ok_budget.used(), 0);
    }
}
