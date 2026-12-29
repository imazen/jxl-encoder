// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Frame header for JPEG XL.

use crate::bit_writer::BitWriter;
use crate::error::Result;

/// Crop rectangle for a frame within the canvas.
///
/// When set on a frame, the frame contains only the specified rectangular region.
/// The decoder composites this region onto the persistent canvas using the frame's
/// blend mode. For `Replace` blending, only the crop rectangle is replaced; the
/// rest of the canvas is unchanged.
#[derive(Debug, Clone, Copy)]
pub struct FrameCrop {
    /// X offset of the crop region within the canvas.
    pub x0: i32,
    /// Y offset of the crop region within the canvas.
    pub y0: i32,
    /// Width of the crop region.
    pub width: u32,
    /// Height of the crop region.
    pub height: u32,
}

/// Overrides for frame header fields in animation encoding.
///
/// Used by `encode_animation()` to set per-frame duration, is_last, and animation flags
/// without exposing the full FrameHeader construction to callers.
#[derive(Debug, Clone, Default)]
pub struct FrameOptions {
    /// Full image dimensions, independent of a cropped frame's coded dimensions.
    pub canvas_size: Option<(u32, u32)>,
    /// Whether the file header has animation enabled.
    pub have_animation: bool,
    /// Whether the file header has have_timecodes enabled.
    pub have_timecodes: bool,
    /// Duration in ticks for this frame (only used if have_animation=true).
    pub duration: u32,
    /// Whether this is the last frame in the file.
    pub is_last: bool,
    /// Optional crop rectangle for this frame (None = full frame).
    pub crop: Option<FrameCrop>,
    /// Optional per-frame blend mode override. `None` keeps the default
    /// (`Replace` for full-frame, `Replace` for crops with `blend_source=1`).
    pub blend_mode: Option<BlendMode>,
    /// Optional per-frame `blend_source` override (0–3). `None` keeps the default
    /// (1 when this frame has a crop, 0 otherwise).
    pub blend_source: Option<u32>,
    /// Optional `save_as_reference` override (0–3). `None` keeps the default
    /// (1 for non-last animated frames so crops can composite on the canvas).
    pub save_as_reference: Option<u32>,
    /// Optional per-extra-channel blend mode override. When `Some(mode)`,
    /// every extra channel's blend mode in the frame header
    /// (`ec_blend_modes`) is set to `mode` instead of the default
    /// [`BlendMode::Replace`]. Used by the chunk-2 `with_auto_delta_frames`
    /// path to set `Add` on alpha extras so an `Add`-over-zero main also
    /// leaves the alpha canvas unchanged on RGBA inputs. `None` keeps the
    /// existing `Replace`-for-all-extras default.
    pub ec_blend_mode_override: Option<BlendMode>,
    /// Encode this frame as `FrameType::ReferenceOnly` — written into the
    /// codestream and saved to its `save_as_reference` slot but NOT
    /// presented as a displayable frame. Subsequent regular frames
    /// composite against the saved canvas via `BlendingInfo::source`.
    ///
    /// The spec disallows `ReferenceOnly` on the last frame (the file
    /// must end with a displayable frame). The animation entry points
    /// reject this combination with [`crate::EncodeError::InvalidInput`].
    pub reference_only: bool,
    /// Save an animation reference after the color transform when it feeds a blend.
    pub(crate) reference_only_after_ct: bool,
    /// Keep a live caller color source across this frame's internal dictionary.
    pub(crate) preserve_color_reference_three: bool,
    /// Optional frame name (libjxl `FrameHeader::name`). `None` writes no name.
    pub name: Option<String>,
    /// Optional SMPTE timecode for this frame. Only written when
    /// `have_timecodes` is true. `None` writes timecode `0`.
    pub timecode: Option<u32>,
}

impl FrameOptions {
    /// Conservatively reserve a color source slot before emitting any internal
    /// dictionary. A crop may read the surrounding canvas even in Replace mode.
    pub(crate) fn may_reference_color_slot(&self, slot: u32) -> bool {
        (slot == 3 && self.preserve_color_reference_three)
            || (!self.reference_only
                && self
                    .blend_source
                    .unwrap_or(if self.crop.is_some() { 1 } else { 0 })
                    == slot
                && (self.blend_mode.unwrap_or(BlendMode::Replace) != BlendMode::Replace
                    || self.crop.is_some()))
    }
}

#[cfg(test)]
mod color_reference_slot_tests {
    use super::*;
    #[test]
    fn color_slot_reservation_accounts_for_modes_crops_and_reference_only() {
        let source = FrameOptions {
            blend_source: Some(3),
            blend_mode: Some(BlendMode::Add),
            ..Default::default()
        };
        assert!(source.may_reference_color_slot(3));
        assert!(!source.may_reference_color_slot(2));
        let mut frame = source.clone();
        frame.reference_only = true;
        assert!(!frame.may_reference_color_slot(3));
        let mut frame = source.clone();
        frame.blend_mode = Some(BlendMode::Replace);
        assert!(!frame.may_reference_color_slot(3));
        frame.crop = Some(FrameCrop {
            x0: 0,
            y0: 0,
            width: 8,
            height: 8,
        });
        assert!(frame.may_reference_color_slot(3));
        frame.blend_mode = None;
        assert!(frame.may_reference_color_slot(3));
        frame.blend_source = None;
        assert!(!frame.may_reference_color_slot(3));
        assert!(frame.may_reference_color_slot(1));
        frame.crop = None;
        frame.blend_mode = Some(BlendMode::Add);
        assert!(!frame.may_reference_color_slot(3));
        assert!(frame.may_reference_color_slot(0));
        frame.reference_only = true;
        frame.preserve_color_reference_three = true;
        assert!(frame.may_reference_color_slot(3));
        assert!(!frame.may_reference_color_slot(0));
        assert!(!frame.may_reference_color_slot(2));
    }
}

/// Frame type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum FrameType {
    /// Regular frame.
    #[default]
    Regular = 0,
    /// LF (low-frequency) frame.
    LfFrame = 1,
    /// Reference-only frame (not displayed).
    ReferenceOnly = 2,
    /// Skip progressive rendering.
    SkipProgressive = 3,
}

/// Encoding method for the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Encoding {
    /// VarDCT encoding (lossy).
    #[default]
    VarDct = 0,
    /// Modular encoding (lossless or lossy).
    Modular = 1,
}

/// Blending mode for combining frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
#[non_exhaustive]
pub enum BlendMode {
    /// Replace (no blending).
    #[default]
    Replace = 0,
    /// Add to previous frame.
    Add = 1,
    /// Blend using alpha.
    Blend = 2,
    /// Alpha-weighted add.
    AlphaWeightedAdd = 3,
    /// Multiply.
    Mul = 4,
}

/// Frame flag: enable noise synthesis.
pub const ENABLE_NOISE: u64 = 0x01;
/// Frame flag: enable patches (dictionary-based repeated patterns).
pub const PATCHES_FLAG: u64 = 0x02;
/// Frame flag: enable splines.
pub const SPLINES_FLAG: u64 = 0x10;
/// Frame flag: use a separate LF frame for DC coefficients.
pub const USE_LF_FRAME: u64 = 0x20;
/// Frame flag: skip adaptive LF smoothing.
pub const SKIP_ADAPTIVE_LF_SMOOTHING: u64 = 0x80;

/// Frame header structure.
///
/// Used by both VarDCT and Modular encoding paths. Fields are parameterized
/// to cover both modes. Use `lossy()` or `lossless()` constructors for defaults.
#[derive(Debug, Clone)]
pub struct FrameHeader {
    /// Nonserialized image dimensions for F.2's covering-crop predicate.
    pub canvas_size: Option<(u32, u32)>,
    /// Frame type.
    pub frame_type: FrameType,
    /// Encoding method.
    pub encoding: Encoding,
    /// Whether the image metadata has xyb_encoded=true.
    /// Controls whether do_ycbcr is written (only when false).
    pub xyb_encoded: bool,
    /// Frame flags (bitfield: ENABLE_NOISE=0x01, PATCHES_FLAG=0x02,
    /// SKIP_ADAPTIVE_LF_SMOOTHING=0x80).
    pub flags: u64,
    /// Permit the one-bit `all_default = 1` frame-header encoding when
    /// [`Self::is_all_default`] holds. `false` everywhere except
    /// [`crate::api::EncoderStrategy::Libjxl`] — the two encodings
    /// decode identically and the short one is ~23 bits smaller, but
    /// enabling it moves zen-mode hash locks.
    pub all_default_fast_path: bool,
    /// Whether the frame uses YCbCr color transform (only written when !xyb_encoded).
    pub do_ycbcr: bool,
    /// JPEG upsampling mode for chroma (only for VarDCT + YCbCr).
    pub jpeg_upsampling: [u8; 3],
    /// Upsampling factor (1, 2, 4, or 8).
    pub upsampling: u32,
    /// Extra channel upsampling factors.
    pub ec_upsampling: Vec<u32>,
    /// Group size shift (Modular only: 0=128, 1=256, 2=512, 3=1024).
    pub group_size_shift: u32,
    /// X channel quant matrix scale (VarDCT only, 3 bits, range 0-7).
    pub x_qm_scale: u32,
    /// B channel quant matrix scale (VarDCT only, 3 bits, range 0-7).
    pub b_qm_scale: u32,
    /// Number of passes (1-11).
    pub num_passes: u32,
    /// Per-pass shift values (num_passes - 1 elements). Last pass implicitly has shift=0.
    /// Each shift is 0-3 bits: coefficients are right-shifted before encoding,
    /// left-shifted by the decoder before accumulation.
    pub pass_shifts: Vec<u32>,
    /// Number of downsampling brackets (0-4).
    pub num_ds: u32,
    /// Downsample factors per bracket (1, 2, 4, or 8).
    pub ds_downsample: Vec<u32>,
    /// Last pass index per downsampling bracket.
    pub ds_last_pass: Vec<u32>,
    /// X offset for cropped frames.
    pub x0: i32,
    /// Y offset for cropped frames.
    pub y0: i32,
    /// Frame width (0 = full image width).
    pub width: u32,
    /// Frame height (0 = full image height).
    pub height: u32,
    /// Blending information for the main frame.
    pub blend_mode: BlendMode,
    /// Per-extra-channel blending modes.
    pub ec_blend_modes: Vec<BlendMode>,
    /// Per-extra-channel `source` (reference slot 0–3). One entry per
    /// extra channel, parallel to [`Self::ec_blend_modes`]. Default is
    /// `0` (= "no previous canvas"); when the main frame composites
    /// against a saved reference (e.g. animation crop frames with
    /// `blend_source=1`), the extra channels must use the *same* source
    /// or the extras will be decoded against the empty slot 0 and
    /// effectively reset to zero. Chunk-2 of `with_auto_delta_frames`
    /// sets this to match `blend_source` whenever
    /// [`crate::modular::frame::FrameEncoderOptions::ec_blend_mode_override`]
    /// or the vardct path's `FrameOptions::ec_blend_mode_override` is set.
    pub ec_blend_sources: Vec<u32>,
    /// Source reference frame for blending (0-3).
    pub blend_source: u32,
    /// Alpha channel to use for blending.
    pub alpha_blend_channel: u32,
    /// Whether frame is saved for reference.
    pub save_as_reference: u32,
    /// Whether to save before color transform.
    pub save_before_ct: bool,
    /// Frame name.
    pub name: String,
    /// Whether the file header signals animation (have_animation=true).
    /// When true, duration/timecode fields are written for normal frames.
    pub have_animation: bool,
    /// Whether the file header signals have_timecodes.
    pub have_timecodes: bool,
    /// Duration in ticks (for animation).
    pub duration: u32,
    /// Timecode (if have_timecodes).
    pub timecode: u32,
    /// Whether this is the last frame.
    pub is_last: bool,
    /// LF level for LfFrame (frame_type=1). Written as u2S(1,2,3,4).
    /// Only meaningful when frame_type == LfFrame. Typically 1 for DC frames.
    pub lf_level: u32,
    /// Enable gaborish (Gabor-like blur in decoder loop filter).
    pub gaborish: bool,
    /// Number of EPF (Edge-Preserving Filter) iterations (0-3).
    pub epf_iters: u32,
    /// Optional custom EPF sigma parameters `[quant_mul, pass0_sigma_scale, pass2_sigma_scale, border_sad_mul]`.
    /// `None` writes `epf_sigma_custom = false` (100% byte-identical default).
    pub epf_sigma: Option<[f32; 4]>,
    /// EPF sigma for Modular frames (`epf_sigma_for_modular`, ISO 18181-1 / libjxl `loop_filter.cc:90`).
    /// Always serialized as F16 when `encoding == Encoding::Modular && epf_iters > 0`. Must be >= 1e-4.
    pub epf_sigma_for_modular: f32,
}

impl Default for FrameHeader {
    fn default() -> Self {
        Self {
            canvas_size: None,
            frame_type: FrameType::Regular,
            encoding: Encoding::VarDct,
            xyb_encoded: true,
            flags: 0,
            all_default_fast_path: false,
            do_ycbcr: false,
            jpeg_upsampling: [0; 3],
            upsampling: 1,
            ec_upsampling: Vec::new(),
            group_size_shift: 1,
            x_qm_scale: 2,
            b_qm_scale: 2,
            num_passes: 1,
            pass_shifts: Vec::new(),
            num_ds: 0,
            ds_downsample: Vec::new(),
            ds_last_pass: Vec::new(),
            x0: 0,
            y0: 0,
            width: 0,
            height: 0,
            blend_mode: BlendMode::Replace,
            blend_source: 0,
            ec_blend_modes: Vec::new(),
            ec_blend_sources: Vec::new(),
            alpha_blend_channel: 0,
            save_as_reference: 0,
            save_before_ct: false,
            name: String::new(),
            have_animation: false,
            have_timecodes: false,
            duration: 0,
            timecode: 0,
            is_last: true,
            lf_level: 0,
            gaborish: true,
            epf_iters: 2,
            epf_sigma: None,
            epf_sigma_for_modular: 1.0,
        }
    }
}

impl FrameHeader {
    /// Creates a frame header for a lossy VarDCT frame with default parameters.
    ///
    /// Defaults: xyb_encoded=true, flags=SKIP_ADAPTIVE_LF_SMOOTHING (0x80),
    /// gaborish=true, epf_iters=2.
    pub fn lossy() -> Self {
        Self {
            encoding: Encoding::VarDct,
            xyb_encoded: true,
            flags: 0x80, // SKIP_ADAPTIVE_LF_SMOOTHING
            gaborish: true,
            epf_iters: 2,
            ..Default::default()
        }
    }

    /// Creates a frame header for a lossless Modular frame.
    ///
    /// Defaults: xyb_encoded=false, do_ycbcr=false, flags=0,
    /// group_size_shift=1 (256), gaborish=false, epf_iters=0.
    pub fn lossless() -> Self {
        Self {
            encoding: Encoding::Modular,
            xyb_encoded: false,
            do_ycbcr: false,
            flags: 0,
            group_size_shift: 1,
            gaborish: false,
            epf_iters: 0,
            ..Default::default()
        }
    }

    /// Creates a frame header for an LF (DC) frame.
    ///
    /// LfFrames contain DC coefficients at 1/8 resolution, encoded as modular.
    /// Uses xyb_encoded=true, group_size_shift=1 (256), no loop filter.
    /// The `width` and `height` are the DC frame dimensions (xsize_blocks × ysize_blocks).
    pub fn lf_frame(width: u32, height: u32, lf_level: u32) -> Self {
        Self {
            frame_type: FrameType::LfFrame,
            encoding: Encoding::Modular,
            xyb_encoded: true,
            flags: SKIP_ADAPTIVE_LF_SMOOTHING,
            gaborish: false,
            epf_iters: 0,
            is_last: false,
            save_before_ct: false,
            width,
            height,
            lf_level,
            group_size_shift: 1, // 256
            ..Default::default()
        }
    }

    /// Writes the frame header to the bitstream.
    ///
    /// Follows the JXL codestream specification (ISO 18181-1) Table A.2.
    pub fn write(&self, writer: &mut BitWriter) -> Result<()> {
        self.write_fields(writer)?;
        writer.record_frame(self)
    }

    fn write_fields(&self, writer: &mut BitWriter) -> Result<()> {
        let normal_frame =
            self.frame_type == FrameType::Regular || self.frame_type == FrameType::SkipProgressive;
        if normal_frame && self.have_crop() && self.canvas_size.is_none() {
            return Err(crate::error::Error::InvalidInput(
                "cropped frame header requires full image dimensions".into(),
            ));
        }
        // all_default: true only when all fields match the decoder's default
        // VarDCT default frame: Regular, VarDCT, no flags, do_ycbcr=true,
        // upsampling=1, group_size_shift=1, x_qm_scale=3/b_qm_scale=2, 1 pass,
        // no crop, Replace blend, is_last=true, no name, gab+epf2
        let all_default = self.is_all_default();
        writer.write_bit(all_default)?;
        if all_default {
            return Ok(());
        }

        // frame_type
        writer.write(2, self.frame_type as u64)?;

        // encoding
        writer.write(1, self.encoding as u64)?;

        // flags (U64)
        writer.write_u64_coder(self.flags)?;

        // do_ycbcr: only present when xyb_encoded is false
        if !self.xyb_encoded {
            writer.write_bit(self.do_ycbcr)?;
        }

        // jpeg_upsampling: only for VarDCT with YCbCr (when do_ycbcr and !xyb_encoded)
        if self.encoding == Encoding::VarDct && self.do_ycbcr && !self.xyb_encoded {
            for &up in &self.jpeg_upsampling {
                writer.write(2, up as u64)?;
            }
        }

        // upsampling, ec_upsampling: not present when USE_LF_FRAME flag is set
        // (jxl-rs frame_header.rs:288-300)
        if self.flags & USE_LF_FRAME == 0 {
            // An extra channel may be coded at a COARSER resolution than the
            // colour channels but never a finer one: `ec_upsampling <
            // upsampling` is invalid and every decoder rejects it (jxl-oxide:
            // "EC upsampling < color upsampling, which is invalid"). libjxl
            // enforces the same on the encoder side by clamping
            // `ec_resampling` up to `resampling` (`enc_frame.cc:2658-2659`).
            // Caught here rather than emitted, because a header that no
            // decoder accepts is silent data loss for the caller — this fired
            // on lossy `with_resampling(N) + alpha`, which downsampled alpha
            // by N while leaving `ec_upsampling` at 1 (2026-08-30).
            if let Some(bad) = self.ec_upsampling.iter().find(|&&e| e < self.upsampling) {
                return Err(crate::error::Error::InvalidInput(alloc::format!(
                    "frame header would be undecodable: ec_upsampling {bad} < upsampling {} \
                     (an extra channel may be coarser than colour, never finer)",
                    self.upsampling
                )));
            }
            // upsampling (U32: 1, 2, 4, 8)
            writer.write_u32_coder(self.upsampling, 1, 2, 4, 8, 0)?;

            // ec_upsampling per extra channel
            for &ecu in &self.ec_upsampling {
                writer.write_u32_coder(ecu, 1, 2, 4, 8, 0)?;
            }
        }

        // group_size_shift: Modular only (VarDCT uses fixed 256x256 groups)
        if self.encoding == Encoding::Modular {
            writer.write(2, self.group_size_shift as u64)?;
        }

        // x_qm_scale, b_qm_scale: VarDCT + xyb_encoded only
        if self.encoding == Encoding::VarDct && self.xyb_encoded {
            writer.write(3, self.x_qm_scale as u64)?;
            writer.write(3, self.b_qm_scale as u64)?;
        }

        // num_passes: not present for ReferenceOnly frames (libjxl spec)
        if self.frame_type != FrameType::ReferenceOnly {
            // num_passes (U32: 1, 2, 3, 4+u(3))
            writer.write_u32_coder(self.num_passes, 1, 2, 3, 4, 3)?;
            if self.num_passes != 1 {
                self.write_passes(writer)?;
            }
        }

        // lf_level: only for LfFrame, written as u2S(1, 2, 3, 4)
        // (jxl-rs frame_header.rs:321-324, after passes, before have_crop)
        if self.frame_type == FrameType::LfFrame {
            writer.write_u32_coder(self.lf_level, 1, 2, 3, 4, 0)?;
        }

        // have_crop: present for all frame types except LfFrame
        if self.frame_type != FrameType::LfFrame {
            let have_crop = self.have_crop();
            writer.write_bit(have_crop)?;
            if have_crop {
                // x0, y0: only for Regular/SkipProgressive frames (not ReferenceOnly)
                if self.frame_type != FrameType::ReferenceOnly {
                    self.write_crop_origin(writer)?;
                }
                // width, height: always present when have_crop
                Self::write_crop_u32(writer, self.width)?;
                Self::write_crop_u32(writer, self.height)?;
            }
        }

        // blending_info (for Regular or SkipProgressive frames)
        if normal_frame {
            self.write_blending_info(writer)?;
        }

        // ec_blending_info per extra channel.
        //
        // Each ec has its own `source` (libjxl `BlendingInfo::source` in
        // frame_header.cc:90, one per `extra_channel_blending_info[i]`).
        // When `ec_blend_sources` is shorter than `ec_blend_modes` the
        // missing entries are treated as `0` — the historical default
        // that all callers but the chunk-2 `with_auto_delta_frames`
        // path actually want.
        if normal_frame {
            for (i, &mode) in self.ec_blend_modes.iter().enumerate() {
                let source = self.ec_blend_sources.get(i).copied().unwrap_or(0);
                self.write_ec_blending_info(mode, source, writer)?;
            }
        }

        // duration and timecode (for animated normal frames)
        if normal_frame && self.have_animation {
            // duration: U32(Val(0), Val(1), Bits(8), Bits(32))
            match self.duration {
                0 => writer.write(2, 0)?,
                1 => writer.write(2, 1)?,
                d if d <= 255 => {
                    writer.write(2, 2)?;
                    writer.write(8, d as u64)?;
                }
                d => {
                    writer.write(2, 3)?;
                    writer.write(32, d as u64)?;
                }
            }
            if self.have_timecodes {
                writer.write(32, self.timecode as u64)?;
            }
        }

        // is_last (for Regular or SkipProgressive)
        if normal_frame {
            writer.write_bit(self.is_last)?;
        }

        // save_as_reference (only when !is_last and not LfFrame)
        if !self.is_last && self.frame_type != FrameType::LfFrame {
            writer.write(2, self.save_as_reference as u64)?;

            // save_before_ct has two independent conditions (libjxl spec):
            // 1. ReferenceOnly frames: ALWAYS present (default true)
            // 2. Normal frames that reset canvas and can be referenced: present (default false)
            if self.frame_type == FrameType::ReferenceOnly {
                writer.write_bit(self.save_before_ct)?;
            } else {
                let resets_canvas = self.blend_mode == BlendMode::Replace && self.covers_canvas();
                let can_be_referenced = self.duration == 0 || self.save_as_reference != 0;
                if resets_canvas && can_be_referenced && normal_frame {
                    writer.write_bit(self.save_before_ct)?;
                }
            }
        }

        // name
        self.write_name(writer)?;

        // restoration_filter (loop filter)
        self.write_loop_filter(writer)?;

        // frame header extensions (U64, always 0 for now)
        writer.write_u64_coder(0)?;

        Ok(())
    }

    fn have_crop(&self) -> bool {
        self.x0 != 0 || self.y0 != 0 || self.width != 0 || self.height != 0
    }

    /// F.2 uses image coverage, including crops extending beyond the canvas.
    /// Widen before adding so large dimensions and negative origins cannot wrap.
    fn covers_canvas(&self) -> bool {
        !self.have_crop()
            || self.canvas_size.is_some_and(|(width, height)| {
                self.x0 <= 0
                    && self.y0 <= 0
                    && i64::from(self.x0) + i64::from(self.width) >= i64::from(width)
                    && i64::from(self.y0) + i64::from(self.height) >= i64::from(height)
            })
    }

    /// Writes crop information.
    ///
    /// Crop dimensions use U32(Bits(8), Bits(11)+256, Bits(14)+2048, Bits(30)+18432).
    /// x0/y0 are packed-signed first, then encoded with the same distribution.
    /// Writes crop origin (x0, y0) as UnpackSigned values.
    fn write_crop_origin(&self, writer: &mut BitWriter) -> Result<()> {
        let x0u = if self.x0 >= 0 {
            (self.x0 as u32) << 1
        } else {
            (((-self.x0 - 1) as u32) << 1) | 1
        };
        let y0u = if self.y0 >= 0 {
            (self.y0 as u32) << 1
        } else {
            (((-self.y0 - 1) as u32) << 1) | 1
        };
        Self::write_crop_u32(writer, x0u)?;
        Self::write_crop_u32(writer, y0u)?;
        Ok(())
    }

    /// Encodes a single crop dimension value using U32(Bits(8), Bits(11)+256, Bits(14)+2304, Bits(30)+18688).
    fn write_crop_u32(writer: &mut BitWriter, value: u32) -> Result<()> {
        if value < 256 {
            writer.write(2, 0)?; // selector 0: Bits(8)
            writer.write(8, value as u64)?;
        } else if value < 2304 {
            writer.write(2, 1)?; // selector 1: Bits(11)+256
            writer.write(11, (value - 256) as u64)?;
        } else if value < 18688 {
            writer.write(2, 2)?; // selector 2: Bits(14)+2304
            writer.write(14, (value - 2304) as u64)?;
        } else {
            writer.write(2, 3)?; // selector 3: Bits(30)+18688
            writer.write(30, (value - 18688) as u64)?;
        }
        Ok(())
    }

    /// Writes blending information for the main frame.
    ///
    /// Order MUST match libjxl `BlendingInfo::VisitFields`:
    /// mode → (alpha_channel + clamp if Blend/AlphaWeightedAdd / Mul) → source.
    /// Reversing alpha_channel/clamp and source breaks decoding: the bits
    /// after `mode` line up by position in the bitstream, not by field
    /// name.
    fn write_blending_info(&self, writer: &mut BitWriter) -> Result<()> {
        writer.write_u32_coder(self.blend_mode as u32, 0, 1, 2, 3, 2)?;

        let has_extras = !self.ec_blend_modes.is_empty();

        // alpha_channel: only when extras > 0 AND (Blend || AlphaWeightedAdd).
        // Matches the decoder gate at jxl-rs frame_header.rs:124.
        if has_extras
            && (self.blend_mode == BlendMode::Blend
                || self.blend_mode == BlendMode::AlphaWeightedAdd)
        {
            writer.write_u32_coder(self.alpha_blend_channel, 0, 1, 2, 3, 3)?;
        }
        // clamp: extras > 0 AND (Blend || AlphaWeightedAdd) OR mode == Mul.
        if (has_extras
            && (self.blend_mode == BlendMode::Blend
                || self.blend_mode == BlendMode::AlphaWeightedAdd))
            || self.blend_mode == BlendMode::Mul
        {
            writer.write_bit(false)?; // clamp = false
        }

        // source: only when not (full_frame && Replace) — same as the
        // decoder's `resets_canvas` predicate.
        if !(self.covers_canvas() && self.blend_mode == BlendMode::Replace) {
            writer.write(2, self.blend_source as u64)?;
        }

        Ok(())
    }

    /// Writes blending information for an extra channel.
    /// Same field order as `write_blending_info`.
    ///
    /// `source` is the reference slot the ec composites against (0–3).
    /// Defaults to `0` for callers that don't track per-ec sources
    /// (matches the historical behaviour), but the chunk-2
    /// `with_auto_delta_frames` RGBA path threads the main
    /// `blend_source` through here so an `Add`-of-zero alpha lands on
    /// the same reference slot the main `Add`-of-zero RGB does (without
    /// this, the alpha would be added to the empty slot 0 and decode
    /// as the encoded zero).
    fn write_ec_blending_info(
        &self,
        mode: BlendMode,
        source: u32,
        writer: &mut BitWriter,
    ) -> Result<()> {
        writer.write_u32_coder(mode as u32, 0, 1, 2, 3, 2)?;

        let has_extras = !self.ec_blend_modes.is_empty();

        if has_extras && (mode == BlendMode::Blend || mode == BlendMode::AlphaWeightedAdd) {
            writer.write_u32_coder(0, 0, 1, 2, 3, 3)?; // alpha channel = 0
        }
        if (has_extras && (mode == BlendMode::Blend || mode == BlendMode::AlphaWeightedAdd))
            || mode == BlendMode::Mul
        {
            writer.write_bit(false)?; // clamp = false
        }

        if !(self.covers_canvas() && mode == BlendMode::Replace) {
            writer.write(2, source as u64)?;
        }

        Ok(())
    }

    /// Writes the frame name.
    ///
    /// Length codec is `U32(Val(0), Bits(4), 16 + Bits(5), 48 + Bits(10))`
    /// — matches libjxl `FrameHeader::VisitFields` and the decoder side of
    /// `String::read_unconditional` in jxl-rs / jxl-oxide. Ranges:
    /// - selector 0: length 0 (no name bytes follow)
    /// - selector 1: 4-bit length 0..=15 (only used for non-empty names ≤ 15 bytes)
    /// - selector 2: 5-bit length 16..=47
    /// - selector 3: 10-bit length 48..=1071
    fn write_name(&self, writer: &mut BitWriter) -> Result<()> {
        let name_len = self.name.len() as u32;
        if name_len == 0 {
            writer.write(2, 0)?; // selector 0 = length 0
        } else if name_len <= 15 {
            writer.write(2, 1)?;
            writer.write(4, name_len as u64)?;
        } else if name_len <= 47 {
            writer.write(2, 2)?;
            writer.write(5, (name_len - 16) as u64)?;
        } else {
            debug_assert!(
                name_len <= 1071,
                "frame name too long ({} bytes, max 1071)",
                name_len
            );
            writer.write(2, 3)?;
            writer.write(10, (name_len - 48) as u64)?;
        }
        for byte in self.name.bytes() {
            writer.write(8, byte as u64)?;
        }
        Ok(())
    }

    /// Writes the loop filter (restoration_filter) section.
    fn write_loop_filter(&self, writer: &mut BitWriter) -> Result<()> {
        // all_default means gab=true, epf_iters=2, default epf_sigma (decoder defaults)
        let lf_all_default = self.gaborish && self.epf_iters == 2 && self.epf_sigma.is_none();

        writer.write_bit(lf_all_default)?;
        if lf_all_default {
            return Ok(());
        }

        // gab
        writer.write_bit(self.gaborish)?;
        if self.gaborish {
            writer.write_bit(false)?; // gab_custom = false (use default weights)
        }

        // epf_iters
        writer.write(2, self.epf_iters as u64)?;

        // EPF custom parameters (only when epf_iters > 0)
        if self.epf_iters > 0 {
            if self.encoding != Encoding::Modular {
                writer.write_bit(false)?; // epf_sharp_custom = false (VarDCT only)
            }
            writer.write_bit(false)?; // epf_weight_custom = false
            if let Some(sig) = self.epf_sigma {
                writer.write_bit(true)?; // epf_sigma_custom = true
                let start = if self.encoding == Encoding::Modular {
                    1
                } else {
                    0
                };
                for &v in &sig[start..] {
                    crate::f16::write_f16(v, writer)?;
                }
            } else {
                writer.write_bit(false)?; // epf_sigma_custom = false
            }
            if self.encoding == Encoding::Modular {
                crate::f16::write_f16(self.epf_sigma_for_modular.max(1e-4), writer)?;
            }
        }

        // loop filter extensions (U64)
        writer.write_u64_coder(0)?;

        Ok(())
    }

    /// Writes the Passes struct when num_passes > 1.
    ///
    /// Format (from jxl-rs decoder):
    /// - num_ds: u2S(0, 1, 2, Bits(1)+3)
    /// - shift[0..num_passes-1]: Bits(2) each
    /// - downsample[0..num_ds]: u2S(1, 2, 4, 8)
    /// - last_pass[0..num_ds]: u2S(0, 1, 2, Bits(3))
    fn write_passes(&self, writer: &mut BitWriter) -> Result<()> {
        // num_ds: u2S(0, 1, 2, Bits(1)+3)
        writer.write_u32_coder(self.num_ds, 0, 1, 2, 3, 1)?;

        // shift[0..num_passes-1]: Bits(2) each
        for i in 0..self.num_passes.saturating_sub(1) as usize {
            let shift = self.pass_shifts.get(i).copied().unwrap_or(0);
            writer.write(2, shift as u64)?;
        }

        // downsample[0..num_ds]: u2S(1, 2, 4, 8)
        for i in 0..self.num_ds as usize {
            let ds = self.ds_downsample.get(i).copied().unwrap_or(1);
            writer.write_u32_coder(ds, 1, 2, 4, 8, 0)?;
        }

        // last_pass[0..num_ds]: u2S(0, 1, 2, Bits(3))
        for i in 0..self.num_ds as usize {
            let lp = self.ds_last_pass.get(i).copied().unwrap_or(0);
            writer.write_u32_coder(lp, 0, 1, 2, 0, 3)?;
        }

        Ok(())
    }

    /// Returns true if all fields match the decoder's "all_default" frame header.
    ///
    /// The all_default frame header is: Regular VarDCT, no flags, do_ycbcr=true,
    /// upsampling=1, group_size_shift=1, x_qm_scale=3/b_qm_scale=2, 1 pass, no crop,
    /// Replace blend, is_last=true, no name, default loop filter (gab+epf2).
    /// Whether every serialized field equals the JXL spec default, so
    /// `all_default = 1` (one bit) may replace the ~24-bit long form.
    ///
    /// **`x_qm_scale`'s spec default is 3, not 2** (libjxl
    /// `frame_header.cc`: `visitor->Bits(3, 3, &x_qm_scale)` against
    /// `Bits(3, 2, &b_qm_scale)` on the very next line — only the *b*
    /// scale defaults to 2). This predicate demanded 2 until 2026-08-31,
    /// which made it **unreachable**: `DistanceParams` starts
    /// `x_qm_scale` at 3 and only ever increments, so no VarDCT frame
    /// could satisfy it. Worse than dead code, it was a latent
    /// correctness hazard — had it ever fired at 2, the decoder would
    /// have reconstructed 3 and dequantized the X channel against a
    /// different matrix than the encoder used.
    ///
    /// There was a SECOND, independent unreachability bug — see the
    /// `do_ycbcr` note in the body.
    ///
    /// Gated on [`Self::all_default_fast_path`] so the reachability fix
    /// cannot move zen-mode bytes; see `docs/LIBJXL_DIVERGENCES.md`
    /// Section D.
    fn is_all_default(&self) -> bool {
        self.all_default_fast_path
            && self.frame_type == FrameType::Regular
            && self.encoding == Encoding::VarDct
            && self.xyb_encoded
            && self.flags == 0
            // NOTE: `do_ycbcr` is deliberately NOT tested. It is only
            // serialized when `!xyb_encoded` (libjxl reads the
            // `alternate` bool only in that branch), and `xyb_encoded`
            // is required just above — so the field cannot appear in
            // the stream here. Until 2026-08-31 this read
            // `&& self.do_ycbcr`, requiring a field that `Default`
            // sets to `false` and that no XYB frame ever writes: the
            // SECOND independent reason this predicate could never
            // fire (the first was `x_qm_scale == 2`; see the doc
            // above). Two unreachability bugs in one predicate is what
            // dead code buys you — neither was ever exercised.
            && self.upsampling == 1
            // The extra-channel vectors must be at their DEFAULTS, not
            // EMPTY. libjxl's `Bundle::AllDefault` compares serialized
            // values, and an alpha channel at `ec_upsampling = 1` /
            // `BlendMode::kReplace` / `source = 0` matches the defaults
            // exactly — cjxl writes the one-bit header for RGBA frames.
            // Demanding emptiness (which is what this said until
            // 2026-08-31) excluded every RGBA encode for no reason: on
            // `all_default` the writer returns before the EC fields, so
            // the decoder reconstructs those same defaults.
            && self.ec_upsampling.iter().all(|&u| u == 1)
            && self.ec_blend_modes.iter().all(|&m| m == BlendMode::Replace)
            && self.ec_blend_sources.iter().all(|&s| s == 0)
            && self.alpha_blend_channel == 0
            && self.group_size_shift == 1
            && self.x_qm_scale == 3
            && self.b_qm_scale == 2
            && self.num_passes == 1
            && self.pass_shifts.is_empty()
            && self.x0 == 0
            && self.y0 == 0
            && self.width == 0
            && self.height == 0
            && self.blend_mode == BlendMode::Replace
            && self.blend_source == 0
            && self.save_as_reference == 0
            && !self.save_before_ct
            && self.name.is_empty()
            && !self.have_animation
            && self.is_last
            && self.gaborish
            && self.epf_iters == 2
            && self.epf_sigma.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_blending_writers_match_unmodified_libjxl_v012() {
        for row in include_str!("blending_v012.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let fields: Vec<_> = row.split('\t').collect();
            let case: Vec<u32> = fields[0]
                .split(':')
                .skip(1)
                .map(|v| v.parse().unwrap())
                .collect();
            let [alpha, partial, mode] = case.as_slice() else {
                panic!("invalid oracle case")
            };
            let mode = match mode {
                0 => BlendMode::Replace,
                1 => BlendMode::Add,
                2 => BlendMode::Blend,
                3 => BlendMode::AlphaWeightedAdd,
                4 => BlendMode::Mul,
                _ => unreachable!(),
            };
            let mut frame = FrameHeader::lossy();
            frame.canvas_size = Some((64, 32));
            frame.width = if *partial != 0 { 32 } else { 64 };
            frame.height = 32;
            frame.blend_mode = mode;
            frame.blend_source = 1;
            frame.ec_blend_modes = vec![mode; *alpha as usize];
            let expected: Vec<u8> = fields[2]
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u8::from_str_radix(core::str::from_utf8(pair).unwrap(), 16).unwrap())
                .collect();
            for extra in [false, true] {
                let mut writer = BitWriter::new();
                if extra {
                    frame.write_ec_blending_info(mode, 1, &mut writer).unwrap();
                } else {
                    frame.write_blending_info(&mut writer).unwrap();
                }
                assert_eq!(
                    (writer.bits_written(), writer.finish_with_padding()),
                    (fields[1].parse().unwrap(), expected.clone()),
                    "{} extra={extra}",
                    fields[0]
                );
            }
        }
    }

    #[test]
    fn covering_crop_predicate_checks_every_edge_without_overflow() {
        let mut frame = FrameHeader::lossy();
        assert!(frame.covers_canvas());
        frame.canvas_size = Some((64, 32));
        for (x, y, width, height, covers) in [
            (0, 0, 64, 32, true),
            (-1, -1, 65, 33, true),
            (-1, -1, 64, 33, false),
            (-1, -1, 65, 32, false),
            (1, 0, 64, 32, false),
            (0, 1, 64, 32, false),
            (0, 0, 63, 32, false),
            (0, 0, 64, 31, false),
            (i32::MIN, i32::MIN, u32::MAX, u32::MAX, true),
            (i32::MAX, 0, u32::MAX, 32, false),
        ] {
            frame.x0 = x;
            frame.y0 = y;
            frame.width = width;
            frame.height = height;
            assert_eq!(frame.covers_canvas(), covers, "{x},{y},{width},{height}");
        }
    }

    #[test]
    fn cropped_normal_header_needs_canvas_before_writing() {
        let mut frame = FrameHeader::lossy();
        frame.width = 8;
        frame.height = 8;
        let mut writer = BitWriter::new();
        assert!(frame.write(&mut writer).is_err());
        assert_eq!(writer.bits_written(), 0);
        frame.canvas_size = Some((8, 8));
        frame.write(&mut writer).unwrap();
    }

    #[test]
    fn non_normal_headers_ignore_main_and_extra_blending() {
        for kind in [FrameType::ReferenceOnly, FrameType::LfFrame] {
            let mut frame = FrameHeader::lossless();
            frame.frame_type = kind;
            frame.is_last = false;
            frame.save_before_ct = kind == FrameType::ReferenceOnly;
            frame.lf_level = 1;
            frame.ec_upsampling = vec![1];
            let mut baseline = BitWriter::new();
            frame.write(&mut baseline).unwrap();
            let expected = (baseline.bits_written(), baseline.finish_with_padding());
            for mode in [
                BlendMode::Replace,
                BlendMode::Add,
                BlendMode::Blend,
                BlendMode::AlphaWeightedAdd,
                BlendMode::Mul,
            ] {
                frame.blend_mode = mode;
                frame.blend_source = 3;
                frame.ec_blend_modes = vec![mode];
                frame.ec_blend_sources = vec![3];
                let mut actual = BitWriter::new();
                frame.write(&mut actual).unwrap();
                assert_eq!(
                    (actual.bits_written(), actual.finish_with_padding()),
                    expected
                );
            }
        }
    }

    #[test]
    fn frame_grammar_matches_unmodified_libjxl_v012() {
        for row in include_str!("frame_header_v012.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let fields: Vec<_> = row.split('\t').collect();
            let case: Vec<u32> = fields[0].split(':').map(|v| v.parse().unwrap()).collect();
            let [modular, alpha, kind, crop] = case.as_slice() else {
                panic!("invalid oracle case")
            };
            let mut frame = if *modular != 0 {
                FrameHeader::lossless()
            } else {
                FrameHeader::lossy()
            };
            frame.canvas_size = Some((64, 32));
            frame.frame_type = match kind {
                0 => FrameType::Regular,
                2 => FrameType::ReferenceOnly,
                3 => FrameType::SkipProgressive,
                _ => unreachable!(),
            };
            frame.x_qm_scale = 3;
            frame.have_animation = true;
            frame.duration = 10;
            frame.is_last = false;
            frame.save_as_reference = 2;
            frame.save_before_ct = *kind == 2;
            frame.name = "oracle".into();
            frame.ec_upsampling = vec![1; *alpha as usize];
            frame.ec_blend_modes = vec![BlendMode::Replace; *alpha as usize];
            frame.ec_blend_sources = vec![1; *alpha as usize];
            frame.blend_source = 1;
            match crop {
                0 => {}
                1 => {
                    frame.width = 64;
                    frame.height = 32;
                }
                2 => {
                    frame.x0 = -1;
                    frame.y0 = -1;
                    frame.width = 66;
                    frame.height = 34;
                }
                3 => {
                    frame.x0 = 1;
                    frame.y0 = 1;
                    frame.width = 32;
                    frame.height = 16;
                }
                _ => unreachable!(),
            }
            let mut writer = BitWriter::new();
            frame.write(&mut writer).unwrap();
            let bits = writer.bits_written();
            let bytes = writer.finish_with_padding();
            let expected: Vec<u8> = fields[2]
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u8::from_str_radix(core::str::from_utf8(pair).unwrap(), 16).unwrap())
                .collect();
            assert_eq!(
                (bits, bytes),
                (fields[1].parse().unwrap(), expected),
                "case {}",
                fields[0]
            );
        }
    }

    #[test]
    fn test_default_frame() {
        let frame = FrameHeader::lossy();
        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
    }

    #[test]
    fn test_lossless_frame() {
        let frame = FrameHeader::lossless();
        assert_eq!(frame.encoding, Encoding::Modular);
        assert!(!frame.do_ycbcr);
        assert!(!frame.gaborish);
        assert_eq!(frame.epf_iters, 0);

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_frame_type_values() {
        assert_eq!(FrameType::Regular as u8, 0);
        assert_eq!(FrameType::LfFrame as u8, 1);
        assert_eq!(FrameType::ReferenceOnly as u8, 2);
        assert_eq!(FrameType::SkipProgressive as u8, 3);
    }

    #[test]
    fn test_encoding_values() {
        assert_eq!(Encoding::VarDct as u8, 0);
        assert_eq!(Encoding::Modular as u8, 1);
    }

    #[test]
    fn test_blend_mode_values() {
        assert_eq!(BlendMode::Replace as u8, 0);
        assert_eq!(BlendMode::Add as u8, 1);
        assert_eq!(BlendMode::Blend as u8, 2);
        assert_eq!(BlendMode::AlphaWeightedAdd as u8, 3);
        assert_eq!(BlendMode::Mul as u8, 4);
    }

    #[test]
    fn test_frame_with_crop() {
        let mut frame = FrameHeader::lossy();
        frame.canvas_size = Some((30000, 30000));
        frame.x0 = 0;
        frame.y0 = 0;
        frame.width = 20000;
        frame.height = 20000;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 10);
    }

    #[test]
    fn test_frame_with_large_crop_offset() {
        let mut frame = FrameHeader::lossy();
        frame.canvas_size = Some((30000, 30000));
        frame.x0 = 128;
        frame.y0 = 128;
        frame.width = 20000;
        frame.height = 20000;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 10);
    }

    #[test]
    fn test_frame_with_name() {
        let mut frame = FrameHeader::lossy();
        frame.name = "TestFrame".to_string();

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 80);
    }

    #[test]
    fn test_frame_with_long_name() {
        let mut frame = FrameHeader::lossy();
        frame.name = "ThisIsAVeryLongFrameName".to_string();

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 200);
    }

    #[test]
    fn test_lf_frame_type() {
        // Use the dedicated constructor which sets lf_level correctly
        let frame = FrameHeader::lf_frame(32, 32, 1);

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_reference_only_frame() {
        let mut frame = FrameHeader::lossy();
        frame.frame_type = FrameType::ReferenceOnly;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_skip_progressive_frame() {
        let mut frame = FrameHeader::lossy();
        frame.frame_type = FrameType::SkipProgressive;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_blend_mode_add() {
        let mut frame = FrameHeader::lossy();
        frame.blend_mode = BlendMode::Add;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_blend_mode_blend_with_alpha() {
        let mut frame = FrameHeader::lossy();
        frame.blend_mode = BlendMode::Blend;
        frame.alpha_blend_channel = 1;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_blend_mode_alpha_weighted_add() {
        let mut frame = FrameHeader::lossy();
        frame.blend_mode = BlendMode::AlphaWeightedAdd;
        frame.alpha_blend_channel = 2;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_blend_mode_mul() {
        let mut frame = FrameHeader::lossy();
        frame.blend_mode = BlendMode::Mul;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_upsampling_factors() {
        for upsampling in [1, 2, 4, 8] {
            let mut frame = FrameHeader::lossy();
            frame.upsampling = upsampling;

            let mut writer = BitWriter::new();
            frame.write(&mut writer).unwrap();
            assert!(writer.bits_written() > 0);
        }
    }

    #[test]
    fn test_ec_upsampling() {
        let mut frame = FrameHeader::lossy();
        frame.ec_upsampling = vec![2, 4, 8];

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_group_size_shift() {
        for shift in 0..4 {
            let mut frame = FrameHeader::lossless();
            frame.group_size_shift = shift;

            let mut writer = BitWriter::new();
            frame.write(&mut writer).unwrap();
            assert!(writer.bits_written() > 0);
        }
    }

    #[test]
    fn test_save_as_reference() {
        let mut frame = FrameHeader::lossy();
        frame.save_as_reference = 2;
        frame.is_last = false; // save_as_reference only written when !is_last

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_not_last_frame() {
        let mut frame = FrameHeader::lossy();
        frame.is_last = false;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_vardct_loop_filter_all_default() {
        // gab=true, epf=2 → all_default for loop filter
        let frame = FrameHeader::lossy();
        assert!(frame.gaborish && frame.epf_iters == 2);

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
    }

    #[test]
    fn test_vardct_no_gaborish() {
        let mut frame = FrameHeader::lossy();
        frame.gaborish = false;
        frame.epf_iters = 1;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_vardct_no_epf() {
        let mut frame = FrameHeader::lossy();
        frame.gaborish = true;
        frame.epf_iters = 0;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_vardct_with_noise() {
        let mut frame = FrameHeader::lossy();
        frame.flags = 0x80 | 0x01; // SKIP_LF_SMOOTHING + ENABLE_NOISE

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_vardct_custom_qm_scale() {
        let mut frame = FrameHeader::lossy();
        frame.x_qm_scale = 5;
        frame.b_qm_scale = 4;

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_vardct_with_extra_channels() {
        let mut frame = FrameHeader::lossy();
        frame.ec_upsampling = vec![1]; // one extra channel, no upsampling
        frame.ec_blend_modes = vec![BlendMode::Replace];

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    #[test]
    fn test_lossless_with_extra_channels() {
        let mut frame = FrameHeader::lossless();
        frame.ec_upsampling = vec![1]; // one extra channel, no upsampling
        frame.ec_blend_modes = vec![BlendMode::Replace];

        let mut writer = BitWriter::new();
        frame.write(&mut writer).unwrap();
        assert!(writer.bits_written() > 0);
    }

    /// Verify that our VarDCT frame header matches the old hand-written write_frame_header()
    /// bit for bit. Parameters: x_qm=3, b_qm=2, epf=1, noise=false, gab=true, 0 extra channels.
    #[test]
    fn test_vardct_bit_exact_vs_old() {
        // Old path equivalent:
        // flags = 128 (0x80), x_qm=3, b_qm=2, epf=1, gab=true, 0 extra channels
        let mut old_writer = BitWriter::new();
        // Manually replicate the old write_frame_header():
        old_writer.write(1, 0).unwrap(); // not all_default
        old_writer.write(2, 0).unwrap(); // RegularFrame
        old_writer.write(1, 0).unwrap(); // VarDCT
        old_writer.write(2, 2).unwrap(); // flags U64 selector 2
        old_writer.write(8, 128 - 17).unwrap(); // flags = 128
        old_writer.write(2, 0).unwrap(); // upsampling = 1
        old_writer.write(3, 3).unwrap(); // x_qm_scale
        old_writer.write(3, 2).unwrap(); // b_qm_scale
        old_writer.write(2, 0).unwrap(); // num_passes = 1
        old_writer.write(1, 0).unwrap(); // have_crop = false
        old_writer.write(2, 0).unwrap(); // blend = Replace
        old_writer.write(1, 1).unwrap(); // is_last
        old_writer.write(2, 0).unwrap(); // name = ""
        // Loop filter: not all_default (gab=true but epf=1, not 2)
        old_writer.write(1, 0).unwrap(); // lf not all_default
        old_writer.write(1, 1).unwrap(); // gab = true
        old_writer.write(1, 0).unwrap(); // gab_custom = false
        old_writer.write(2, 1).unwrap(); // epf_iters = 1
        old_writer.write(1, 0).unwrap(); // epf_sharp_custom = false
        old_writer.write(1, 0).unwrap(); // epf_weight_custom = false
        old_writer.write(1, 0).unwrap(); // epf_sigma_custom = false
        old_writer.write(2, 0).unwrap(); // lf_extensions = 0
        old_writer.write(2, 0).unwrap(); // frame_extensions = 0

        let mut new_writer = BitWriter::new();
        let mut frame = FrameHeader::lossy();
        frame.x_qm_scale = 3;
        frame.b_qm_scale = 2;
        frame.epf_iters = 1;
        frame.write(&mut new_writer).unwrap();

        // Compare bit counts (writers may not be byte-aligned)
        assert_eq!(
            old_writer.bits_written(),
            new_writer.bits_written(),
            "VarDCT frame header bit count should match"
        );
        // Pad and compare bytes
        old_writer.zero_pad_to_byte();
        new_writer.zero_pad_to_byte();
        assert_eq!(
            old_writer.finish(),
            new_writer.finish(),
            "VarDCT frame header should be bit-exact"
        );
    }

    /// Verify VarDCT with gab=true, epf=2 (loop filter all_default).
    #[test]
    fn test_vardct_lf_all_default_bit_exact() {
        let mut old_writer = BitWriter::new();
        old_writer.write(1, 0).unwrap(); // not all_default
        old_writer.write(2, 0).unwrap(); // RegularFrame
        old_writer.write(1, 0).unwrap(); // VarDCT
        old_writer.write(2, 2).unwrap(); // flags U64 selector 2
        old_writer.write(8, 128 - 17).unwrap(); // flags = 128
        old_writer.write(2, 0).unwrap(); // upsampling = 1
        old_writer.write(3, 3).unwrap(); // x_qm_scale
        old_writer.write(3, 2).unwrap(); // b_qm_scale
        old_writer.write(2, 0).unwrap(); // num_passes = 1
        old_writer.write(1, 0).unwrap(); // have_crop = false
        old_writer.write(2, 0).unwrap(); // blend = Replace
        old_writer.write(1, 1).unwrap(); // is_last
        old_writer.write(2, 0).unwrap(); // name = ""
        old_writer.write(1, 1).unwrap(); // lf all_default
        old_writer.write(2, 0).unwrap(); // frame_extensions = 0

        let mut new_writer = BitWriter::new();
        let mut frame = FrameHeader::lossy();
        frame.x_qm_scale = 3;
        frame.b_qm_scale = 2;
        frame.gaborish = true;
        frame.epf_iters = 2;
        frame.write(&mut new_writer).unwrap();

        assert_eq!(
            old_writer.bits_written(),
            new_writer.bits_written(),
            "VarDCT lf all_default bit count should match"
        );
        old_writer.zero_pad_to_byte();
        new_writer.zero_pad_to_byte();
        assert_eq!(
            old_writer.finish(),
            new_writer.finish(),
            "VarDCT with lf all_default should be bit-exact"
        );
    }
}
