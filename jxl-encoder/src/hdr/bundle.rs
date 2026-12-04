// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing
//
// Wire format matches libjxl `gain_map.cc:JxlGainMapWriteBundle` exactly.

//! Typed `GainMapBundle` mirroring libjxl `JxlGainMapBundle`.

use alloc::vec::Vec;

use crate::api::EncodeError;
use crate::bit_writer::BitWriter;
use crate::container;
use crate::headers::color_encoding::ColorEncoding;

/// Helper: build an `EncodeError::InvalidInput` from a `String`.
/// The variant is a struct variant — re-typing `{ message: ... }` at
/// every call site is noise.
#[inline]
fn invalid(message: alloc::string::String) -> EncodeError {
    EncodeError::InvalidInput { message }
}

/// Owned, typed mirror of libjxl `JxlGainMapBundle` (`gain_map.h:38`).
///
/// Field ordering, semantics, and serialized wire format all match
/// libjxl 0.12.0. The `jxl-encoder` version is owned (`Vec<u8>` rather
/// than `*const u8` + `size`) and gets its color-encoding bytes from
/// our own [`ColorEncoding::write`] implementation instead of libjxl's
/// internal `jxl::Bundle::Write`.
///
/// # Wire layout (produced by [`Self::serialize`])
///
/// | field                      | size                                         |
/// |----------------------------|----------------------------------------------|
/// | `jhgm_version`             | 1 byte                                       |
/// | `gain_map_metadata_size`   | 2 bytes (BE u16)                             |
/// | `gain_map_metadata`        | `gain_map_metadata_size` bytes               |
/// | `color_encoding_size`      | 1 byte (0 if no color encoding present)      |
/// | `color_encoding`           | `color_encoding_size` bytes (byte-aligned)   |
/// | `alt_icc_size`             | 4 bytes (BE u32)                             |
/// | `alt_icc`                  | `alt_icc_size` bytes (compressed ICC)        |
/// | `gain_map`                 | remaining bytes (raw JXL codestream)         |
///
/// Cross-validated against `libjxl/lib/extras/gain_map.cc:83-153`.
#[derive(Clone, Debug)]
pub struct GainMapBundle {
    /// Version of the bundle layout. Always `0` for the current
    /// format; reserved for future ISO 21496-1 revisions.
    pub jhgm_version: u8,
    /// Raw ISO 21496-1 metadata payload — the bytes produced by
    /// `zenmeta::gainmap::serialize_iso21496_metadata(params, Iso21496Format::JxlJhgm)`.
    /// Must fit in a `u16` (≤ 65 535 bytes); the spec-defined metadata
    /// blob is always well under 1 KB so this is a practical no-op.
    pub iso21496_metadata: Vec<u8>,
    /// Color encoding of the reconstructed alternate image.
    ///
    /// `None` with an empty [`Self::alt_icc`] inherits the baseline image's
    /// encoding. This does not describe the gain-value codestream's colors.
    /// Its `want_icc` flag must agree with whether [`Self::alt_icc`] is nonempty.
    pub color_encoding: Option<ColorEncoding>,
    /// Compressed ICC profile bytes for the reconstructed alternate image's color
    /// space. Set when the HDR "alternate" image has an ICC profile
    /// distinct from the SDR base. Empty when not needed.
    pub alt_icc: Vec<u8>,
    /// Bare JXL codestream encoding the gain-map plane (typically a
    /// single-channel modular lossless JXL of the 8-bit gain values).
    /// Decoders read this back and treat it as a normal JXL stream.
    pub gain_map_codestream: Vec<u8>,
}

impl GainMapBundle {
    /// Construct a new bundle from raw components.
    ///
    /// This is a thin convenience over a struct literal; it exists so the
    /// `jhgm_version` default (`0`) lives in one place.
    #[must_use]
    pub fn new(iso21496_metadata: Vec<u8>, gain_map_codestream: Vec<u8>) -> Self {
        Self {
            jhgm_version: 0,
            iso21496_metadata,
            color_encoding: None,
            alt_icc: Vec::new(),
            gain_map_codestream,
        }
    }

    /// Set an explicit color encoding for the reconstructed alternate image.
    #[must_use]
    pub fn with_color_encoding(mut self, ce: ColorEncoding) -> Self {
        self.color_encoding = Some(ce);
        self
    }

    /// Set the compressed alternate ICC profile. Optional.
    ///
    /// Pass the **compressed** ICC bytes (the output of the JXL
    /// `PredictICC + Huffman` encoder) — libjxl writes the bytes here
    /// verbatim; matching its wire format means matching its choice
    /// of compressed bytes too. Most callers leave this empty. A nonempty
    /// profile requires [`Self::color_encoding`] with `want_icc = true`.
    #[must_use]
    pub fn with_alt_icc(mut self, alt_icc: Vec<u8>) -> Self {
        self.alt_icc = alt_icc;
        self
    }

    /// Compute the exact number of bytes [`Self::serialize`] will produce.
    ///
    /// Mirrors `JxlGainMapGetBundleSize` (`gain_map.cc:55-81`).
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError::InvalidInput`] if the metadata payload
    /// exceeds the u16 limit, the color-encoding bits exceed 255 bytes after
    /// padding, the version is nonzero, or alternate ICC presence disagrees
    /// with the color encoding's `want_icc` flag. Compressed profile contents
    /// and the embedded image's structure are not validated by this helper.
    pub fn serialized_size(&self) -> Result<usize, EncodeError> {
        if self.jhgm_version != 0 {
            return Err(invalid("gain-map bundle version must be zero".into()));
        }
        let want_icc = self.color_encoding.as_ref().is_some_and(|ce| ce.want_icc);
        if want_icc == self.alt_icc.is_empty() {
            return Err(invalid(
                "gain-map alternate ICC presence must match color_encoding.want_icc".into(),
            ));
        }
        if self.iso21496_metadata.len() > u16::MAX as usize {
            return Err(invalid(format!(
                "gain_map_metadata too large: {} bytes (max {})",
                self.iso21496_metadata.len(),
                u16::MAX
            )));
        }
        if self.alt_icc.len() > u32::MAX as usize {
            return Err(invalid(format!(
                "alt_icc too large: {} bytes (max {})",
                self.alt_icc.len(),
                u32::MAX
            )));
        }

        let color_encoding_bytes = self.color_encoding_bytes()?;
        if color_encoding_bytes.len() > u8::MAX as usize {
            return Err(invalid(format!(
                "color_encoding serialized to {} bytes (max {})",
                color_encoding_bytes.len(),
                u8::MAX
            )));
        }

        Ok(
            1                                                    // jhgm_version
            + 2                                                  // gain_map_metadata_size
            + self.iso21496_metadata.len()
            + 1                                                  // color_encoding_size
            + color_encoding_bytes.len()
            + 4                                                  // alt_icc_size
            + self.alt_icc.len()
            + self.gain_map_codestream.len(),
        )
    }

    /// Serialize the bundle to bytes ready for embedding in a `jhgm`
    /// container box.
    ///
    /// Output matches libjxl `JxlGainMapWriteBundle` byte-for-byte.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError::InvalidInput`] for any of the bounds
    /// violations documented on [`Self::serialized_size`].
    pub fn serialize(&self) -> Result<Vec<u8>, EncodeError> {
        let total = self.serialized_size()?;
        let mut out = Vec::with_capacity(total);
        self.serialize_into_reserved(&mut out)?;
        Ok(out)
    }

    /// Append to caller-reserved storage without growing the output allocation.
    pub(crate) fn serialize_into_reserved(&self, out: &mut Vec<u8>) -> Result<(), EncodeError> {
        let total = self.serialized_size()?;
        if total > out.capacity() - out.len() {
            return Err(invalid("gain-map output capacity is insufficient".into()));
        }
        let start = out.len();
        let color_encoding_bytes = self.color_encoding_bytes()?;

        // 1. jhgm_version (1 byte)
        out.push(self.jhgm_version);

        // 2. gain_map_metadata_size (2 bytes, big-endian)
        let metadata_size = self.iso21496_metadata.len() as u16;
        out.extend_from_slice(&metadata_size.to_be_bytes());

        // 3. gain_map_metadata (metadata_size bytes)
        out.extend_from_slice(&self.iso21496_metadata);

        // 4. color_encoding_size (1 byte) + color_encoding bytes
        out.push(color_encoding_bytes.len() as u8);
        out.extend_from_slice(&color_encoding_bytes);

        // 5. alt_icc_size (4 bytes, big-endian) + alt_icc bytes
        let alt_icc_size = self.alt_icc.len() as u32;
        out.extend_from_slice(&alt_icc_size.to_be_bytes());
        out.extend_from_slice(&self.alt_icc);

        // 6. gain_map_codestream (remaining bytes)
        out.extend_from_slice(&self.gain_map_codestream);

        debug_assert_eq!(
            out.len() - start,
            total,
            "serialized_size {total} != actual {}",
            out.len() - start
        );
        Ok(())
    }

    /// Produce the byte-aligned encoding of `self.color_encoding`, or
    /// an empty vector when no color encoding is set.
    ///
    /// libjxl writes a `BitWriter`, calls `ZeroPadToByte`, and uses the
    /// resulting `Span<const uint8_t>` (`gain_map.cc:96-104, 127-129`).
    /// We do the same with our own [`BitWriter`].
    fn color_encoding_bytes(&self) -> Result<Vec<u8>, EncodeError> {
        let Some(ref ce) = self.color_encoding else {
            return Ok(Vec::new());
        };
        let mut bw = BitWriter::new();
        ce.write(&mut bw)?;
        Ok(bw.finish_with_padding())
    }
}

/// Wrap [`crate::container::append_gain_map_box`] for a typed bundle.
///
/// Serializes `bundle` and appends a `jhgm` box to `jxl_data`. If
/// `jxl_data` is a bare codestream, it is wrapped in a container first.
///
/// # Errors
///
/// Forwards errors from [`GainMapBundle::serialize`] and
/// [`crate::container::append_gain_map_box`], including an existing gain map.
pub fn append_gain_map_bundle(
    jxl_data: &[u8],
    bundle: &GainMapBundle,
) -> Result<Vec<u8>, EncodeError> {
    let payload = bundle.serialize()?;
    container::append_gain_map_box(jxl_data, &payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headers::color_encoding::ColorEncoding;

    #[test]
    fn reserved_serializer_preserves_prefix_and_refuses_short_storage() {
        let bundle = GainMapBundle::new(vec![1, 2, 3], vec![0xff, 0x0a]);
        let expected = bundle.serialize().unwrap();
        let mut out = Vec::with_capacity(expected.len() + 3);
        out.extend_from_slice(b"box");
        let capacity = out.capacity();
        bundle.serialize_into_reserved(&mut out).unwrap();
        assert_eq!(&out[..3], b"box");
        assert_eq!(&out[3..], expected);
        assert_eq!(out.capacity(), capacity);
        let mut short = vec![42];
        let before = short.clone();
        assert!(bundle.serialize_into_reserved(&mut short).is_err());
        assert_eq!(short, before);
    }

    #[test]
    fn alternate_icc_flag_and_version_are_validated_before_writing() {
        let mut failures = Vec::new();
        for ce_kind in [None, Some(false), Some(true)] {
            for has_icc in [false, true] {
                for version in [0, 1, 255] {
                    let mut bundle = GainMapBundle::new(vec![1], vec![0xff, 0x0a]);
                    bundle.jhgm_version = version;
                    if let Some(want_icc) = ce_kind {
                        let mut ce = ColorEncoding::srgb();
                        ce.want_icc = want_icc;
                        bundle.color_encoding = Some(ce);
                    }
                    if has_icc {
                        bundle.alt_icc = vec![42];
                    }
                    let valid = version == 0 && ce_kind.unwrap_or(false) == has_icc;
                    let size = bundle.serialized_size();
                    let bytes = bundle.serialize();
                    let mut reserved = Vec::with_capacity(64);
                    reserved.extend_from_slice(b"prefix");
                    let before = reserved.clone();
                    let appended = bundle.serialize_into_reserved(&mut reserved);
                    if size.is_ok() != valid || bytes.is_ok() != valid || appended.is_ok() != valid
                    {
                        failures.push(format!("ce={ce_kind:?}, icc={has_icc}, version={version}"));
                    }
                    if !valid && appended.is_err() {
                        assert_eq!(reserved, before);
                    }
                    if valid {
                        assert_eq!(bytes.as_ref().unwrap().len(), size.unwrap());
                        assert_eq!(&reserved[..6], b"prefix");
                        assert_eq!(&reserved[6..], bytes.as_ref().unwrap());
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "invalid metadata accepted: {failures:?}"
        );
    }

    #[test]
    fn empty_bundle_layout_matches_libjxl_shape() {
        // jhgm_version + meta_size(=0) + cenc_size(=0) + alt_icc_size(=0)
        // = 1 + 2 + 1 + 4 = 8 bytes
        let b = GainMapBundle::new(Vec::new(), Vec::new());
        let bytes = b.serialize().unwrap();
        assert_eq!(bytes.len(), 8);
        assert_eq!(bytes[0], 0); // jhgm_version
        assert_eq!(&bytes[1..3], &[0, 0]); // metadata_size BE
        assert_eq!(bytes[3], 0); // color_encoding_size
        assert_eq!(&bytes[4..8], &[0, 0, 0, 0]); // alt_icc_size BE
    }

    #[test]
    fn serialized_size_matches_serialize_len() {
        let meta = vec![1u8, 2, 3, 4, 5];
        let codestream = vec![0xFFu8, 0x0A, 0x10, 0x20, 0x30];
        let b = GainMapBundle::new(meta.clone(), codestream.clone());
        let expected = b.serialized_size().unwrap();
        let actual = b.serialize().unwrap();
        assert_eq!(actual.len(), expected);
    }

    #[test]
    fn metadata_size_is_big_endian() {
        // 257 = 0x0101 → MSB first per libjxl `StoreBE16`.
        let meta = vec![0u8; 257];
        let b = GainMapBundle::new(meta, Vec::new());
        let bytes = b.serialize().unwrap();
        assert_eq!(&bytes[1..3], &[0x01, 0x01]);
    }

    #[test]
    fn alt_icc_size_is_big_endian() {
        let codestream = vec![0xFFu8, 0x0A];
        let alt_icc = vec![0x42u8; 0x00010203];
        let mut ce = ColorEncoding::srgb();
        ce.want_icc = true;
        let b = GainMapBundle::new(Vec::new(), codestream.clone())
            .with_color_encoding(ce)
            .with_alt_icc(alt_icc);
        let bytes = b.serialize().unwrap();
        // Skip the alternate ColorEncoding; the ICC length stays a BE u32.
        let offset = 4 + usize::from(bytes[3]);
        assert_eq!(&bytes[offset..offset + 4], &[0x00, 0x01, 0x02, 0x03]);
    }

    #[test]
    fn gain_map_codestream_appears_at_tail() {
        let codestream = vec![0xDEu8, 0xAD, 0xBE, 0xEF];
        let b = GainMapBundle::new(vec![0x77u8], codestream.clone());
        let bytes = b.serialize().unwrap();
        // jhgm_ver(1) + meta_size(2,=1) + meta(1) + cenc_size(1,=0)
        // + alt_icc_size(4,=0) + codestream(4)
        assert_eq!(bytes.len(), 1 + 2 + 1 + 1 + 4 + 4);
        assert_eq!(&bytes[bytes.len() - 4..], &codestream[..]);
    }

    #[test]
    fn with_color_encoding_serializes_byte_aligned() {
        // sRGB color encoding produces a 1-bit `all_default=1` payload.
        // After zero-padding to byte, that becomes a single 0x01 byte.
        let b =
            GainMapBundle::new(Vec::new(), Vec::new()).with_color_encoding(ColorEncoding::srgb());
        let bytes = b.serialize().unwrap();
        // jhgm_ver(1) + meta_size(2) + cenc_size(1,=1) + cenc(1) + alt_icc_size(4)
        // = 9 bytes
        assert_eq!(bytes.len(), 9);
        assert_eq!(bytes[3], 1, "color_encoding_size for srgb default");
        assert_eq!(bytes[4], 0x01, "srgb all_default bit packed to LSB");
    }

    #[test]
    fn append_gain_map_bundle_wraps_bare_codestream() {
        let bare = b"\xFF\x0A\x00\x01\x02";
        let bundle = GainMapBundle::new(vec![0u8], b"\xFF\x0Again".to_vec());
        let container_bytes = append_gain_map_bundle(bare, &bundle).unwrap();
        // Must start with the JXL container signature.
        assert_eq!(&container_bytes[..4], &[0u8, 0, 0, 0x0C]);
        // Must contain "jhgm" somewhere downstream.
        let needle = b"jhgm";
        assert!(
            container_bytes.windows(needle.len()).any(|w| w == needle),
            "expected jhgm box in output container"
        );
    }

    #[test]
    fn metadata_too_large_is_rejected() {
        let meta = vec![0u8; u16::MAX as usize + 1];
        let b = GainMapBundle::new(meta, Vec::new());
        assert!(b.serialize().is_err());
    }
}
