// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Configuration-level identity for a fixed raster and encode job.
//!
//! Sweep cells use native default color and no gain map. The adapter also
//! records explicit source color (including ICC) and its configured gain map.
//! Caller-supplied job metadata, resource limits and pixel contents still have
//! to match when using the digest as an encoded-byte key.

use core::hash::{Hash, Hasher};

use crate::api::{EncoderStrategy, SectionedTrees};
use crate::{LosslessConfig, LossyConfig, ProgressiveMode};
use zenpixels::ColorSpace;

/// Settings represented in the facade's existing operating-point fingerprint.
pub(super) enum ResolvedState<'a> {
    VarDct(&'a LossyConfig),
    Modular(&'a LosslessConfig),
}

impl ResolvedState<'_> {
    pub(crate) fn fingerprint(
        self,
        color: Option<&ColorSpace>,
        gain_map: Option<&[u8]>,
    ) -> Fingerprint {
        let mut hash = Fingerprint::new();
        match self {
            Self::VarDct(config) => {
                hash.write_u8(1);
                hash.write_u32(float_bits(config.distance()));
                hash.write_u8(config.effort());
                hash.write_u8(config.mode() as u8);
                hash.strategy(config.strategy());
                gaborish(config).hash(&mut hash);
                hash.write_i8(config.epf_level());
                // Keep legacy sweep fingerprints independent of native enum order.
                match config.progressive() {
                    ProgressiveMode::Single => hash.write_u8(0),
                    ProgressiveMode::QuantizedAcFullAc => hash.write_u8(1),
                    ProgressiveMode::Quantized3Pass => hash.write_u8(2),
                    ProgressiveMode::Spectral => hash.write_u8(3),
                    ProgressiveMode::SalienceSpectral => hash.write_u8(4),
                }
                config.noise().hash(&mut hash);
                hash.write_u8(config.faster_decoding());
                config.ans().hash(&mut hash);
                // A distance of zero disables lossy alpha and alpha squeeze.
                // Positive distances stay distinct across alpha bit depths.
                let alpha = config.alpha_distance().filter(|&distance| distance > 0.0);
                alpha.map(float_bits).hash(&mut hash);
                (alpha.is_some() && config.alpha_squeeze()).hash(&mut hash);
                config.codec_keeps_invisible().hash(&mut hash);
                if config.modular() {
                    hash.write_u8(0x4d);
                    config.modular_squeeze().hash(&mut hash);
                    config.modular_group_size().hash(&mut hash);
                }
            }
            Self::Modular(config) => {
                hash.write_u8(2);
                hash.write_u8(config.effort());
                hash.write_u8(config.mode() as u8);
                hash.strategy(config.strategy());
                config.modular_predictor().hash(&mut hash);
                let tier = config.faster_decoding();
                // The archival search can replace an automatic group size.
                let group = config
                    .modular_group_size()
                    .or((tier >= 2 && config.effort() <= 10).then_some(0));
                group.hash(&mut hash);
                hash.write_u8(tier);
                config.modular_palette_colors().hash(&mut hash);
                config.codec_keeps_invisible().hash(&mut hash);
                let ans = config.ans();
                ans.hash(&mut hash);

                let trees = config.sectioned_trees();
                hash.write_u8(trees as u8);
                // A consumer can enable jxl-encoder/parallel independently.
                // Auto can then switch to local trees at low effort.
                let parallel_auto = trees == SectionedTrees::Auto
                    && config.effort() <= 7
                    && config.threads() != 1
                    && ans
                    && config.resolved_profile().tree_learning;
                parallel_auto.hash(&mut hash);
            }
        }
        color.hash(&mut hash);
        gain_map.hash(&mut hash);
        hash
    }
}

/// Gaborish is suppressed at tier 4 and at small VarDCT distances.
pub(super) fn gaborish(config: &LossyConfig) -> Option<bool> {
    (config.effective_distance() > 0.5 && config.faster_decoding() < 4).then(|| config.gaborish())
}

pub(super) fn float_bits(value: f32) -> u32 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

pub(crate) struct Fingerprint(u64);

impl Fingerprint {
    pub(crate) fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn strategy(&mut self, strategy: &EncoderStrategy) {
        match strategy {
            EncoderStrategy::Libjxl => self.write_u8(0),
            EncoderStrategy::LeanFaster => self.write_u8(1),
            EncoderStrategy::Zenjxl => self.write_u8(2),
            EncoderStrategy::Aggressive => self.write_u8(3),
            EncoderStrategy::Custom(custom) => {
                self.write_u8(4);
                self.write(alloc::format!("{custom:?}").as_bytes());
                // Debug text is UTF-8. Delimit it before subsequent fields.
                self.write_u8(0xff);
            }
        }
    }
}

impl Hasher for Fingerprint {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }

    fn write_u16(&mut self, value: u16) {
        self.write(&value.to_le_bytes());
    }

    fn write_u32(&mut self, value: u32) {
        self.write(&value.to_le_bytes());
    }

    fn write_u64(&mut self, value: u64) {
        self.write(&value.to_le_bytes());
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn write_i16(&mut self, value: i16) {
        self.write(&value.to_le_bytes());
    }

    fn write_i32(&mut self, value: i32) {
        self.write(&value.to_le_bytes());
    }

    fn write_i64(&mut self, value: i64) {
        self.write(&value.to_le_bytes());
    }

    fn write_isize(&mut self, value: isize) {
        self.write_i64(value as i64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::job::Mode;
    use crate::{codec::JxlEncoderConfig, codec::operating::fingerprint};
    use zencodec::encode::{Effort, EncoderConfig};
    use zencodec::estimate::{ComputeEnvironment, ImageCharacteristics};
    use zenpixels::{PixelFormat, Primaries};

    #[test]
    fn migration_fingerprints_match_the_existing_sweep_contract() {
        // Explicit `with_gaborish(true)` preserves the pre-gaborish-default-off
        // facade fingerprints captured from the preceding sweep contract.
        let base = LossyConfig::new(1.0).with_gaborish(true);
        let progressive = LossyConfig::new(1.5)
            .with_gaborish(true)
            .with_progressive(ProgressiveMode::Quantized3Pass);
        let modular = LosslessConfig::new().with_effort(7).with_faster_decoding(3);
        let srgb = PixelFormat::RGB8_SRGB;
        let p3 = srgb.clone().with_primaries(Primaries::DisplayP3).unwrap();
        let gain_map = &[19, 133, 7][..];
        // Captured from the preceding facade fingerprint implementation.
        let arms = [
            (
                Mode::Lossy(base.clone()),
                srgb.clone(),
                None,
                0xa5c552d08077499e,
            ),
            (
                Mode::Lossy(progressive),
                srgb.clone(),
                None,
                0xe148fdc835a5c810,
            ),
            (
                Mode::Lossless(modular),
                srgb.clone(),
                None,
                0x1d2e8e6c2ed6e239,
            ),
            (
                Mode::Lossy(base.clone()),
                p3,
                Some(gain_map),
                0xebc76f9ce35e3c56,
            ),
        ];
        for (mode, format, gain_map, expected) in arms {
            let actual = fingerprint(&mode, &format, gain_map);
            assert_eq!(actual, expected);
        }
        // New default (gaborish=false) must match explicit with_gaborish(false)
        // and stay distinct from explicit with_gaborish(true).
        let default_fp = fingerprint(&Mode::Lossy(LossyConfig::new(1.0)), &srgb, None);
        let explicit_off_fp = fingerprint(
            &Mode::Lossy(LossyConfig::new(1.0).with_gaborish(false)),
            &srgb,
            None,
        );
        let explicit_on_fp = fingerprint(&Mode::Lossy(base), &srgb, None);
        assert_eq!(default_fp, explicit_off_fp);
        assert_ne!(default_fp, explicit_on_fp);
    }

    #[test]
    fn operating_report_binds_effort_and_distinguishes_size_evidence() {
        let fixed = JxlEncoderConfig::from(LossyConfig::new(1.0).with_threads(1))
            .try_with_effort(Effort::CodecSpecific(7))
            .unwrap();
        let image = ImageCharacteristics::new(1024, 1024, PixelFormat::RGB8_SRGB);
        let point = fixed.try_resolve_operating_point(&image).unwrap();
        assert_eq!(
            point.resolved_fingerprint(),
            Some(fixed.resolved_fingerprint(&image, None))
        );
        assert_ne!(
            point.resolved_fingerprint(),
            Some(fixed.resolved_fingerprint(&image, Some(&[1])))
        );
        assert!(point.relative_file_size().is_some());
        let unmatched = fixed
            .clone()
            .try_with_effort(Effort::CodecSpecific(5))
            .unwrap();
        assert!(
            unmatched
                .try_resolve_operating_point(&image)
                .unwrap()
                .relative_file_size()
                .is_none()
        );
        let single = fixed.estimate_encode_resources(&image, &ComputeEnvironment::conservative());
        let multi = fixed
            .estimate_encode_resources(&image, &ComputeEnvironment::conservative().with_cores(12));
        assert_eq!(
            single.peak_memory_bytes_est(),
            multi.peak_memory_bytes_est()
        );
        assert_eq!(single.wall_ms(), multi.wall_ms());
    }
}
