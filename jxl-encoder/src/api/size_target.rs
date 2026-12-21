// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::{ConfigRef, EncodeError, EncodeRequest, EncodeResult, Result, at, at_from};
use alloc::boxed::Box;

/// Outcome of a bounded search over caller-supplied lossy distances.
#[derive(Debug)]
#[non_exhaustive]
pub enum SizeTargetOutcome {
    /// The first tested distance whose complete output fit the budget.
    Fit {
        /// The exact native distance passed to that trial.
        distance: f32,
        /// Number of complete encodes performed.
        trials: usize,
        /// The selected stream and its native execution statistics.
        result: Box<EncodeResult>,
    },
    /// Every candidate exceeded the budget.
    TooLarge {
        /// Minimum complete file size measured across the trials.
        smallest_bytes: usize,
        /// Number of complete encodes performed.
        trials: usize,
    },
}

impl EncodeRequest<'_> {
    /// Encode at the first supplied distance that fits a complete file budget.
    ///
    /// Supply at least one finite positive distance, in strictly ascending
    /// order up to 25. The first fit prefers the finer requested distance.
    /// The search makes no monotonicity assumption about actual encoded sizes.
    /// Metadata and container bytes count towards the budget. Each trial uses
    /// the request's native limits and stop token. Discarded files and working
    /// allocations are released before the next trial.
    ///
    /// Returns an error if the request is lossless, the ladder is invalid, or
    /// a trial fails. If every trial encodes successfully but exceeds the byte
    /// cap, the outcome reports the smallest file size without returning bytes.
    /// Loop traces retain reconstructions, so size searches require tracing off.
    #[track_caller]
    pub fn encode_to_size(
        self,
        pixels: &[u8],
        max_output_bytes: usize,
        distances: &[f32],
    ) -> Result<SizeTargetOutcome> {
        let ConfigRef::Lossy(config) = self.config else {
            return Err(at!(EncodeError::InvalidConfig {
                message: "a file-size target requires a lossy still request".into(),
            }));
        };
        if self.loop_trace.is_some() {
            return Err(at!(EncodeError::InvalidConfig {
                message: "file-size search does not retain perceptual-loop traces".into(),
            }));
        }
        if distances.is_empty()
            || distances
                .iter()
                .any(|&d| !d.is_finite() || d <= 0.0 || d > crate::validation::DISTANCE_MAX)
            || distances.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(at!(EncodeError::InvalidConfig {
                message: "size search requires strictly ascending distances in (0, 25]".into(),
            }));
        }

        let mut trial = config.clone();
        let mut smallest = usize::MAX;
        for (index, &distance) in distances.iter().enumerate() {
            crate::error::check_stop(self.stop).map_err(at_from)?;
            trial.distance = distance;
            let request = EncodeRequest {
                config: ConfigRef::Lossy(&trial),
                ..self.clone()
            };
            let result = request.resolve()?.encode(pixels)?;
            let bytes = result
                .data()
                .expect("native byte-returning encode owns its output")
                .len();
            if bytes <= max_output_bytes {
                return Ok(SizeTargetOutcome::Fit {
                    distance,
                    trials: index + 1,
                    result: Box::new(result),
                });
            }
            smallest = smallest.min(bytes);
        }
        Ok(SizeTargetOutcome::TooLarge {
            smallest_bytes: smallest,
            trials: distances.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ImageMetadata, LosslessConfig, LossyConfig, PixelLayout};
    use alloc::vec::Vec;

    #[test]
    fn size_target_counts_full_output_and_returns_first_fitting_native_trial() {
        let (width, height) = (64, 40);
        let mut state = 114_632u32;
        let pixels: Vec<_> = (0..width * height * 3)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        let metadata = ImageMetadata::new().with_xmp(b"<x:xmpmeta xmlns:x='adobe:ns:meta/'/>");
        let config = LossyConfig::new(1.0).with_effort(3).with_threads(1);
        let request = || {
            config
                .encode_request(width, height, PixelLayout::Rgb8)
                .with_metadata(&metadata)
        };
        let mut coarse = config.clone();
        coarse.distance = 4.0;
        let expected = coarse
            .encode_request(width, height, PixelLayout::Rgb8)
            .with_metadata(&metadata)
            .encode(&pixels)
            .unwrap();
        let fine = request().encode(&pixels).unwrap();
        assert!(fine.len() > expected.len());
        match request()
            .encode_to_size(&pixels, expected.len(), &[1.0, 4.0, 8.0])
            .unwrap()
        {
            SizeTargetOutcome::Fit {
                distance,
                trials,
                result,
            } => {
                assert_eq!(distance, 4.0);
                assert_eq!(trials, 2);
                assert_eq!(result.data(), Some(expected.as_slice()));
            }
            other => panic!("expected an exact cap hit, got {other:?}"),
        }
        assert!(
            matches!(request().encode_to_size(&pixels, expected.len()-1, &[1.0, 4.0]).unwrap(), SizeTargetOutcome::TooLarge {smallest_bytes, trials: 2} if smallest_bytes == expected.len())
        );
    }

    #[test]
    fn size_target_rejects_invalid_ladders_before_encoding() {
        let config = LossyConfig::new(1.0);
        for ladder in [
            &[][..],
            &[1.0, 1.0],
            &[2.0, 1.0],
            &[0.0],
            &[f32::NAN],
            &[26.0],
        ] {
            let error = config
                .encode_request(1, 1, PixelLayout::Rgb8)
                .encode_to_size(&[], 0, ladder)
                .unwrap_err();
            assert!(matches!(error.error(), EncodeError::InvalidConfig { .. }));
        }
        let lossless = LosslessConfig::new();
        assert!(
            matches!(lossless.encode_request(1,1,PixelLayout::Rgb8).encode_to_size(&[0;3], 100, &[1.0]), Err(error) if matches!(error.error(), EncodeError::InvalidConfig { .. }))
        );
    }
}
