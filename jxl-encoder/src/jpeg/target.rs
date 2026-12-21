// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use alloc::vec::Vec;

use crate::{At, EncodeError, ImageMetadata, Limits, LossyConfig, PixelLayout, Stop, at};

use super::encode_jpeg_recompress_auto_codestream;

/// Which recompression path to use. See the module docs for the crossover.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum JpegRecompressMethod {
    /// Coefficient-domain coarsening (PreserveJxl). Best at gentle targets.
    Coarsen,
    /// Pixel re-encode (VarDCT). Best at medium / aggressive targets.
    Reencode,
    /// Run both to the target and keep the smaller (the router). The default.
    #[default]
    Auto,
}

/// A scorer over `(reference_rgb8, distorted_rgb8, width, height) -> score`.
///
/// Both slices are tightly-packed RGB8 (3 bytes/pixel, `width*height*3` bytes),
/// the reference being the source JPEG's own decoded pixels (lossless
/// transcode). The score's *direction* is given by `higher_is_better` on the
/// recompress entry points (zensim-A / cvvdp: higher better; butteraugli: lower
/// better).
pub type RelativeScorer<'a> = dyn Fn(&[u8], &[u8], u32, u32) -> f32 + 'a;

/// Which perceptual metric an [`QualityTarget::Inferred`] is expressed in.
/// Used only for the **preliminary** floor table + abs↔relative mapping; the
/// scorer callback still does the actual scoring (supply one matching the
/// metric).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InferredMetric {
    /// zensim-A, native scale 0–100, higher = better (100 = identical).
    ZensimA,
    /// CVVDP JOD, native scale 0–10, higher = better.
    Cvvdp,
    /// Butteraugli (pnorm-3), distance ≥ 0, lower = better.
    Butteraugli,
}

impl InferredMetric {
    /// Score direction (true = higher is better).
    pub fn higher_is_better(self) -> bool {
        !matches!(self, InferredMetric::Butteraugli)
    }

    /// **Preliminary** additive map from an absolute target to the relative
    /// (vs-source) target the loop should aim for, given the source's `floor`.
    /// Model: a degradation of `Δ` below the floor in absolute terms is a
    /// degradation of `Δ` below "identical" in relative terms (perceptual
    /// degradations roughly add near the operating point). NOT calibrated —
    /// pending the abs↔relative sweep; see jxl-encoder
    /// `docs/JPEG_LOSSY_RECOMPRESSION.md`.
    pub fn approx_relative_target(self, abs_level: f32, floor: f32) -> f32 {
        match self {
            // higher-better, "identical" = top of scale (100 / 10):
            InferredMetric::ZensimA => (abs_level - floor + 100.0).clamp(0.0, 100.0),
            InferredMetric::Cvvdp => (abs_level - floor + 10.0).clamp(0.0, 10.0),
            // lower-better distance, "identical" = 0:
            InferredMetric::Butteraugli => (abs_level - floor).max(0.0),
        }
    }
}

/// What quality to hit. `Relative` is distortion vs the source's own pixels
/// (precise, directly measured by the scorer). `Inferred` is quality vs the
/// (unknown) original: the loop **clamps** an unreachable absolute target to the
/// lossless floor (the dominant inferred byte win), and otherwise aims at
/// `relative_target`. Build `Inferred` explicitly, or via the preliminary
/// [`QualityTarget::inferred_preliminary`] helper.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum QualityTarget {
    /// Distortion vs the source's own pixels (generation loss).
    Relative {
        /// Target score in the scorer's units.
        level: f32,
        /// Metric direction (true = higher better).
        higher_is_better: bool,
    },
    /// Quality vs the unknown original.
    Inferred {
        /// Desired absolute quality (vs the original), in the metric's units.
        abs_level: f32,
        /// Best achievable absolute quality from this source (the source's own
        /// quality vs the original) — predict from source quality.
        floor: f32,
        /// The relative (vs-source) score the loop should aim for to land at
        /// `abs_level` (caller-owned abs↔relative mapping).
        relative_target: f32,
        /// Metric direction (true = higher better).
        higher_is_better: bool,
    },
}

impl QualityTarget {
    /// **Preliminary** constructor: probe the source's quality
    /// (`zenjpeg::detect`), predict the floor from the N=5 calibration table,
    /// and derive `relative_target` via the additive map. Returns `None` if the
    /// source quality can't be read on the IJG scale (e.g. jpegli sources report
    /// a butteraugli-distance scale). NOT production-calibrated — see
    /// [`predict_inferred_floor`].
    pub fn inferred_preliminary(
        jpeg_bytes: &[u8],
        metric: InferredMetric,
        abs_level: f32,
    ) -> Option<Self> {
        let floor = predict_inferred_floor(jpeg_bytes, metric)?;
        Some(QualityTarget::Inferred {
            abs_level,
            floor,
            relative_target: metric.approx_relative_target(abs_level, floor),
            higher_is_better: metric.higher_is_better(),
        })
    }
}

/// Per-operation settings for JPEG quality-target recompression.
pub struct JpegRecompress<'a> {
    method: JpegRecompressMethod,
    target: QualityTarget,
    effort: u8,
    limits: Option<&'a Limits>,
    stop: Option<&'a dyn Stop>,
}

/// A native encode failure or an error returned by the caller's candidate decoder.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum JpegRecompressError<E> {
    /// JPEG parsing, resource admission, encoding, or cancellation failed.
    #[error(transparent)]
    Encode(#[from] At<EncodeError>),
    /// A candidate could not be rendered.
    #[error("JPEG XL candidate decode failed: {0}")]
    Decode(E),
}

impl<'a> JpegRecompress<'a> {
    /// Configure the route, quality target, and native effort.
    pub fn new(method: JpegRecompressMethod, target: QualityTarget, effort: u8) -> Self {
        Self {
            method,
            target,
            effort,
            limits: None,
            stop: None,
        }
    }

    /// Set the limits for each native encode. The candidate decoder owns its
    /// own admission, and the cap applies to each native working set.
    pub fn with_limits(mut self, limits: &'a Limits) -> Self {
        self.limits = Some(limits);
        self
    }

    /// Poll the caller's stop token between trials and within native encodes.
    pub fn with_stop(mut self, stop: &'a dyn Stop) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Search the chosen routes and return a complete bare codestream.
    ///
    /// `decode_rgb8` returns packed source-color RGB8 samples and dimensions.
    /// It must preserve source sample color for JPEGs carrying an ICC profile.
    /// Both routes score against the same decoded lossless transcode. Each
    /// route searches for the coarsest tested setting meeting the target and
    /// falls back to the lossless transcode if its gentle endpoint fails.
    /// In Auto mode the shorter route wins, with Coarsen winning ties.
    pub fn encode<E>(
        &self,
        jpeg: &[u8],
        decode_rgb8: impl Fn(&[u8]) -> Result<(Vec<u8>, u32, u32), E>,
        scorer: &RelativeScorer<'_>,
    ) -> Result<Vec<u8>, JpegRecompressError<E>> {
        self.check_stop()?;
        let floor = self.coarsen(jpeg, 1.0)?;
        let (target, higher_is_better) = match self.target {
            QualityTarget::Relative {
                level,
                higher_is_better,
            } => (level, higher_is_better),
            QualityTarget::Inferred {
                abs_level,
                floor: source_floor,
                relative_target,
                higher_is_better,
            } => {
                if better(abs_level, source_floor, higher_is_better) {
                    self.check_stop()?;
                    return Ok(floor);
                }
                (relative_target, higher_is_better)
            }
        };

        let decode = |stream: &[u8]| {
            self.check_stop()?;
            decode_rgb8(stream).map_err(JpegRecompressError::Decode)
        };
        let (reference, width, height) = decode(&floor)?;
        let samples = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3));
        if width == 0 || height == 0 || samples != Some(reference.len()) {
            return Err(at!(EncodeError::InvalidInput {
                message: "candidate decoder returned an invalid RGB8 image".into()
            })
            .into());
        }
        let score = |stream: &[u8]| -> Result<f32, JpegRecompressError<E>> {
            let (pixels, w, h) = decode(stream)?;
            self.check_stop()?;
            Ok(
                if (w, h) == (width, height) && pixels.len() == reference.len() {
                    scorer(&reference, &pixels, width, height)
                } else if higher_is_better {
                    f32::MIN
                } else {
                    f32::MAX
                },
            )
        };
        let meets = |value: f32| {
            if higher_is_better {
                value >= target
            } else {
                value <= target
            }
        };
        let coarsen = || {
            run_loop(
                |scale| {
                    let stream = self.coarsen(jpeg, scale)?;
                    let value = score(&stream)?;
                    Ok((stream, value))
                },
                1.0,
                6.0,
                f32::INFINITY,
                &meets,
                &floor,
            )
        };
        let reencode = || {
            let source_icc = zenjpeg::decoder::extract_icc_profile(jpeg);
            let meta = source_icc
                .as_deref()
                .map(|icc| ImageMetadata::new().with_icc_profile(icc));
            run_loop(
                |distance| {
                    self.check_stop()?;
                    let config = LossyConfig::new(distance).with_effort(self.effort);
                    let mut request = config.encode_request(width, height, PixelLayout::Rgb8);
                    if let Some(meta) = &meta {
                        request = request.with_metadata(meta);
                    }
                    if let Some(limits) = self.limits {
                        request = request.with_limits(limits);
                    }
                    if let Some(stop) = self.stop {
                        request = request.with_stop(stop);
                    }
                    let stream = request.encode(&reference)?;
                    let value = score(&stream)?;
                    Ok((stream, value))
                },
                0.3,
                4.0,
                crate::validation::DISTANCE_MAX,
                &meets,
                &floor,
            )
        };
        let selected = match self.method {
            JpegRecompressMethod::Coarsen => coarsen()?,
            JpegRecompressMethod::Reencode => reencode()?,
            JpegRecompressMethod::Auto => {
                let coarsened = coarsen()?;
                let reencoded = reencode()?;
                if coarsened.len() <= reencoded.len() {
                    coarsened
                } else {
                    reencoded
                }
            }
        };
        self.check_stop()?;
        Ok(selected)
    }

    fn check_stop(&self) -> Result<(), At<EncodeError>> {
        if let Some(stop) = self.stop {
            stop.check().map_err(|_| at!(EncodeError::Cancelled))?;
        }
        Ok(())
    }

    fn coarsen(&self, jpeg: &[u8], scale: f32) -> Result<Vec<u8>, At<EncodeError>> {
        self.check_stop()?;
        encode_jpeg_recompress_auto_codestream(jpeg, scale, self.effort, self.limits, self.stop)
            .map_err(|error| at!(EncodeError::from(error)))
    }
}

fn better(value: f32, reference: f32, higher_is_better: bool) -> bool {
    if higher_is_better {
        value > reference
    } else {
        value < reference
    }
}

/// **Preliminary** floor predictor: read the source's IJG quality
/// (`zenjpeg::detect::probe`) and interpolate the N=5 calibration table (CID22,
/// mean of 5 — `jxl-encoder/docs/JPEG_LOSSY_RECOMPRESSION.md`) to the best
/// achievable absolute quality from this source, in `metric`'s units. Returns
/// `None` when the source quality isn't on the IJG scale.
///
/// NOT production-calibrated — the table is a 5-image starting point pending a
/// proper size×quality×content sweep. Treat the result as an estimate; prefer a
/// caller-supplied floor when you have better calibration.
pub fn predict_inferred_floor(jpeg_bytes: &[u8], metric: InferredMetric) -> Option<f32> {
    let probe = zenjpeg::detect::probe(jpeg_bytes).ok()?;
    if probe.quality.scale != zenjpeg::detect::QualityScale::IjgQuality {
        return None;
    }
    let q = probe.quality.value;
    // (ijg_q, zensim_floor, butter_floor, cvvdp_floor) — N=5 CID22 means.
    const TABLE: [(f32, f32, f32, f32); 3] = [
        (72.0, 70.1, 1.477, 9.826),
        (82.0, 76.5, 1.291, 9.865),
        (92.0, 88.2, 0.668, 9.992),
    ];
    let pick = |f: fn(&(f32, f32, f32, f32)) -> f32| -> f32 {
        if q <= TABLE[0].0 {
            return f(&TABLE[0]);
        }
        if q >= TABLE[2].0 {
            return f(&TABLE[2]);
        }
        for w in TABLE.windows(2) {
            let (q0, q1) = (w[0].0, w[1].0);
            if q >= q0 && q <= q1 {
                let t = (q - q0) / (q1 - q0);
                return f(&w[0]) + t * (f(&w[1]) - f(&w[0]));
            }
        }
        f(&TABLE[2])
    };
    Some(match metric {
        InferredMetric::ZensimA => pick(|r| r.1),
        InferredMetric::Butteraugli => pick(|r| r.2),
        InferredMetric::Cvvdp => pick(|r| r.3),
    })
}

/// Verified-endpoint bisection over a quality knob: find the coarsest knob in
/// `[lo, hi]` (higher knob = lower quality = smaller) whose probe still meets the
/// target. `floor` is returned when even the gentlest knob (`lo`) fails.
fn run_loop<E>(
    probe: impl Fn(f32) -> Result<(Vec<u8>, f32), JpegRecompressError<E>>,
    lo: f32,
    hi: f32,
    max: f32,
    meets: &impl Fn(f32) -> bool,
    floor: &[u8],
) -> Result<Vec<u8>, JpegRecompressError<E>> {
    let (lo_cs, lo_sc) = probe(lo)?;
    if !meets(lo_sc) {
        // Even the gentlest setting can't reach the target → lossless floor.
        return Ok(floor.to_vec());
    }
    let mut best = lo_cs;
    let mut a = lo;
    let mut b = hi;

    // Extend the upper bound until coarsening fails to meet the target.
    let mut bracketed = false;
    for _ in 0..6 {
        let (cs, sc) = probe(b)?;
        if meets(sc) {
            best = cs;
            a = b;
            if b == max {
                return Ok(best);
            }
            b = (b * 1.8).min(max);
        } else {
            bracketed = true;
            break;
        }
    }
    if !bracketed {
        return Ok(best); // never failed up to the extended cap — coarsest wins
    }

    // Bisect [a (meets), b (fails)] for the coarsest meeting knob.
    for _ in 0..8 {
        let mid = 0.5 * (a + b);
        let (cs, sc) = probe(mid)?;
        if meets(sc) {
            best = cs;
            a = mid;
        } else {
            b = mid;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    const JPEG: &[u8] = include_bytes!("../../tests/fixtures/jbrd/base_a_420.jpg");

    fn decode(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32), &'static str> {
        let frame = zenjxl_decoder::decode(bytes).map_err(|_| "candidate did not decode")?;
        assert_eq!(frame.channels, 4);
        let rgb = frame
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| [px[0], px[1], px[2]])
            .collect();
        Ok((
            rgb,
            frame.width.try_into().unwrap(),
            frame.height.try_into().unwrap(),
        ))
    }

    #[test]
    fn auto_keeps_the_shorter_eligible_route() {
        let target = QualityTarget::Relative {
            level: 5.0,
            higher_is_better: false,
        };
        let scorer = |reference: &[u8], decoded: &[u8], _: u32, _: u32| {
            let error: u64 = reference
                .iter()
                .zip(decoded)
                .map(|(&r, &d)| u64::from(r.abs_diff(d)))
                .sum();
            error as f32 / reference.len() as f32
        };
        let encode = |method| {
            JpegRecompress::new(method, target, 3)
                .encode(JPEG, decode, &scorer)
                .unwrap()
        };
        let floor = encode_jpeg_recompress_auto_codestream(JPEG, 1.0, 3, None, None).unwrap();
        let reference = decode(&floor).unwrap();
        let coarsen = encode(JpegRecompressMethod::Coarsen);
        let reencode = encode(JpegRecompressMethod::Reencode);
        let auto = encode(JpegRecompressMethod::Auto);
        for stream in [&coarsen, &reencode, &auto] {
            let (samples, w, h) = decode(stream).unwrap();
            assert_eq!((w, h), (reference.1, reference.2));
            assert!(scorer(&reference.0, &samples, w, h) <= 5.0);
        }
        assert_eq!(
            auto,
            if coarsen.len() <= reencode.len() {
                coarsen
            } else {
                reencode
            }
        );
    }

    #[test]
    fn loose_reencode_target_stops_at_the_supported_distance() {
        let jpeg = include_bytes!("../../tests/fixtures/jbrd/base_c_444.jpg");
        let floor = encode_jpeg_recompress_auto_codestream(jpeg, 1.0, 3, None, None).unwrap();
        let (pixels, width, height) = decode(&floor).unwrap();
        let target = QualityTarget::Relative {
            level: 5.0,
            higher_is_better: false,
        };
        let scorer = |reference: &[u8], decoded: &[u8], _: u32, _: u32| {
            let error: u64 = reference
                .iter()
                .zip(decoded)
                .map(|(&r, &d)| u64::from(r.abs_diff(d)))
                .sum();
            error as f32 / reference.len() as f32
        };
        let actual = JpegRecompress::new(JpegRecompressMethod::Reencode, target, 3)
            .encode(jpeg, decode, &scorer)
            .unwrap();
        let expected = LossyConfig::new(crate::validation::DISTANCE_MAX)
            .with_effort(3)
            .encode(&pixels, width, height, PixelLayout::Rgb8)
            .unwrap();
        assert_eq!(actual, expected);
        let (samples, w, h) = decode(&actual).unwrap();
        assert_eq!((w, h), (width, height));
        assert!(scorer(&pixels, &samples, w, h) <= 5.0);
    }

    #[test]
    fn inferred_floor_and_decoder_error_remain_distinct() {
        let target = QualityTarget::Inferred {
            abs_level: 90.0,
            floor: 70.0,
            relative_target: 100.0,
            higher_is_better: true,
        };
        let unexpected = |_: &[u8], _: &[u8], _: u32, _: u32| panic!("score was not reached");
        let floor = JpegRecompress::new(JpegRecompressMethod::Auto, target, 3)
            .encode::<&str>(
                JPEG,
                |_| panic!("the floor requires no decoder"),
                &unexpected,
            )
            .unwrap();
        assert_eq!(
            floor,
            encode_jpeg_recompress_auto_codestream(JPEG, 1.0, 3, None, None).unwrap()
        );

        let relative = QualityTarget::Relative {
            level: 99.0,
            higher_is_better: true,
        };
        let result = JpegRecompress::new(JpegRecompressMethod::Auto, relative, 3).encode(
            JPEG,
            |_| Err("decoder error"),
            &unexpected,
        );
        assert!(matches!(
            result,
            Err(JpegRecompressError::Decode("decoder error"))
        ));

        struct Cancelled;
        impl Stop for Cancelled {
            fn check(&self) -> Result<(), enough::StopReason> {
                Err(enough::StopReason::Cancelled)
            }
        }
        let cancelled = JpegRecompress::new(JpegRecompressMethod::Auto, target, 3)
            .with_stop(&Cancelled)
            .encode(JPEG, decode, &unexpected);
        assert!(matches!(cancelled, Err(JpegRecompressError::Encode(error))
            if matches!(error.error(), EncodeError::Cancelled)));
    }
}
