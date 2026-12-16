// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::{EncodePreflight, EncodeRequest, EncodeResult, PixelLayout, Result};

/// Input and resource decisions for an admitted still encode.
///
/// Tree admission is a resource decision made before pixel analysis. A frame
/// may use a different coding path when its pixels or requested tools rule out
/// local trees.
#[derive(Clone, Copy, Debug)]
pub struct EncodeAdmission {
    pub(super) dimensions: (u32, u32),
    pub(super) layout: PixelLayout,
    pub(super) effort: u8,
    pub(super) requested_threads: usize,
    pub(super) effective_threads: usize,
    pub(super) memory_cap: u64,
    pub(super) estimated_peak_bytes: u64,
    pub(super) sectioned_tree_estimate: bool,
}

impl EncodeAdmission {
    /// Source dimensions in pixels.
    pub fn dimensions(&self) -> (u32, u32) {
        self.dimensions
    }

    /// Declared source pixel layout.
    pub fn layout(&self) -> PixelLayout {
        self.layout
    }

    /// Native effort at admission.
    pub fn effort(&self) -> u8 {
        self.effort
    }

    /// Configured worker count, where zero requests the ambient pool.
    pub fn requested_threads(&self) -> usize {
        self.requested_threads
    }

    /// Worker count selected for this job, including for an ambient request.
    pub fn effective_threads(&self) -> usize {
        self.effective_threads
    }

    /// The cap applied by native preflight.
    pub fn memory_cap(&self) -> u64 {
        self.memory_cap
    }

    /// Estimated peak working set used by admission, in bytes.
    pub fn estimated_peak_bytes(&self) -> u64 {
        self.estimated_peak_bytes
    }

    /// Whether admission used the sectioned lossless tree estimate.
    pub fn uses_sectioned_tree_estimate(&self) -> bool {
        self.sectioned_tree_estimate
    }
}

/// A still-image encode with resource admission already resolved.
///
/// The request's config, metadata, and limits stay borrowed until encode.
/// Pixel and metadata validation still applies when encoding starts.
pub struct ResolvedEncodeJob<'a> {
    pub(super) request: EncodeRequest<'a>,
    pub(super) admission: EncodeAdmission,
    pub(super) preflight: EncodePreflight,
}

impl ResolvedEncodeJob<'_> {
    /// The declaration and resource decision that this encode will use.
    pub fn admission(&self) -> &EncodeAdmission {
        &self.admission
    }

    /// Encode the declared image using the bound admission decision.
    #[track_caller]
    pub fn encode(self, pixels: &[u8]) -> Result<EncodeResult> {
        self.request.encode_inner(pixels, Some(self.preflight))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EncodeError, Limits, LosslessConfig, LossyConfig};

    #[test]
    fn bound_admission_matches_request_bytes_and_estimate() {
        let config = LosslessConfig::new().with_effort(7).with_threads(1);
        let limits = Limits::new().with_max_memory_bytes(31_186_941);
        let pixels = [23, 94, 201].repeat(259 * 263);
        let request = || {
            config
                .encode_request(259, 263, PixelLayout::Rgb8)
                .with_limits(&limits)
        };
        let resolved = request().resolve().unwrap();
        let admission = *resolved.admission();
        assert_eq!(admission.dimensions(), (259, 263));
        assert_eq!(admission.layout(), PixelLayout::Rgb8);
        assert_eq!(admission.effort(), 7);
        assert_eq!(admission.requested_threads(), 1);
        assert_eq!(admission.effective_threads(), 1);
        assert_eq!(admission.memory_cap(), 31_186_941);
        assert!(admission.uses_sectioned_tree_estimate());
        let original = request().encode_with_stats(&pixels).unwrap();
        let bound = resolved.encode(&pixels).unwrap();
        assert_eq!(bound.data(), original.data());
        assert_eq!(
            bound.stats().estimated_peak_bytes(),
            admission.estimated_peak_bytes()
        );
        assert_eq!(
            original.stats().estimated_peak_bytes(),
            admission.estimated_peak_bytes()
        );
    }

    #[test]
    fn bound_admission_rejects_unsupported_declarations_and_checks_pixels() {
        let config = LossyConfig::new(1.0).with_effort(3);
        let request = || config.encode_request(16, 16, PixelLayout::Rgb8);
        let limits = Limits::new().with_max_memory_bytes(1);
        assert!(
            matches!(request().with_limits(&limits).resolve(), Err(error)
            if matches!(error.error(), EncodeError::LimitExceeded { .. }))
        );
        assert!(
            matches!(request().resolve().unwrap().encode(&[0]), Err(error)
            if matches!(error.error(), EncodeError::InvalidInput { .. }))
        );
    }

    #[test]
    fn bound_job_honors_cancellation_before_encoding() {
        use core::sync::atomic::{AtomicBool, Ordering};
        use enough::{Stop, StopReason};

        struct Cancel(AtomicBool);
        impl Stop for Cancel {
            fn check(&self) -> core::result::Result<(), StopReason> {
                if self.0.load(Ordering::Relaxed) {
                    Err(StopReason::Cancelled)
                } else {
                    Ok(())
                }
            }
        }

        let config = LosslessConfig::new();
        let stop = Cancel(AtomicBool::new(false));
        let request = || {
            config
                .encode_request(1, 1, PixelLayout::Rgb8)
                .with_stop(&stop)
        };
        let resolved = request().resolve().unwrap();
        stop.0.store(true, Ordering::Relaxed);
        assert!(matches!(resolved.encode(&[]), Err(error)
            if matches!(error.error(), EncodeError::Cancelled)));
        assert!(matches!(request().resolve(), Err(error)
            if matches!(error.error(), EncodeError::Cancelled)));
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn bound_ambient_width_survives_a_different_execution_pool() {
        use rayon::ThreadPoolBuilder;

        let serial = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let parallel = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let config = LosslessConfig::new().with_effort(7);
        let request = || config.encode_request(259, 263, PixelLayout::Rgb8);
        let pixels: Vec<_> = (0..259 * 263)
            .flat_map(|i| {
                let (x, y) = (i % 259, i / 259);
                let value = ((x * 9 + y * 33) ^ (y * x)) as u8;
                [value, value.wrapping_add(x as u8), value ^ y as u8]
            })
            .collect();

        let first = serial.install(|| request().resolve().unwrap());
        assert_eq!(first.admission().requested_threads(), 0);
        assert_eq!(first.admission().effective_threads(), 1);
        assert!(!first.admission().uses_sectioned_tree_estimate());
        let bound = parallel.install(|| first.encode(&pixels).unwrap());
        let original = serial.install(|| request().encode(&pixels).unwrap());
        let other = parallel.install(|| request().encode(&pixels).unwrap());
        assert_eq!(bound.data().unwrap(), original);
        assert_ne!(original, other);
    }

    #[cfg(not(feature = "parallel"))]
    #[test]
    fn bound_admission_uses_one_effective_worker_without_parallelism() {
        let config = LossyConfig::new(1.0).with_effort(3).with_threads(4);
        let resolved = config
            .encode_request(16, 16, PixelLayout::Rgb8)
            .resolve()
            .unwrap();
        let admission = resolved.admission();
        assert_eq!(admission.requested_threads(), 4);
        assert_eq!(admission.effective_threads(), 1);
        assert_eq!(
            admission.estimated_peak_bytes(),
            config
                .estimate_encode(16, 16, PixelLayout::Rgb8)
                .unwrap()
                .peak_memory_bytes
        );
    }
}
