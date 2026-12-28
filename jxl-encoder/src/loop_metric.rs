// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! A caller-supplied metric for the VarDCT perceptual quantization loop.
//!
//! **Unstable** (`__external_metric` / `psy-loop` features): the trait and its
//! contract may change in any release.
//!
//! The loop normally scores each reconstruction with butteraugli. Attach an
//! [`ExternalMetric`] with [`crate::EncodeRequest::with_external_metric`] — or
//! any [`zenpsy_api::PrepareReference`] metric via [`PsyLoopMetric`] /
//! [`crate::EncodeRequest::with_psy_metric`] (feature `psy-loop`) — and the
//! loop steers its per-block quantizer field and seed selection with it instead.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::sync::Mutex;

#[cfg(feature = "psy-loop")]
mod psy;
#[cfg(feature = "psy-loop")]
pub use psy::{PsyLoopMetric, PsySteeringPolicy};
#[cfg(feature = "psy-loop")]
mod psy_judge;
#[cfg(all(feature = "psy-loop", feature = "adaptive-rdo-polish"))]
pub(crate) use psy_judge::ErasedPreparedGroup;
#[cfg(feature = "psy-loop")]
pub use psy_judge::PsyJudgeConfig;
#[cfg(all(feature = "psy-loop", feature = "adaptive-rdo"))]
pub(crate) use psy_judge::{ErasedLocalRanker, ErasedLocalVeto, PatchRegion};
#[cfg(feature = "psy-loop")]
pub(crate) use psy_judge::{ErasedPatchJudge, RdoVetoPolicy, erase_patch_judge};

/// A perceptual metric the quantization loop can score with.
pub trait ExternalLoopMetric: Send {
    /// Require errors to fail encoding instead of retaining the previous loop
    /// state. Legacy callbacks keep their established fallback by default.
    fn strict_failures(&self) -> bool {
        false
    }

    /// Whether repeated identical inputs return bit-identical scores and tile
    /// distances with no call-dependent side effects, enabling fixed-point
    /// early stops in the perceptual loop.
    fn is_deterministic(&self) -> bool {
        false
    }

    /// Optional pre-allocation memory estimate (in bytes) for preparing a
    /// `width × height` reference, reserved against [`crate::Limits`].
    fn estimated_reference_bytes(&self, _width: usize, _height: usize) -> Option<usize> {
        None
    }

    /// Release reusable transient evaluation scratch (pyramids, diffmap pools)
    /// once the perceptual loop finishes, lowering Peak RSS before bitstream
    /// coding.
    fn release_scratch(&mut self) {}

    /// Declare source color and display luminance before reference preparation.
    fn configure_color(
        &mut self,
        _color: Option<&crate::headers::color_encoding::ColorEncoding>,
        _intensity_target: f32,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Optional lower-is-better loop loss target for `target_distance` (and an
    /// optional caller target-score override). Returning `Ok(None)` keeps the
    /// encoder's default target distance.
    fn configure_target(
        &mut self,
        _target_distance: f32,
        _target_score_override: Option<f32>,
    ) -> Result<Option<f32>, String> {
        Ok(None)
    }

    /// Called once per encode, before any [`Self::compare`], with the source
    /// as planar linear RGB (`width × height` values per plane, row-major,
    /// nominally in `[0, 1]`).
    ///
    /// # Errors
    /// By default an error stops the loop and retains the initial quant field.
    /// With [`Self::strict_failures`], encoding returns the failure.
    fn set_reference(
        &mut self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        width: usize,
        height: usize,
    ) -> Result<(), String>;

    /// Prepare with fresh encoder cancellation. The default forwards to
    /// [`Self::set_reference`].
    fn set_reference_with_stop(
        &mut self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        width: usize,
        height: usize,
        _stop: &dyn enough::Stop,
    ) -> Result<(), String> {
        self.set_reference(r, g, b, width, height)
    }

    /// Scores one reconstruction, planar linear RGB whose rows are `stride`
    /// values apart (`stride ≥ width`). Fills `diffmap` with `width × height`
    /// values, row-major, on the loop's lower-is-better scale, and returns the
    /// lower-is-better loss score.
    ///
    /// # Errors
    /// By default an error ends the current seed with the previous iteration's
    /// result. With [`Self::strict_failures`], encoding returns the failure.
    #[allow(clippy::too_many_arguments)]
    fn compare(
        &mut self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
        width: usize,
        height: usize,
        diffmap: &mut Vec<f32>,
    ) -> Result<f64, String>;

    /// Compare with fresh encoder cancellation. The default forwards to
    /// [`Self::compare`].
    #[allow(clippy::too_many_arguments)]
    fn compare_with_stop(
        &mut self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
        width: usize,
        height: usize,
        diffmap: &mut Vec<f32>,
        _stop: &dyn enough::Stop,
    ) -> Result<f64, String> {
        self.compare(r, g, b, stride, width, height, diffmap)
    }

    /// Zero-copy fast path for untraced loop iterations: evaluate the strided
    /// planar candidate and reduce its borrowed distortion map directly into
    /// `tile_dist` (`xsize_blocks * ysize_blocks`), avoiding any full-image
    /// diffmap allocation.
    ///
    /// Returning `None` tells the loop to fall back to [`Self::compare_with_stop`]
    /// and its default 16-norm tile reduction.
    #[allow(clippy::too_many_arguments)]
    fn compare_with_tiles(
        &mut self,
        _r: &[f32],
        _g: &[f32],
        _b: &[f32],
        _stride: usize,
        _width: usize,
        _height: usize,
        _ac_strategy: &crate::vardct::ac_strategy::AcStrategyMap,
        _tile_dist: &mut [f32],
        _stop: &dyn enough::Stop,
    ) -> Option<Result<f64, String>> {
        None
    }

    /// Zero-copy fast path for map-only iterations whose scalar score is unused.
    /// Defaults to [`Self::compare_with_tiles`] and discards the scalar score.
    #[allow(clippy::too_many_arguments)]
    fn compare_tiles_map_only(
        &mut self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
        width: usize,
        height: usize,
        ac_strategy: &crate::vardct::ac_strategy::AcStrategyMap,
        tile_dist: &mut [f32],
        stop: &dyn enough::Stop,
    ) -> Option<Result<(), String>> {
        self.compare_with_tiles(r, g, b, stride, width, height, ac_strategy, tile_dist, stop)
            .map(|res| res.map(|_| ()))
    }
    /// Whether this loop metric expects scale-free Lagrangian relative map steering.
    #[cfg(feature = "psy-loop")]
    #[doc(hidden)]
    fn prefers_lagrangian_steering(&self) -> bool {
        false
    }
}

/// A shared handle to an [`ExternalLoopMetric`]. Clones share one metric.
#[derive(Clone)]
pub struct ExternalMetric {
    inner: Arc<Mutex<Box<dyn ExternalLoopMetric>>>,
    #[cfg(feature = "psy-loop")]
    lagrangian_steering: bool,
}

impl core::fmt::Debug for ExternalMetric {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExternalMetric").finish_non_exhaustive()
    }
}

impl ExternalMetric {
    /// Wraps `metric` for [`crate::EncodeRequest::with_external_metric`].
    pub fn new(metric: impl ExternalLoopMetric + 'static) -> Self {
        #[cfg(feature = "psy-loop")]
        let lagrangian_steering = metric.prefers_lagrangian_steering();
        Self {
            inner: Arc::new(Mutex::new(Box::new(metric))),
            #[cfg(feature = "psy-loop")]
            lagrangian_steering,
        }
    }

    #[cfg(feature = "psy-loop")]
    pub(crate) fn uses_lagrangian_steering(&self) -> bool {
        self.lagrangian_steering
    }

    /// Wraps any [`zenpsy_api::PrepareReference`] metric using
    /// [`PsyLoopMetric`] and [`PsySteeringPolicy::Auto`].
    #[cfg(feature = "psy-loop")]
    pub fn from_psy<M>(metric: M) -> Self
    where
        M: zenpsy_api::PrepareReference + Send + 'static,
        M::Prepared: Send,
    {
        PsyLoopMetric::new(metric).into_external()
    }

    pub(crate) fn with<T>(&self, f: impl FnOnce(&mut dyn ExternalLoopMetric) -> T) -> T {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        f(guard.as_mut())
    }
}
