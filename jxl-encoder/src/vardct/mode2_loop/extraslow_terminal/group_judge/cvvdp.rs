// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::{LocalVeto, Region};
use crate::budget::{BudgetGuard, MemoryBudget};
use crate::error::{Error, Result};
use alloc::sync::Arc;
use cvvdp::display::DisplayPreset;
use cvvdp::incremental::{
    Checkpoint, FrameWorkspace, IncrementalRef, IncrementalState, LinearPlanes, Rect as CvRect,
};

pub(in crate::vardct::mode2_loop) fn active_display_preset() -> DisplayPreset {
    use crate::vardct::adaptive_rdo::policy::{DisplayTarget, OperatingPolicy};
    match OperatingPolicy::resolve_adaptive().metric.display {
        DisplayTarget::MacbookPro16 => DisplayPreset::MacbookPro16,
        DisplayTarget::Standard4k => DisplayPreset::Standard4k,
        DisplayTarget::StandardFhd => DisplayPreset::StandardFhd,
    }
}

fn metric_error(error: cvvdp::Error) -> Error {
    Error::InvalidInput(format!("CVVDP polish: {error}"))
}

fn view(region: Region<'_>) -> Result<LinearPlanes<'_>> {
    LinearPlanes::new(
        region.pixels,
        region.rect.width(),
        region.rect.height(),
        region.stride,
    )
    .map_err(metric_error)
}

fn prepare(source: &[f32], width: usize, height: usize) -> Result<IncrementalRef> {
    let n = width
        .checked_mul(height)
        .ok_or(Error::InvalidImageDimensions(width, height))?;
    let mut planes = [
        crate::budget::vec_with_capacity_fallible(true, n)?,
        crate::budget::vec_with_capacity_fallible(true, n)?,
        crate::budget::vec_with_capacity_fallible(true, n)?,
    ];
    for pixel in source.as_chunks::<3>().0 {
        for (plane, &sample) in planes.iter_mut().zip(pixel) {
            plane.push(sample);
        }
    }
    let image = LinearPlanes::new(planes.each_ref().map(Vec::as_slice), width, height, width)
        .map_err(metric_error)?;
    prepare_rgb(image)
}

fn prepare_rgb(image: LinearPlanes<'_>) -> Result<IncrementalRef> {
    IncrementalRef::from_preset(active_display_preset(), image).map_err(metric_error)
}

/// Compare the already-rendered frame shifts used for exchange calibration.
/// The reference and workspace are reused by all three probes.
pub(in crate::vardct::mode2_loop) struct FrameCvvdp {
    reference: IncrementalRef,
    workspace: FrameWorkspace,
    _memory: BudgetGuard,
}

impl FrameCvvdp {
    pub(in crate::vardct::mode2_loop) fn new(
        source: &[f32],
        width: usize,
        height: usize,
        budget: Option<&Arc<MemoryBudget>>,
    ) -> Result<Self> {
        let _memory = MemoryBudget::reserve_opt(budget, (width * height) as u64 * 128)?;
        Ok(Self {
            reference: prepare(source, width, height)?,
            workspace: FrameWorkspace::new(),
            _memory,
        })
    }

    pub(in crate::vardct::mode2_loop) fn loss(&mut self, image: Region<'_>) -> Result<f32> {
        self.workspace
            .compare(&self.reference, view(image)?)
            .map(|score| score.distortion as f32)
            .map_err(metric_error)
    }
}

/// Incremental CVVDP checkpoint using our own `cvvdp` crate. Patch updates convert
/// directly into the scale-0 DKL plane without keeping a duplicate full-window RGB copy.
pub(in crate::vardct::mode2_loop::extraslow_terminal) struct CvvdpVeto {
    reference: IncrementalRef,
    state: IncrementalState,
    checkpoint: Checkpoint,
    rate_weight: Option<f32>,
    examined: usize,
    rejected: usize,
}

impl CvvdpVeto {
    pub(in crate::vardct::mode2_loop::extraslow_terminal) fn new(
        source: &[f32],
        baseline: Region<'_>,
        rate_weight: Option<f32>,
    ) -> Result<Self> {
        let (width, height) = (baseline.rect.width(), baseline.rect.height());
        let reference = prepare(source, width, height)?;
        Self::with_reference(reference, baseline, rate_weight)
    }

    #[cfg(feature = "adaptive-rdo-polish")]
    pub(in crate::vardct::mode2_loop::extraslow_terminal) fn new_planar(
        source: Region<'_>,
        baseline: Region<'_>,
        rate_weight: Option<f32>,
    ) -> Result<Self> {
        Self::with_reference(prepare_rgb(view(source)?)?, baseline, rate_weight)
    }

    fn with_reference(
        reference: IncrementalRef,
        baseline: Region<'_>,
        rate_weight: Option<f32>,
    ) -> Result<Self> {
        let state = IncrementalState::new(&reference, view(baseline)?).map_err(metric_error)?;
        Ok(Self {
            reference,
            state,
            checkpoint: Checkpoint::default(),
            rate_weight,
            examined: 0,
            rejected: 0,
        })
    }

    fn patch(&mut self, patch: Region<'_>, checkpoint: bool) -> Result<f32> {
        let rect = patch.rect;
        let roi = CvRect::new(rect.x0, rect.y0, rect.x1, rect.y1);
        let pview = view(patch)?;
        let result = if checkpoint {
            self.state
                .update_patch_checkpointed(&self.reference, roi, pview, &mut self.checkpoint)
        } else {
            self.state.update_patch(&self.reference, roi, pview)
        };
        result
            .map(|score| score.distortion as f32)
            .map_err(metric_error)
    }
}

impl LocalVeto for CvvdpVeto {
    fn shortlist(&self) -> usize {
        2
    }

    fn accept(&mut self, patch: Region<'_>, bits: f32) -> Result<bool> {
        self.examined += 1;
        let before = self.state.score().distortion as f32;
        let after = self.patch(patch, true)?;
        let keep = match self.rate_weight {
            Some(weight) => after - before + weight * bits < 0.0,
            None => after <= before,
        };
        if !keep {
            self.state.rollback(&self.checkpoint);
            self.rejected += 1;
        }
        Ok(keep)
    }

    fn install(&mut self, patch: Region<'_>) -> Result<()> {
        self.patch(patch, false)?;
        Ok(())
    }

    fn trials(&self) -> (usize, usize) {
        (self.examined, self.rejected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vardct::mode2_loop::ssim2_checkpoint::Rect;

    #[test]
    fn rejected_cv_patch_restores_pixels_and_score() {
        let (width, height) = (45, 37);
        let n = width * height;
        let image = core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.25 + ((73 * i + 31 * c) % 337) as f32 / 700.0)
                .collect::<Vec<_>>()
        });
        let baseline = Region {
            pixels: image.each_ref().map(Vec::as_slice),
            stride: width,
            rect: Rect::full(width, height),
        };
        let mut interleaved = Vec::with_capacity(n * 3);
        for i in 0..n {
            interleaved.extend(image.each_ref().map(|p| p[i]));
        }
        let mut veto = CvvdpVeto::new(&interleaved, baseline, None).unwrap();
        let bits = veto.state.score().distortion.to_bits();
        let rect = Rect {
            x0: 32,
            y0: 29,
            x1: 45,
            y1: 37,
        };
        let bad = vec![1.0; rect.width() * rect.height()];
        let patch = Region {
            pixels: [&bad; 3],
            stride: rect.width(),
            rect,
        };
        for _ in 0..2 {
            assert!(!veto.accept(patch, 0.0).unwrap());
            assert_eq!(veto.state.score().distortion.to_bits(), bits);
        }
        veto.install(patch).unwrap();
        assert!(veto.state.score().distortion.to_bits() > bits);
        let start = rect.y0 * width + rect.x0;
        assert!(
            veto.accept(
                Region {
                    pixels: image.each_ref().map(|p| &p[start..]),
                    stride: width,
                    rect
                },
                0.0
            )
            .unwrap()
        );
        assert!((veto.state.score().distortion - f64::from_bits(bits)).abs() < 1e-9);
        assert_eq!(veto.trials(), (3, 2));
    }
}
