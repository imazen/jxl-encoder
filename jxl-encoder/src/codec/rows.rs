// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use alloc::string::ToString;
use zencodec::encode::{
    BufferedRowEncoder, BufferedRowError, EncodeDeclaration, EncodeOutput, EncodePlan,
    InputRetention, OutputTiming, RowEncoder,
};
use zencodec::output_patch::OutputFinish;
use zencodec::{SharedPulse, UnsupportedOperation};
use zenpixels::{ChannelOrder, PixelView, SampleType};

use super::common::{invalid_state, stop_error};
use super::job::JxlEncodeJob;
use super::{CodecFailure, codec_error, invalid, native_pixel_layout, unsupported};
use crate::{PixelLayout, Stop};

/// A declared row encoder buffering one full raster before emitting output.
pub struct JxlRowEncoder {
    inner: BufferedRowEncoder<JxlEncodeJob>,
    pulse: Option<SharedPulse>,
}

impl JxlEncodeJob {
    pub(super) fn row_plan(
        &self,
        declaration: &EncodeDeclaration,
    ) -> Result<EncodePlan, CodecFailure> {
        self.check_row_stop()?;
        declaration
            .validate_format()
            .map_err(|error| invalid(error.to_string()))?;
        declaration
            .validate_exact_depth()
            .map_err(|error| invalid(error.to_string()))?;
        if declaration.width == 0 || declaration.height == 0 {
            return Err(invalid("empty canvas".into()));
        }
        if !requires_repack(declaration) {
            native_pixel_layout(&declaration.pixel_format)?;
        }
        if let Some(limits) = self.limits {
            limits
                .check_dimensions(declaration.width, declaration.height)
                .map_err(codec_error)?;
        }
        let plan =
            EncodePlan::rows(OutputTiming::AT_FINISH).with_retention(InputRetention::FullFrame);
        plan.validate(declaration)
            .map_err(|error| invalid(error.to_string()))?;
        Ok(plan)
    }

    pub(super) fn start_rows(
        mut self,
        declaration: &EncodeDeclaration,
    ) -> Result<JxlRowEncoder, CodecFailure> {
        self.row_plan(declaration)?;
        let input = declaration.pixel_format.layout().bytes_per_pixel() as u64;
        let pixels = u64::from(declaration.width) * u64::from(declaration.height);
        let bytes = pixels
            .checked_mul(input)
            .ok_or_else(|| invalid("raster size overflows".into()))?;
        let mode = self.mode(pixels);
        let cap = self.memory_cap();
        let layout = if requires_repack(declaration) {
            // Both the retained RGBX and the packed RGB8 remain live at finish.
            self.retained_input_bytes = bytes;
            PixelLayout::Rgb8
        } else {
            native_pixel_layout(&declaration.pixel_format)?
        };
        let native_limits = self.native_limits();
        mode.request(declaration.width, declaration.height, layout)
            .with_limits(&native_limits)
            .resolve()
            .map_err(|error| error.map_error(super::JxlJobError::Native))?;
        let pulse = self.pulse.clone();
        let max = usize::try_from(cap).unwrap_or(usize::MAX);
        let inner =
            BufferedRowEncoder::with_max_bytes(self, declaration, max).map_err(row_error)?;
        Ok(JxlRowEncoder { inner, pulse })
    }

    fn check_row_stop(&self) -> Result<(), CodecFailure> {
        if let Some(pulse) = &self.pulse {
            pulse.check().map_err(stop_error)?;
        }
        Ok(())
    }
}

impl RowEncoder for JxlRowEncoder {
    type Error = CodecFailure;

    fn reject(op: UnsupportedOperation) -> Self::Error {
        unsupported(op)
    }

    fn plan(&self) -> &EncodePlan {
        self.inner.plan()
    }

    fn push_rows(&mut self, rows: PixelView<'_>) -> Result<(), Self::Error> {
        if let Some(pulse) = &self.pulse {
            pulse.check().map_err(stop_error)?;
        }
        self.inner.push_rows(rows).map_err(row_error)
    }

    fn finish_output(self) -> Result<OutputFinish<EncodeOutput>, Self::Error> {
        if let Some(pulse) = &self.pulse {
            pulse.check().map_err(stop_error)?;
        }
        if self.inner.rows_pushed() == 0 {
            return Err(invalid_state("finish: no rows were pushed".into()));
        }
        self.inner.finish_output().map_err(row_error)
    }
}

fn requires_repack(declaration: &EncodeDeclaration) -> bool {
    let layout = declaration.pixel_format.layout();
    layout.sample() == SampleType::U8
        && matches!(layout.order(), ChannelOrder::Rgbx | ChannelOrder::Bgrx)
}

fn row_error(error: BufferedRowError<CodecFailure>) -> CodecFailure {
    match error {
        BufferedRowError::Encoder(error) => error,
        BufferedRowError::Unsupported(op) => unsupported(op),
        BufferedRowError::BufferLimitExceeded { required, max } => {
            codec_error(zencodec::LimitExceeded::Memory {
                actual: required as u64,
                max: max as u64,
            })
        }
        BufferedRowError::Buffer(error) => error.map_error(super::JxlJobError::Buffer),
        _ => invalid(error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LosslessConfig, codec::JxlEncoderConfig};
    use zencodec::ResourceLimits;
    use zencodec::encode::{EncodeJob, EncoderConfig};
    use zencodec::errors::{ErrorCategory, LimitKind, ResourceError};
    use zenpixels::{ExactDepth, PixelFormat, SignalRange};

    #[test]
    fn declared_strips_match_the_still_job() {
        for desc in [
            PixelFormat::RGB8_SRGB,
            PixelFormat::RGBA8_SRGB,
            PixelFormat::BGRX8_SRGB,
        ] {
            let data: alloc::vec::Vec<u8> = (0..96).map(|n| (n * 13) as u8).collect();
            let config = JxlEncoderConfig::from(LosslessConfig::new().with_threads(1));
            let whole = PixelView::new(&data, 5, 4, 24, &desc).unwrap();
            let expected = config.clone().job().encode(whole).unwrap();
            let declaration = EncodeDeclaration::new(5, 4, desc.clone());
            let job = config.job();
            let plan = job.plan_encode(&declaration).unwrap();
            let mut rows = job.row_encoder(&declaration).unwrap();
            plan.validate_started(rows.plan()).unwrap();
            assert!(
                rows.push_rows(PixelView::new(&data, 4, 1, 24, &desc).unwrap())
                    .is_err()
            );
            for y in [0, 2] {
                rows.push_rows(PixelView::new(&data[y * 24..], 5, 2, 24, &desc).unwrap())
                    .unwrap();
            }
            assert!(
                rows.push_rows(PixelView::new(&data, 5, 1, 24, &desc).unwrap())
                    .is_err()
            );
            assert_eq!(rows.finish().unwrap().data(), expected.data());
        }
    }

    #[test]
    fn rejected_exact_depth_strip_does_not_advance_the_raster() {
        let format = PixelFormat::RGB8_SRGB;
        let claim = ExactDepth::new(SampleType::U8, SignalRange::Full, 1, 8).unwrap();
        let declaration = EncodeDeclaration::new(2, 1, format.clone()).with_exact_depth(claim);
        let config = JxlEncoderConfig::from(LosslessConfig::new());
        let mut rows = config.clone().job().row_encoder(&declaration).unwrap();
        let row = |data| PixelView::new(data, 2, 1, 6, &format).unwrap();
        assert!(rows.push_rows(row(&[0, 0, 0, 255, 254, 255])).is_err());
        rows.push_rows(row(&[0, 0, 0, 255, 255, 255])).unwrap();
        assert_eq!(
            rows.finish().unwrap().data(),
            config
                .job()
                .encode(row(&[0, 0, 0, 255, 255, 255]))
                .unwrap()
                .data()
        );
    }

    #[test]
    fn row_admission_counts_the_retained_rgbx_raster() {
        let format = PixelFormat::RGBX8_SRGB;
        let native = LosslessConfig::new().with_threads(1);
        let packed = native
            .encode_request(2, 2, PixelLayout::Rgb8)
            .resolve()
            .unwrap();
        let cap = packed.admission().estimated_peak_bytes() + 16;
        let config = JxlEncoderConfig::from(native);
        let decl = EncodeDeclaration::new(2, 2, format.clone());
        let start = |cap| {
            config
                .clone()
                .job()
                .with_limits(ResourceLimits::none().with_max_memory(cap))
                .row_encoder(&decl)
        };
        let error = start(cap - 1).err().unwrap();
        assert_eq!(
            error.error().category(),
            ErrorCategory::Resource(ResourceError::Limits(LimitKind::Memory))
        );
        let mut rows = start(cap).unwrap();
        rows.push_rows(PixelView::new(&[0; 16], 2, 2, 8, &format).unwrap())
            .unwrap();
        assert!(!rows.finish().unwrap().data().is_empty());
    }
}
