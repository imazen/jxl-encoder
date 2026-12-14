// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Transform pipeline: DCT dispatch and block-level transform + quantize.

use super::ac_group::{num_nonzero_8x8_except_dc, num_nonzero_except_llf};
use super::ac_strategy::{
    AcStrategyMap, RAW_STRATEGY_AFV0, RAW_STRATEGY_AFV1, RAW_STRATEGY_AFV2, RAW_STRATEGY_AFV3,
    RAW_STRATEGY_DCT2X2, RAW_STRATEGY_DCT4X4, RAW_STRATEGY_DCT4X8, RAW_STRATEGY_DCT8X4,
    RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT8X32, RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT16X16,
    RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X8, RAW_STRATEGY_DCT32X16, RAW_STRATEGY_DCT32X32,
    RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32, RAW_STRATEGY_DCT64X64, RAW_STRATEGY_DCT64X128,
    RAW_STRATEGY_DCT128X64, RAW_STRATEGY_DCT128X128, RAW_STRATEGY_IDENTITY,
};
use super::afv::{afv_transform_from_pixels, dc_from_afv};
use super::block_extract::extract_block_8x8;
use super::chroma_from_luma::{CflMap, ytob_ratio, ytox_ratio};
use super::common::*;
use super::dct::{
    dc_from_dct_4x4_full, dc_from_dct_4x8_full, dc_from_dct_8x4_full, dc_from_dct_8x16,
    dc_from_dct_8x32, dc_from_dct_16x8, dc_from_dct_16x16, dc_from_dct_16x32, dc_from_dct_32x8,
    dc_from_dct_32x16, dc_from_dct_32x32, dc_from_dct_32x32_lj, dc_from_dct_32x64,
    dc_from_dct_64x32, dc_from_dct_64x64, dc_from_dct_64x128, dc_from_dct_128x64,
    dc_from_dct_128x128, dct_4x4_full, dct_4x4_full_lj, dct_4x8_full, dct_4x8_full_lj,
    dct_8x4_full, dct_8x4_full_lj, dct_8x8, dct_8x16, dct_8x16_lj, dct_8x32, dct_8x32_lj, dct_16x8,
    dct_16x8_lj, dct_16x16, dct_16x16_lj, dct_16x32, dct_16x32_lj, dct_32x8, dct_32x8_lj,
    dct_32x16, dct_32x16_lj, dct_32x32, dct_32x32_lj, dct_32x64, dct_32x64_lj, dct_64x32,
    dct_64x32_lj, dct_64x64, dct_64x64_lj, dct_64x128, dct_64x128_lj, dct_128x64, dct_128x64_lj,
    dct_128x128, dct_128x128_lj, dct2x2_transform, identity_transform,
};
use super::encoder::VarDctEncoder;
use super::frame::DistanceParams;
use super::quantize::{adjust_quant_bias, adjust_quant_bias_lj};
use crate::budget::MemoryBudget;
use crate::debug_rect;
use crate::error::{Error, Result};
#[cfg(feature = "adaptive-rdo")]
use crate::vardct::adaptive_rdo::study_arm;
use alloc::sync::Arc;

/// Pre-allocated output buffers for `transform_and_quantize`.
///
#[cfg(feature = "std")]
pub(super) type DcLevels = [Vec<Vec<i32>>; 3];

/// Reuse across butteraugli iterations to avoid re-allocating Vec<Vec<>> arrays.
//
// Visibility: `pub` so the `__pre_quantized` test path can call
// `transform_and_quantize_for_test` and inspect/forward the
// produced data. The constructor (`new`) is `pub(crate)` because
// it takes a `pub(crate) MemoryBudget`; downstream callers obtain
// instances from `transform_and_quantize_for_test`.
pub struct TransformOutput {
    pub quant_dc: [Vec<Vec<i32>>; 3],
    pub quant_ac: [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    pub nzeros: [Vec<Vec<u8>>; 3],
    pub raw_nzeros: [Vec<Vec<u16>>; 3],
    /// Raw (pre-CfL, pre-quantization) float DC values from dc_from_dct_NxN.
    /// These are the correct per-8×8-block DC values that account for multi-block
    /// transform structure (e.g., for DCT16, these come from the 16×16 DCT's LLF
    /// via inverse reinterpreting DCT, NOT from simple 8×8 sub-block pixel averages).
    /// Layout: `[channel][by * xsize_blocks + bx]` in XYB channel order.
    pub float_dc: [Vec<f32>; 3],
    #[cfg(feature = "adaptive-rdo-polish")]
    pub(super) dc_polish: Option<super::mode2_loop::dc_spatial::source::AcCapture>,
    /// RAII budget reservation released when this `TransformOutput`
    /// drops. The base-encode `TransformOutput` and the perceptual
    /// loop's scratch `TransformOutput` (`perceptual_loop.rs`,
    /// `ssim2_loop.rs`, `zensim_loop.rs`) never overlap in real memory —
    /// the loop's is dropped before the base one is built — so reserving
    /// permanently double-counted ~149 MB at 12 MP against the budget.
    /// Holding the guard makes the budget high-water mark track real
    /// peak RSS. Same fix pattern as W44-AUDIT-2 in `epf.rs`.
    _budget_guard: crate::budget::BudgetGuard,
}

/// Sparse compact snapshot of `TransformOutput::quant_ac` (`[Vec<Vec<[i32; 64]>>; 3]`).
///
/// Since >90% of quantized AC coefficients are zero, storing only non-zero `(coeff_idx, val)`
/// pairs shrinks a 12 MP snapshot from ~146 MiB down to ~5–15 MiB and restores bit-for-bit
/// in-place without reallocating the destination arrays.
pub(crate) struct CompactQuantAc {
    ysize_blocks: usize,
    xsize_blocks: usize,
    counts: Vec<u8>,
    idxs: Vec<u8>,
    vals: Vec<i32>,
}

impl CompactQuantAc {
    pub(crate) fn from_quant_ac(qac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3]) -> Self {
        let ysize_blocks = qac[0].len();
        let xsize_blocks = qac[0].first().map_or(0, Vec::len);
        let total_blocks = 3 * ysize_blocks * xsize_blocks;
        let mut counts = Vec::with_capacity(total_blocks);
        let mut idxs = Vec::with_capacity(total_blocks * 4);
        let mut vals = Vec::with_capacity(total_blocks * 4);
        for plane in qac {
            for row in plane {
                for blk in row {
                    let mut cnt = 0u8;
                    for (k, &v) in blk.iter().enumerate() {
                        if v != 0 {
                            idxs.push(k as u8);
                            vals.push(v);
                            cnt += 1;
                        }
                    }
                    counts.push(cnt);
                }
            }
        }
        idxs.shrink_to_fit();
        vals.shrink_to_fit();
        Self {
            ysize_blocks,
            xsize_blocks,
            counts,
            idxs,
            vals,
        }
    }

    pub(crate) fn restore_into(&self, dst: &mut [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3]) {
        let mut cursor = 0usize;
        let mut bi = 0usize;
        for plane in dst.iter_mut() {
            for row in plane.iter_mut().take(self.ysize_blocks) {
                for blk in row.iter_mut().take(self.xsize_blocks) {
                    *blk = [0i32; DCT_BLOCK_SIZE];
                    let cnt = self.counts[bi] as usize;
                    bi += 1;
                    for _ in 0..cnt {
                        let k = self.idxs[cursor] as usize;
                        blk[k] = self.vals[cursor];
                        cursor += 1;
                    }
                }
            }
        }
    }
}

impl TransformOutput {
    /// An independently editable copy with its own memory reservation.
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    pub(super) fn copy_for_trial(&self, budget: Option<&Arc<MemoryBudget>>) -> Result<Self> {
        let (width, height) = (
            self.quant_dc[0].first().map_or(0, Vec::len),
            self.quant_dc[0].len(),
        );
        let mut trial = Self::new(width, height, budget)?;
        trial.quant_dc.clone_from(&self.quant_dc);
        trial.quant_ac.clone_from(&self.quant_ac);
        trial.nzeros.clone_from(&self.nzeros);
        trial.raw_nzeros.clone_from(&self.raw_nzeros);
        trial.float_dc.clone_from(&self.float_dc);
        Ok(trial)
    }

    /// Lightweight AC probe workspace omitting unused `float_dc` planes.
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    pub(crate) fn new_ac_probe(
        xsize_blocks: usize,
        ysize_blocks: usize,
        budget: Option<&Arc<MemoryBudget>>,
    ) -> Result<Self> {
        let n = xsize_blocks
            .checked_mul(ysize_blocks)
            .ok_or(Error::DimensionOverflow {
                width: xsize_blocks,
                height: ysize_blocks,
                channels: 3,
            })?;
        let bytes = (n as u64).saturating_mul(263 * 3);
        let _budget_guard = MemoryBudget::reserve_opt(budget, bytes)?;
        Ok(Self {
            quant_dc: core::array::from_fn(|_| vec![vec![0i32; xsize_blocks]; ysize_blocks]),
            quant_ac: core::array::from_fn(|_| {
                vec![vec![[0i32; DCT_BLOCK_SIZE]; xsize_blocks]; ysize_blocks]
            }),
            nzeros: core::array::from_fn(|_| vec![vec![0u8; xsize_blocks]; ysize_blocks]),
            raw_nzeros: core::array::from_fn(|_| vec![vec![0u16; xsize_blocks]; ysize_blocks]),
            float_dc: core::array::from_fn(|_| Vec::new()),
            #[cfg(feature = "adaptive-rdo-polish")]
            dc_polish: None,
            _budget_guard,
        })
    }

    pub(crate) fn new(
        xsize_blocks: usize,
        ysize_blocks: usize,
        budget: Option<&Arc<MemoryBudget>>,
    ) -> Result<Self> {
        let n = xsize_blocks
            .checked_mul(ysize_blocks)
            .ok_or(Error::DimensionOverflow {
                width: xsize_blocks,
                height: ysize_blocks,
                channels: 3,
            })?;
        // Bytes per channel:
        //   quant_dc:    n * sizeof(i32)              = 4n
        //   quant_ac:    n * 64 * sizeof(i32)         = 256n
        //   nzeros:      n * sizeof(u8)               = n
        //   raw_nzeros:  n * sizeof(u16)              = 2n
        //   float_dc:    n * sizeof(f32)              = 4n
        // Per channel: 267n; three channels: 801n.
        // (quant_dc widened i16 -> i32 for issue #18; +2n/channel.)
        let bytes = (n as u64).saturating_mul(267 * 3);
        // RAII reservation (not permanent): released on drop so the
        // perceptual loop's scratch copy doesn't double-count against
        // the budget after it is freed. See the `_budget_guard` field doc.
        let _budget_guard = MemoryBudget::reserve_opt(budget, bytes)?;
        Ok(Self {
            quant_dc: core::array::from_fn(|_| vec![vec![0i32; xsize_blocks]; ysize_blocks]),
            quant_ac: core::array::from_fn(|_| {
                vec![vec![[0i32; DCT_BLOCK_SIZE]; xsize_blocks]; ysize_blocks]
            }),
            nzeros: core::array::from_fn(|_| vec![vec![0u8; xsize_blocks]; ysize_blocks]),
            raw_nzeros: core::array::from_fn(|_| vec![vec![0u16; xsize_blocks]; ysize_blocks]),
            float_dc: core::array::from_fn(|_| vec![0.0f32; n]),
            #[cfg(feature = "adaptive-rdo-polish")]
            dc_polish: None,
            _budget_guard,
        })
    }
}

/// Source arithmetic shared by the frame writer, regional recode cache, and
/// the chroma fit. The Adaptive route uses reference arithmetic for full DCTs through the 128 class.
#[derive(Clone, Copy)]
pub(super) enum SourceDct {
    Native {
        libjxl_order: bool,
    },
    #[cfg(feature = "std")]
    Adaptive {
        #[cfg(feature = "adaptive-rdo")]
        clip_continuation: bool,
        fused_cfl: bool,
    },
}

impl SourceDct {
    #[cfg(feature = "std")]
    pub(super) const ADAPTIVE: Self = Self::Adaptive {
        #[cfg(feature = "adaptive-rdo")]
        clip_continuation: false,
        fused_cfl: false,
    };

    #[cfg(feature = "adaptive-rdo")]
    pub(super) fn continues_saturation(self) -> bool {
        matches!(
            self,
            Self::Adaptive {
                clip_continuation: true,
                ..
            }
        )
    }

    #[inline]
    pub(super) fn subtract_cfl(self, source: f32, luma: f32, factor: f32) -> f32 {
        #[cfg(feature = "std")]
        if matches!(
            self,
            Self::Adaptive {
                fused_cfl: true,
                ..
            }
        ) {
            return (-factor).mul_add(luma, source);
        }
        source - factor * luma
    }

    #[inline]
    pub(super) fn apply(
        self,
        plane: &[f32],
        stride: usize,
        bx: usize,
        by: usize,
        strategy: u8,
        output: &mut [f32],
    ) {
        match self {
            Self::Native { libjxl_order } => {
                VarDctEncoder::apply_dct(plane, stride, bx, by, strategy, output, libjxl_order);
            }
            #[cfg(feature = "std")]
            _ => VarDctEncoder::apply_dct(plane, stride, bx, by, strategy, output, false),
        }
    }
}

impl VarDctEncoder {
    #[inline]
    pub(super) fn source_dct(&self) -> SourceDct {
        #[cfg(feature = "std")]
        if self.adaptive_rdo {
            #[cfg(feature = "adaptive-rdo")]
            return SourceDct::Adaptive {
                clip_continuation: study_arm("IMAZEN_JXLRDO_ADAPTIVE_CLIP").as_deref()
                    == Some("source-v1".as_ref()),
                fused_cfl: study_arm("IMAZEN_JXLRDO_ADAPTIVE_CFL").as_deref()
                    == Some("source-v1".as_ref()),
            };
            #[cfg(not(feature = "adaptive-rdo"))]
            return SourceDct::ADAPTIVE;
        }
        SourceDct::Native {
            libjxl_order: self.profile.dct_pass_order_libjxl,
        }
    }
}

#[cfg(all(test, feature = "adaptive-rdo"))]
#[test]
fn source_cfl_keeps_the_fused_residual() {
    let exact = SourceDct::Adaptive {
        clip_continuation: false,
        fused_cfl: true,
    };
    let bit = 2.0f32.powi(-23);
    let (luma, factor) = (1.0 - bit, 1.0 + bit);
    assert_eq!(
        SourceDct::ADAPTIVE
            .subtract_cfl(1.0, luma, factor)
            .to_bits(),
        0
    );
    assert_eq!(
        exact.subtract_cfl(1.0, luma, factor).to_bits(),
        (bit * bit).to_bits()
    );
}

/// Exact source transforms for repeated quantizer candidates on one layout.
/// Cached rows use the encoder's native coefficient order. A fresh scratch
/// buffer still owns each candidate's destructive CfL and quantization work.
pub(super) struct FrameDctCache {
    planes: [Vec<f32>; 3],
    offsets: Vec<usize>,
    origin: (usize, usize),
    width: usize,
    _planes_budget: [crate::budget::BudgetGuard; 3],
    _offset_budget: crate::budget::BudgetGuard,
}

impl FrameDctCache {
    #[cfg(feature = "__internal_recon_hook")]
    pub(super) fn prepare(
        planes: [&[f32]; 3],
        stride: usize,
        blocks: (usize, usize),
        layout: &AcStrategyMap,
        dct: SourceDct,
        budget: Option<&Arc<MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        Self::prepare_region(planes, stride, (0, 0), blocks, layout, dct, budget, stop)
    }

    /// Cache a transform-closed region such as one AC group.
    #[cfg(feature = "__internal_recon_hook")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_region(
        planes: [&[f32]; 3],
        stride: usize,
        origin: (usize, usize),
        blocks: (usize, usize),
        layout: &AcStrategyMap,
        dct: SourceDct,
        budget: Option<&Arc<MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        let (width, height) = blocks;
        let block_count = width.checked_mul(height).ok_or(Error::DimensionOverflow {
            width,
            height,
            channels: 3,
        })?;
        let size = block_count
            .checked_mul(DCT_BLOCK_SIZE)
            .ok_or(Error::DimensionOverflow {
                width,
                height,
                channels: 3,
            })?;
        let (mut offsets, offset_budget) =
            crate::budget::try_alloc_vec::<usize>(budget, block_count)?;
        let (a, a_budget) = crate::budget::try_alloc_vec_f32_dirty(budget, size)?;
        let (b, b_budget) = crate::budget::try_alloc_vec_f32_dirty(budget, size)?;
        let (c, c_budget) = crate::budget::try_alloc_vec_f32_dirty(budget, size)?;
        let mut coefficients = [a, b, c];
        let mut offset = 0;
        let (x0, y0) = origin;
        for y in 0..height {
            crate::error::check_stop(stop)?;
            for x in 0..width {
                let (bx, by) = (x0 + x, y0 + y);
                if layout.is_first(bx, by) {
                    let count = layout.covered_blocks_x(bx, by)
                        * layout.covered_blocks_y(bx, by)
                        * DCT_BLOCK_SIZE;
                    offsets[y * width + x] = offset;
                    for (plane, output) in planes.iter().zip(&mut coefficients) {
                        dct.apply(
                            plane,
                            stride,
                            bx,
                            by,
                            layout.raw_strategy(bx, by),
                            &mut output[offset..offset + count],
                        );
                    }
                    offset += count;
                }
            }
        }
        debug_assert_eq!(offset, size);
        Ok(Self {
            planes: coefficients,
            offsets,
            origin,
            width,
            _planes_budget: [a_budget, b_budget, c_budget],
            _offset_budget: offset_budget,
        })
    }

    pub(super) fn copy_block(&self, channel: usize, bx: usize, by: usize, output: &mut [f32]) {
        let offset = self.offsets[(by - self.origin.1) * self.width + bx - self.origin.0];
        output.copy_from_slice(&self.planes[channel][offset..offset + output.len()]);
    }
}

/// Per-group transform results with locally-indexed output arrays.
///
/// Storage: flat `Box<[T]>` per channel per field — `width * height`
/// entries indexed as `[ly * width + lx]`. Single allocation per
/// channel-field instead of `(1 + height)` allocations as the prior
/// `Vec<Vec<T>>` shape required.
///
/// At 12 MP this drops per-group allocations from ~400 (one outer Vec
/// plus 32 inner Vecs × 5 fields × 3 channels) to 16 (one Box per field
/// per channel + one quant_adjustments Vec). Across 204 groups that's
/// ~80,000 → ~3,300 allocations per encode — a meaningful win on
/// allocator-sensitive platforms (Windows in particular).
///
/// Layout note: outer indexing stays per-channel, but the inner row
/// is now flat: `quant_dc[c][ly * width + lx]` instead of the prior
/// `quant_dc[c][ly][lx]`.
/// Visibility note (#76): `pub` (not `pub(crate)`) so the doc-hidden
/// `crate::__gpu` seam can re-export it for jxl-encoder-gpu's
/// `transform_blocks_into` consumers. The module path is crate-private;
/// the only external route is `__gpu::GroupTransformResult`.
pub struct GroupTransformResult {
    pub start_bx: usize,
    pub start_by: usize,
    pub width: usize,
    pub height: usize,
    pub quant_dc: [Box<[i32]>; 3],
    pub quant_ac: [Box<[[i32; DCT_BLOCK_SIZE]]>; 3],
    pub nzeros: [Box<[u8]>; 3],
    pub raw_nzeros: [Box<[u16]>; 3],
    pub float_dc: [Box<[f32]>; 3],
    /// Quant field adjustments: (global_index, new_value).
    pub quant_adjustments: Vec<(usize, u8)>,
}

impl GroupTransformResult {
    pub fn new(start_bx: usize, start_by: usize, width: usize, height: usize) -> Self {
        let n = width * height;
        Self {
            start_bx,
            start_by,
            width,
            height,
            quant_dc: core::array::from_fn(|_| vec![0i32; n].into_boxed_slice()),
            quant_ac: core::array::from_fn(|_| vec![[0i32; DCT_BLOCK_SIZE]; n].into_boxed_slice()),
            nzeros: core::array::from_fn(|_| vec![0u8; n].into_boxed_slice()),
            raw_nzeros: core::array::from_fn(|_| vec![0u16; n].into_boxed_slice()),
            float_dc: core::array::from_fn(|_| vec![0.0f32; n].into_boxed_slice()),
            quant_adjustments: Vec::new(),
        }
    }

    /// Copy this group's results into the global TransformOutput.
    pub fn scatter_into(self, out: &mut TransformOutput, xsize_blocks: usize) {
        let width = self.width;
        for c in 0..3 {
            let write_float_dc = !out.float_dc[c].is_empty();
            for ly in 0..self.height {
                let gy = self.start_by + ly;
                let row_off = ly * width;
                for lx in 0..width {
                    let gx = self.start_bx + lx;
                    let i = row_off + lx;
                    out.quant_dc[c][gy][gx] = self.quant_dc[c][i];
                    out.quant_ac[c][gy][gx] = self.quant_ac[c][i];
                    out.nzeros[c][gy][gx] = self.nzeros[c][i];
                    out.raw_nzeros[c][gy][gx] = self.raw_nzeros[c][i];
                    if write_float_dc {
                        out.float_dc[c][gy * xsize_blocks + gx] = self.float_dc[c][i];
                    }
                }
            }
        }
    }
}

impl VarDctEncoder {
    /// Apply DCT to a single channel at block position (bx, by).
    ///
    /// The `channel_data` must be padded to block boundaries (stride = padded_width).
    /// No bounds checking is performed - caller must ensure data is properly padded.
    ///
    /// `dct_order_libjxl` (W45-RECON part 15): when `true`, multi-pass
    /// transforms run the `*_lj` wrappers that reproduce libjxl
    /// `ComputeScaledDCT`'s storage-row-first `DCT1D<ROWS, COLS>` pass
    /// order. The kernels' default order (storage-column first) is
    /// mathematically identical but differs at ~1 ulp per coefficient.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_dct(
        channel_data: &[f32],
        stride: usize, // padded_width (row stride)
        bx: usize,
        by: usize,
        raw_strategy: u8,
        output: &mut [f32],
        dct_order_libjxl: bool,
    ) {
        use super::common::{as_array_mut, uninit_buf};

        match raw_strategy {
            0 => {
                let mut block = uninit_buf::<64>();
                extract_block_8x8(channel_data, stride, bx, by, &mut block);
                dct_8x8(&block, as_array_mut(output, 0));
            }
            RAW_STRATEGY_DCT16X8 => {
                let mut block = uninit_buf::<128>();
                let x0 = bx * BLOCK_DIM;
                for dy in 0..16 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 8..dy * 8 + 8].copy_from_slice(&channel_data[src..src + 8]);
                }
                if dct_order_libjxl {
                    dct_16x8_lj(&block, as_array_mut(output, 0));
                } else {
                    dct_16x8(&block, as_array_mut(output, 0));
                }
            }
            RAW_STRATEGY_DCT8X16 => {
                let mut block = uninit_buf::<128>();
                let x0 = bx * BLOCK_DIM;
                for dy in 0..8 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 16..dy * 16 + 16].copy_from_slice(&channel_data[src..src + 16]);
                }
                if dct_order_libjxl {
                    dct_8x16_lj(&block, as_array_mut(output, 0));
                } else {
                    dct_8x16(&block, as_array_mut(output, 0));
                }
            }
            RAW_STRATEGY_DCT16X16 => {
                let mut block = uninit_buf::<256>();
                let x0 = bx * BLOCK_DIM;
                for dy in 0..16 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 16..dy * 16 + 16].copy_from_slice(&channel_data[src..src + 16]);
                }
                if dct_order_libjxl {
                    dct_16x16_lj(&block, as_array_mut(output, 0));
                } else {
                    dct_16x16(&block, as_array_mut(output, 0));
                }
            }
            RAW_STRATEGY_DCT32X32 => {
                let mut block = uninit_buf::<1024>();
                let x0 = bx * BLOCK_DIM;
                for dy in 0..32 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 32..dy * 32 + 32].copy_from_slice(&channel_data[src..src + 32]);
                }
                if dct_order_libjxl {
                    dct_32x32_lj(&block, as_array_mut(output, 0));
                } else {
                    dct_32x32(&block, as_array_mut(output, 0));
                }
            }
            RAW_STRATEGY_DCT4X8 => {
                let mut block = uninit_buf::<64>();
                extract_block_8x8(channel_data, stride, bx, by, &mut block);
                if dct_order_libjxl {
                    dct_4x8_full_lj(&block, as_array_mut(output, 0));
                } else {
                    dct_4x8_full(&block, as_array_mut(output, 0));
                }
            }
            RAW_STRATEGY_DCT8X4 => {
                let mut block = uninit_buf::<64>();
                extract_block_8x8(channel_data, stride, bx, by, &mut block);
                if dct_order_libjxl {
                    dct_8x4_full_lj(&block, as_array_mut(output, 0));
                } else {
                    dct_8x4_full(&block, as_array_mut(output, 0));
                }
            }
            RAW_STRATEGY_DCT4X4 => {
                let mut block = uninit_buf::<64>();
                extract_block_8x8(channel_data, stride, bx, by, &mut block);
                if dct_order_libjxl {
                    dct_4x4_full_lj(&block, as_array_mut(output, 0));
                } else {
                    dct_4x4_full(&block, as_array_mut(output, 0));
                }
            }
            RAW_STRATEGY_IDENTITY => {
                let mut input = uninit_buf::<64>();
                extract_block_8x8(channel_data, stride, bx, by, &mut input);
                identity_transform(&input, as_array_mut(output, 0));
            }
            RAW_STRATEGY_DCT2X2 => {
                let mut input = uninit_buf::<64>();
                extract_block_8x8(channel_data, stride, bx, by, &mut input);
                dct2x2_transform(&input, as_array_mut(output, 0));
            }
            RAW_STRATEGY_DCT32X16 => {
                let mut block = uninit_buf::<512>();
                let x0 = bx * BLOCK_DIM;
                for dy in 0..32 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 16..dy * 16 + 16].copy_from_slice(&channel_data[src..src + 16]);
                }
                if dct_order_libjxl {
                    dct_32x16_lj(&block, as_array_mut(output, 0));
                } else {
                    dct_32x16(&block, as_array_mut(output, 0));
                }
            }
            RAW_STRATEGY_DCT16X32 => {
                let mut block = uninit_buf::<512>();
                let x0 = bx * BLOCK_DIM;
                for dy in 0..16 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 32..dy * 32 + 32].copy_from_slice(&channel_data[src..src + 32]);
                }
                if dct_order_libjxl {
                    dct_16x32_lj(&block, as_array_mut(output, 0));
                } else {
                    dct_16x32(&block, as_array_mut(output, 0));
                }
            }
            RAW_STRATEGY_DCT32X8 => {
                let mut block = uninit_buf::<256>();
                let x0 = bx * BLOCK_DIM;
                for dy in 0..32 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 8..dy * 8 + 8].copy_from_slice(&channel_data[src..src + 8]);
                }
                if dct_order_libjxl {
                    dct_32x8_lj(&block, as_array_mut(output, 0));
                } else {
                    dct_32x8(&block, as_array_mut(output, 0));
                }
            }
            RAW_STRATEGY_DCT8X32 => {
                let mut block = uninit_buf::<256>();
                let x0 = bx * BLOCK_DIM;
                for dy in 0..8 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 32..dy * 32 + 32].copy_from_slice(&channel_data[src..src + 32]);
                }
                if dct_order_libjxl {
                    dct_8x32_lj(&block, as_array_mut(output, 0));
                } else {
                    dct_8x32(&block, as_array_mut(output, 0));
                }
            }
            RAW_STRATEGY_DCT64X64 => {
                let mut block = uninit_buf::<4096>();
                let x0 = bx * BLOCK_DIM;
                for dy in 0..64 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 64..dy * 64 + 64].copy_from_slice(&channel_data[src..src + 64]);
                }
                if dct_order_libjxl {
                    dct_64x64_lj(&block, &mut output[..4096]);
                } else {
                    dct_64x64(&block, &mut output[..4096]);
                }
            }
            RAW_STRATEGY_DCT64X32 => {
                let mut block = uninit_buf::<2048>();
                let x0 = bx * BLOCK_DIM;
                for dy in 0..64 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 32..dy * 32 + 32].copy_from_slice(&channel_data[src..src + 32]);
                }
                if dct_order_libjxl {
                    dct_64x32_lj(&block, &mut output[..2048]);
                } else {
                    dct_64x32(&block, &mut output[..2048]);
                }
            }
            RAW_STRATEGY_DCT32X64 => {
                let mut block = uninit_buf::<2048>();
                let x0 = bx * BLOCK_DIM;
                for dy in 0..32 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 64..dy * 64 + 64].copy_from_slice(&channel_data[src..src + 64]);
                }
                if dct_order_libjxl {
                    dct_32x64_lj(&block, &mut output[..2048]);
                } else {
                    dct_32x64(&block, &mut output[..2048]);
                }
            }
            RAW_STRATEGY_DCT128X128 => {
                let mut block = vec![0.0f32; 16384];
                let x0 = bx * BLOCK_DIM;
                for dy in 0..128 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 128..dy * 128 + 128].copy_from_slice(&channel_data[src..src + 128]);
                }
                if dct_order_libjxl {
                    dct_128x128_lj(&block, &mut output[..16384]);
                } else {
                    dct_128x128(&block, &mut output[..16384]);
                }
            }
            RAW_STRATEGY_DCT128X64 => {
                let mut block = vec![0.0f32; 8192];
                let x0 = bx * BLOCK_DIM;
                for dy in 0..128 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 64..dy * 64 + 64].copy_from_slice(&channel_data[src..src + 64]);
                }
                if dct_order_libjxl {
                    dct_128x64_lj(&block, &mut output[..8192]);
                } else {
                    dct_128x64(&block, &mut output[..8192]);
                }
            }
            RAW_STRATEGY_DCT64X128 => {
                let mut block = vec![0.0f32; 8192];
                let x0 = bx * BLOCK_DIM;
                for dy in 0..64 {
                    let src = (by * BLOCK_DIM + dy) * stride + x0;
                    block[dy * 128..dy * 128 + 128].copy_from_slice(&channel_data[src..src + 128]);
                }
                if dct_order_libjxl {
                    dct_64x128_lj(&block, &mut output[..8192]);
                } else {
                    dct_64x128(&block, &mut output[..8192]);
                }
            }
            RAW_STRATEGY_AFV0 | RAW_STRATEGY_AFV1 | RAW_STRATEGY_AFV2 | RAW_STRATEGY_AFV3 => {
                let mut pixels = uninit_buf::<64>();
                extract_block_8x8(channel_data, stride, bx, by, &mut pixels);
                let afv_kind = (raw_strategy - RAW_STRATEGY_AFV0) as usize;
                afv_transform_from_pixels(&pixels, afv_kind, as_array_mut(output, 0));
            }
            _ => unreachable!(),
        }
    }

    /// Process a RANGE of blocks, writing to a `GroupTransformResult` with local coordinates.
    ///
    /// This is the same algorithm as `transform_and_quantize_into` but operates on a
    /// sub-rectangle `[start_by..end_by, start_bx..end_bx]` and writes results into
    /// locally-indexed arrays in `result`. The `quant_field` is read-only; any quant
    /// adjustments are recorded in `result.quant_adjustments` for later application.
    ///
    /// Visibility note (#76): `pub` so `__pre_quantized` /
    /// [`crate::__gpu`] consumers (jxl-encoder-gpu) can drive the
    /// block-transform loop directly on a [`GroupTransformResult`];
    /// reachable externally only through those doc-hidden seams.
    #[allow(clippy::too_many_arguments)]
    pub fn transform_blocks_into(
        &self,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        params: &DistanceParams,
        quant_field: &[u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        start_by: usize,
        end_by: usize,
        start_bx: usize,
        end_bx: usize,
        result: &mut GroupTransformResult,
    ) {
        self.transform_blocks_into_with_rdoq(
            xyb_x,
            xyb_y,
            xyb_b,
            padded_width,
            xsize_blocks,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            start_by,
            end_by,
            start_bx,
            end_bx,
            None,
            result,
            None,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn transform_blocks_into_with_rdoq(
        &self,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        params: &DistanceParams,
        quant_field: &[u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        start_by: usize,
        end_by: usize,
        start_bx: usize,
        end_bx: usize,
        ac_rdoq: Option<super::tuning_policy::AcRdoqConfig>,
        result: &mut GroupTransformResult,
        cache: Option<&FrameDctCache>,
        initial_luma_bands: Option<&super::ac_trellis::luma_band::Plan>,
    ) {
        let yoff = start_by;
        let xoff = start_bx;
        let width = result.width;

        let quant_dc = &mut result.quant_dc;
        let quant_ac = &mut result.quant_ac;
        let nzeros = &mut result.nzeros;
        let raw_nzeros = &mut result.raw_nzeros;
        let float_dc = &mut result.float_dc;

        let channels = [xyb_x, xyb_y, xyb_b];

        // Hoist constant computations out of the block loop
        // W45-RECON part 14: libjxl enc_cache.cc computes the qm
        // multipliers with `std::pow` — under strict parity use exact
        // integer-exponent powers (1.25^k is exactly representable for
        // the small exponents x/b_qm_scale-2 can take); the
        // `FastPowf` polynomial approximation is ~3e-5 off and flips
        // rounding-boundary coefficients.
        let strict_qm_hoist = self.profile.quant_weights_libjxl;
        // W45-RECON part 15: libjxl `ComputeScaledDCT` storage-row-first
        // pass order (see `dct/*_lj` wrappers).
        let strict_dct_order = self.profile.dct_pass_order_libjxl;
        let source_dct = self.source_dct();
        #[cfg(feature = "adaptive-rdo")]
        let mut clip = super::adaptive_rdo::clip_continuation::ClipScratch::default();
        #[cfg(feature = "adaptive-rdo")]
        let allow_clip_continuation = !self.adaptive_rdo
            || super::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive()
                .budgets
                .clip_continuation;
        let x_qm_mul = if strict_qm_hoist {
            1.25f32.powi(params.x_qm_scale as i32 - 2)
        } else {
            jxl_simd::fast_powf(1.25, params.x_qm_scale as f32 - 2.0)
        };
        let b_qm_mul = if strict_qm_hoist {
            1.25f32.powi(params.b_qm_scale as i32 - 2)
        } else {
            jxl_simd::fast_powf(1.25, params.b_qm_scale as f32 - 2.0)
        };

        // Pre-allocate scratch buffers for DCT coefficients (max DCT128x128 = 16384)
        const MAX_BLOCK_SIZE: usize = 16384;
        let mut dct_scratch: [Vec<f32>; 3] =
            core::array::from_fn(|_| jxl_simd::vec_f32_dirty(MAX_BLOCK_SIZE));

        // Pre-compute zigzag orders for error diffusion (avoids per-block Vec allocation).
        use super::coeff_order::natural_coeff_order;
        let zigzag_cache: Vec<(usize, usize, Vec<u32>)> = if self.error_diffusion {
            [
                (1, 1),
                (2, 1),
                (2, 2),
                (4, 1),
                (4, 2),
                (4, 4),
                (8, 4),
                (8, 8),
                (16, 8),
                (16, 16),
            ]
            .iter()
            .map(|&(cx, cy)| (cx, cy, natural_coeff_order(cx, cy)))
            .collect()
        } else {
            Vec::new()
        };
        // Scratch buffer for error diffusion corrected coefficients (reused per block)
        let mut error_scratch = if self.error_diffusion {
            vec![0.0f32; MAX_BLOCK_SIZE]
        } else {
            Vec::new()
        };

        // Scratch buffer for large-block SIMD quantization flat output (reused per block)
        let mut quant_flat_scratch = vec![0i32; MAX_BLOCK_SIZE];
        let mut rdoq_nz_scratch: Vec<(u16, f32, i32)> = if ac_rdoq.is_some() {
            Vec::with_capacity(64)
        } else {
            Vec::new()
        };
        // Scratch buffers for multi-block nzeros counting (reused per block)
        let mut nz_full_block_scratch = vec![0i32; MAX_BLOCK_SIZE];
        // Max flat_nz size: for DCT128x128, covered = 16×16, flat_len = 15*width+16
        let mut nz_flat_scratch = vec![0u8; 15 * width + 16];

        // Env-dump probes are per-process constants for the duration of an
        // encode; reading them per block paid ~45M Ir of getenv at 1 MP.
        #[cfg(feature = "std")]
        let qac_dump_path = std::env::var_os("JXL_QAC_DUMP");
        #[cfg(feature = "std")]
        let coeff_in_dump_enabled = std::env::var_os("JXL_COEFF_IN_DUMP").is_some();

        for by in start_by..end_by {
            for bx in start_bx..end_bx {
                // Skip non-first blocks of multi-block transforms
                if !ac_strategy.is_first(bx, by) {
                    continue;
                }

                let raw_strategy = ac_strategy.raw_strategy(bx, by);
                #[cfg(feature = "debug-dc")]
                eprintln!(
                    "Block (by={}, bx={}): raw_strategy={}",
                    by, bx, raw_strategy
                );
                let covered_x = ac_strategy.covered_blocks_x(bx, by);
                let covered_y = ac_strategy.covered_blocks_y(bx, by);
                let covered_blocks = covered_x * covered_y;
                let size = covered_blocks * DCT_BLOCK_SIZE;

                // CfL factors for this tile
                let tx = bx / TILE_DIM_IN_BLOCKS;
                let ty_cfl = by / TILE_DIM_IN_BLOCKS;
                let x_factor = ytox_ratio(cfl_map.ytox_at(tx, ty_cfl));
                let b_factor = ytob_ratio(cfl_map.ytob_at(tx, ty_cfl));

                // Coefficient layout: after C++ swap(cx,cy) so cx >= cy,
                // stride = cx * 8. Both DCT16X8 and DCT8X16 produce 8×16 layout.
                let (cx, cy) = if covered_y > covered_x {
                    (covered_y, covered_x)
                } else {
                    (covered_x, covered_y)
                };
                let block_width = cx * BLOCK_DIM;
                let block_height = cy * BLOCK_DIM;

                // No fill needed — apply_dct writes all output positions
                // Alias for readability — dct_coeffs[c] is dct_scratch[c][..size]
                let dct_coeffs = &mut dct_scratch;

                #[cfg(feature = "adaptive-rdo")]
                let clip_block = super::adaptive_rdo::clip_continuation::Block {
                    origin: (bx, by),
                    raw: raw_strategy,
                    quant: quant_field[by * xsize_blocks + bx],
                    params,
                };
                #[cfg(feature = "adaptive-rdo")]
                let continued = allow_clip_continuation
                    && source_dct.continues_saturation()
                    && clip.prepare(&clip_block, channels[1], padded_width);

                // ── Step 1: DCT Y channel ──────────────────────────────────
                #[cfg(feature = "adaptive-rdo")]
                if continued {
                    clip.apply(&clip_block, channels[1], padded_width, &mut dct_coeffs[1]);
                }
                #[cfg(feature = "adaptive-rdo")]
                let y_ready = continued;
                #[cfg(not(feature = "adaptive-rdo"))]
                let y_ready = false;
                if let Some(cache) = cache.filter(|_| !y_ready) {
                    cache.copy_block(1, bx, by, &mut dct_coeffs[1][..size]);
                } else if !y_ready {
                    source_dct.apply(
                        channels[1],
                        padded_width,
                        bx,
                        by,
                        raw_strategy,
                        &mut dct_coeffs[1],
                    );
                }

                // ── Step 2: Extract Y DC (before roundtrip quantization) ───
                // Inlined instead of using extract_dc to avoid borrow conflict.
                // W44-AUDIT-8 Phase 5: multiply inv_factor by
                // `dc_mul = 1 << extra_dc_precision` (= 1 at e>=8, 2 at e<=7)
                // to match libjxl's `nl_dc` gate (enc_modular.cc:1580
                // `mul = 1 << extra_dc_precision`). Symmetric with
                // `reconstruct.rs` so encoder-side buttloop dequant cancels.
                {
                    let dc_mul = (1u32 << params.extra_dc_precision) as f32;
                    let inv_factor = params.inv_dc_quant[1] * params.scale_dc * dc_mul;
                    match raw_strategy {
                        0 => {
                            #[cfg(feature = "debug-dc")]
                            eprintln!(
                                "DCT8 Y DC: dct[0]={:.6}, inv_factor={:.4}, scale_dc={:.6}, quant_dc={}",
                                dct_coeffs[1][0],
                                inv_factor,
                                params.scale_dc,
                                (dct_coeffs[1][0] * inv_factor).round() as i32
                            );
                            float_dc[1][(by - yoff) * width + (bx - xoff)] = dct_coeffs[1][0];
                            quant_dc[1][(by - yoff) * width + (bx - xoff)] =
                                (dct_coeffs[1][0] * inv_factor).round() as i32;
                        }
                        RAW_STRATEGY_DCT16X8 => {
                            let dcs = dc_from_dct_16x8(as_array_ref::<128>(&dct_coeffs[1], 0));
                            for iy in 0..2 {
                                float_dc[1][(by - yoff + iy) * width + (bx - xoff)] = dcs[iy];
                                quant_dc[1][(by - yoff + iy) * width + (bx - xoff)] =
                                    (dcs[iy] * inv_factor).round() as i32;
                            }
                        }
                        RAW_STRATEGY_DCT8X16 => {
                            let dcs = dc_from_dct_8x16(as_array_ref::<128>(&dct_coeffs[1], 0));
                            for ix in 0..2 {
                                float_dc[1][(by - yoff) * width + (bx - xoff + ix)] = dcs[ix];
                                quant_dc[1][(by - yoff) * width + (bx - xoff + ix)] =
                                    (dcs[ix] * inv_factor).round() as i32;
                            }
                        }
                        RAW_STRATEGY_DCT16X16 => {
                            let dcs = dc_from_dct_16x16(as_array_ref::<256>(&dct_coeffs[1], 0));
                            #[cfg(feature = "debug-dc")]
                            eprintln!(
                                "DCT16x16 block (by={}, bx={}): dcs=[{:.4}, {:.4}, {:.4}, {:.4}], LLF=[{:.6}, {:.6}, {:.6}, {:.6}]",
                                by,
                                bx,
                                dcs[0],
                                dcs[1],
                                dcs[2],
                                dcs[3],
                                dct_coeffs[1][0],
                                dct_coeffs[1][1],
                                dct_coeffs[1][16],
                                dct_coeffs[1][17]
                            );
                            for iy in 0..2 {
                                for ix in 0..2 {
                                    float_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 2 + ix];
                                    let qdc = (dcs[iy * 2 + ix] * inv_factor).round() as i32;
                                    #[cfg(feature = "debug-dc")]
                                    eprintln!(
                                        "  quant_dc[1][{}][{}] = {} (raw dc={:.4}, inv_factor={:.4})",
                                        by + iy,
                                        bx + ix,
                                        qdc,
                                        dcs[iy * 2 + ix],
                                        inv_factor
                                    );
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] = qdc;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT32X32 => {
                            // W45-RECON part 20: strict parity uses the
                            // libjxl SIMD-lane-order `ReinterpretingIDCT`
                            // port (dct_pass_order_libjxl).
                            let dcs = if strict_dct_order {
                                dc_from_dct_32x32_lj(as_array_ref::<1024>(&dct_coeffs[1], 0))
                            } else {
                                dc_from_dct_32x32(as_array_ref::<1024>(&dct_coeffs[1], 0))
                            };
                            #[cfg(feature = "debug-dc")]
                            eprintln!(
                                "DCT32x32 block (by={}, bx={}): dcs[0..4]=[{:.4}, {:.4}, {:.4}, {:.4}], LLF=[{:.6}, {:.6}, {:.6}, {:.6}]",
                                by,
                                bx,
                                dcs[0],
                                dcs[1],
                                dcs[2],
                                dcs[3],
                                dct_coeffs[1][0],
                                dct_coeffs[1][1],
                                dct_coeffs[1][32],
                                dct_coeffs[1][33]
                            );
                            // dcs = 16 DC values in row-major 4x4
                            for iy in 0..4 {
                                for ix in 0..4 {
                                    float_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 4 + ix];
                                    let qdc = (dcs[iy * 4 + ix] * inv_factor).round() as i32;
                                    #[cfg(feature = "debug-dc")]
                                    eprintln!(
                                        "  quant_dc[1][{}][{}] = {} (raw dc={:.4})",
                                        by + iy,
                                        bx + ix,
                                        qdc,
                                        dcs[iy * 4 + ix]
                                    );
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] = qdc;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT32X16 => {
                            // DCT32X16: 4 block rows × 2 block cols, returns 8 DC values in 4×2 order
                            let dcs = dc_from_dct_32x16(as_array_ref::<512>(&dct_coeffs[1], 0));
                            for iy in 0..4 {
                                for ix in 0..2 {
                                    float_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 2 + ix];
                                    let qdc = (dcs[iy * 2 + ix] * inv_factor).round() as i32;
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] = qdc;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT16X32 => {
                            // DCT16X32: 2×4 blocks, returns 8 DC values in row-major 2x4
                            let dcs = dc_from_dct_16x32(as_array_ref::<512>(&dct_coeffs[1], 0));
                            for iy in 0..2 {
                                for ix in 0..4 {
                                    float_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 4 + ix];
                                    let qdc = (dcs[iy * 4 + ix] * inv_factor).round() as i32;
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] = qdc;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT32X8 => {
                            // DCT32X8: 4 block rows × 1 block col, returns 4 DC values
                            let dcs = dc_from_dct_32x8(as_array_ref::<256>(&dct_coeffs[1], 0));
                            for iy in 0..4 {
                                float_dc[1][(by - yoff + iy) * width + (bx - xoff)] = dcs[iy];
                                let qdc = (dcs[iy] * inv_factor).round() as i32;
                                quant_dc[1][(by - yoff + iy) * width + (bx - xoff)] = qdc;
                            }
                        }
                        RAW_STRATEGY_DCT8X32 => {
                            // DCT8X32: 1 block row × 4 block cols, returns 4 DC values
                            let dcs = dc_from_dct_8x32(as_array_ref::<256>(&dct_coeffs[1], 0));
                            for ix in 0..4 {
                                float_dc[1][(by - yoff) * width + (bx - xoff + ix)] = dcs[ix];
                                let qdc = (dcs[ix] * inv_factor).round() as i32;
                                quant_dc[1][(by - yoff) * width + (bx - xoff + ix)] = qdc;
                            }
                        }
                        RAW_STRATEGY_DCT64X64 => {
                            // DCT64X64: 8×8 blocks, returns 64 DC values in row-major 8x8
                            let dcs = dc_from_dct_64x64(&dct_coeffs[1]);
                            #[cfg(feature = "debug-dc")]
                            eprintln!(
                                "DCT64x64 block (by={}, bx={}): dcs[0..8]={:?} inv_factor={:.6}",
                                by,
                                bx,
                                &dcs[..8],
                                inv_factor
                            );
                            for iy in 0..8 {
                                for ix in 0..8 {
                                    float_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 8 + ix];
                                    let qdc = (dcs[iy * 8 + ix] * inv_factor).round() as i32;
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] = qdc;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT64X32 => {
                            // DCT64X32: 8 block rows × 4 block cols, returns 32 DC values in 8×4 order
                            let dcs = dc_from_dct_64x32(&dct_coeffs[1]);
                            for iy in 0..8 {
                                for ix in 0..4 {
                                    float_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 4 + ix];
                                    let qdc = (dcs[iy * 4 + ix] * inv_factor).round() as i32;
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] = qdc;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT32X64 => {
                            // DCT32X64: 4×8 blocks, returns 32 DC values in row-major 4x8
                            let dcs = dc_from_dct_32x64(&dct_coeffs[1]);
                            for iy in 0..4 {
                                for ix in 0..8 {
                                    float_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 8 + ix];
                                    let qdc = (dcs[iy * 8 + ix] * inv_factor).round() as i32;
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] = qdc;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT128X128 => {
                            let dcs = dc_from_dct_128x128(&dct_coeffs[1]);
                            for iy in 0..16 {
                                for ix in 0..16 {
                                    float_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 16 + ix];
                                    let qdc = (dcs[iy * 16 + ix] * inv_factor).round() as i32;
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] = qdc;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT128X64 => {
                            let dcs = dc_from_dct_128x64(&dct_coeffs[1]);
                            for iy in 0..16 {
                                for ix in 0..8 {
                                    float_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 8 + ix];
                                    let qdc = (dcs[iy * 8 + ix] * inv_factor).round() as i32;
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] = qdc;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT64X128 => {
                            let dcs = dc_from_dct_64x128(&dct_coeffs[1]);
                            for iy in 0..8 {
                                for ix in 0..16 {
                                    float_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 16 + ix];
                                    let qdc = (dcs[iy * 16 + ix] * inv_factor).round() as i32;
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff + ix)] = qdc;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT4X8 => {
                            let dc = dc_from_dct_4x8_full(as_array_ref::<64>(&dct_coeffs[1], 0));
                            float_dc[1][(by - yoff) * width + (bx - xoff)] = dc;
                            quant_dc[1][(by - yoff) * width + (bx - xoff)] =
                                (dc * inv_factor).round() as i32;
                        }
                        RAW_STRATEGY_DCT8X4 => {
                            let dc = dc_from_dct_8x4_full(as_array_ref::<64>(&dct_coeffs[1], 0));
                            float_dc[1][(by - yoff) * width + (bx - xoff)] = dc;
                            quant_dc[1][(by - yoff) * width + (bx - xoff)] =
                                (dc * inv_factor).round() as i32;
                        }
                        RAW_STRATEGY_DCT4X4 => {
                            let dc = dc_from_dct_4x4_full(as_array_ref::<64>(&dct_coeffs[1], 0));
                            float_dc[1][(by - yoff) * width + (bx - xoff)] = dc;
                            quant_dc[1][(by - yoff) * width + (bx - xoff)] =
                                (dc * inv_factor).round() as i32;
                        }
                        RAW_STRATEGY_AFV0 | RAW_STRATEGY_AFV1 | RAW_STRATEGY_AFV2
                        | RAW_STRATEGY_AFV3 => {
                            let dc = dc_from_afv(as_array_ref::<64>(&dct_coeffs[1], 0));
                            float_dc[1][(by - yoff) * width + (bx - xoff)] = dc;
                            quant_dc[1][(by - yoff) * width + (bx - xoff)] =
                                (dc * inv_factor).round() as i32;
                        }
                        RAW_STRATEGY_IDENTITY | RAW_STRATEGY_DCT2X2 => {
                            // IDENTITY/DCT2X2: 1×1 coverage, DC at position [0]
                            float_dc[1][(by - yoff) * width + (bx - xoff)] = dct_coeffs[1][0];
                            quant_dc[1][(by - yoff) * width + (bx - xoff)] =
                                (dct_coeffs[1][0] * inv_factor).round() as i32;
                        }
                        _ => unreachable!(),
                    }
                }

                // ── Step 2b: DCT X and B channels (before AdjustQuantBlockAC) ──
                // libjxl DCTs all 3 channels before running AdjustQuantBlockAC.
                // X/B coefficients here are pre-CfL (CfL subtraction happens later in Step 6).
                for &c in &[0usize, 2] {
                    #[cfg(feature = "adaptive-rdo")]
                    if c == 2 && continued {
                        clip.apply(&clip_block, channels[c], padded_width, &mut dct_coeffs[c]);
                        continue;
                    }
                    if let Some(cache) = cache {
                        cache.copy_block(c, bx, by, &mut dct_coeffs[c][..size]);
                    } else {
                        source_dct.apply(
                            channels[c],
                            padded_width,
                            bx,
                            by,
                            raw_strategy,
                            &mut dct_coeffs[c],
                        );
                    }
                }

                // W45-RECON part 14: snapshot pre-quant Y for the
                // JXL_QAC_DUMP record (dct_coeffs[1] is overwritten by
                // the roundtrip dequantization in Step 4).
                #[cfg(feature = "std")]
                let qac_pre_y: alloc::vec::Vec<f32> = if qac_dump_path.is_some() {
                    dct_coeffs[1][..size].to_vec()
                } else {
                    alloc::vec::Vec::new()
                };

                // W45-RECON: dump pre-quantization coefficient buffer
                // (post-DCT, post-DC-extraction, pre-CfL on X/B) for the
                // same probe blocks as the cjxl COEFFIN dump.
                #[cfg(feature = "std")]
                if coeff_in_dump_enabled
                    && ((bx == 41 && by == 0)
                        || (bx == 22 && by == 5)
                        || (bx == 0 && by == 0)
                        || (bx == 37 && by == 25))
                {
                    let mut out = alloc::format!("COEFFIN {} {} {}\n", bx, by, size);
                    for (c, ch) in dct_coeffs.iter().enumerate() {
                        out.push_str(&alloc::format!("c{}", c));
                        for (k, &v) in ch[..size].iter().enumerate() {
                            out.push_str(&alloc::format!(" {}:{:.9}", k, v));
                        }
                        out.push('\n');
                    }
                    eprint!("{out}");
                }

                // ── Step 2c: AdjustQuantBlockAC ──────────────────────────────
                // Ported from libjxl enc_group.cc QuantizeRoundtripYBlockAC.
                // libjxl gates on speed_tier <= kHare (effort >= 5):
                // adjusts per-block quant and Y thresholds based on coefficient
                // statistics across all 3 channels.
                // At effort < 5: uses fixed thresholds, no per-block adjustment.
                // W45-RECON part 14: strict uses libjxl's f32-generated
                // InvDequantMatrix/DequantMatrix tables + multiply order.
                let strict_qm = self.profile.quant_weights_libjxl;
                #[cfg(feature = "std")]
                let adaptive_ac = self.adaptive_rdo && !self.error_diffusion;
                #[cfg(not(feature = "std"))]
                let adaptive_ac = false;
                let adaptive_weights = |channel| {
                    adaptive_ac.then(|| {
                        super::quant::dequant_weights_for(
                            params.custom_dequant.as_deref(),
                            raw_strategy as usize,
                            channel,
                        )
                    })
                };
                let mut thresholds_y;
                let qac;
                let quant_final_i32: i32;
                #[cfg(feature = "std")]
                let qac_quant_i32: i32;
                {
                    let quant_idx = by * xsize_blocks + bx;
                    let mut quant_int = quant_field[quant_idx] as i32;
                    let run_aqba = !adaptive_ac
                        && self.profile.adjust_quant_ac
                        && !(self.lossy_tuning == crate::api::LossyTuning::Ssim2
                            && super::tuning_policy::ssim2_knobs().disable_aqba);
                    if run_aqba {
                        // effort >= Hare: run AdjustQuantBlockAC for all 3 channels
                        let orig_qac = params.scale * quant_int as f32;
                        thresholds_y = self.profile.adjust_thresholds;
                        // W45-RECON part 7: libjxl `enc_group.cc` seeds
                        // `int max_quant = 0;` — the aggregation is max
                        // over the per-channel adjusted quants only, so
                        // downward F-heuristic adjustments land. The
                        // historical seed (`quant_int`) clamps every
                        // downward adjustment away; kept for non-Libjxl
                        // strategies (production baseline).
                        let mut max_quant = if self.profile.aqba_max_over_channels {
                            0
                        } else {
                            quant_int
                        };
                        for &c in &[1usize, 0, 2] {
                            let mut thres = self.profile.adjust_thresholds;
                            let mut quant_c = quant_int;
                            let qm_mul = if c == 0 {
                                x_qm_mul
                            } else if c == 2 {
                                b_qm_mul
                            } else {
                                1.0
                            };
                            let weights_c = if strict_qm {
                                super::quant::inv_dequant_matrix_lj(raw_strategy as usize, c)
                            } else {
                                super::quant::quant_weights_for(
                                    params.custom_dequant.as_deref(),
                                    raw_strategy as usize,
                                    c,
                                )
                            };
                            #[cfg(feature = "investigate-adjust-quant-block-ac")]
                            let _orig_quant_c = quant_c;
                            let (hflags, vals, err, activity) = Self::adjust_quant_block_ac(
                                &dct_coeffs[c],
                                weights_c,
                                orig_qac,
                                qm_mul,
                                c,
                                raw_strategy,
                                block_width,
                                block_height,
                                cx,
                                cy,
                                &mut thres,
                                &mut quant_c,
                                strict_qm,
                            );
                            #[cfg(feature = "investigate-adjust-quant-block-ac")]
                            super::aqba_diag::record(
                                raw_strategy,
                                c,
                                hflags,
                                _orig_quant_c,
                                quant_c,
                            );
                            // SA-A (2026-05-24): per-block dump when
                            // JXL_AQBA_PERBLOCK_TSV env var is set.
                            #[cfg(feature = "investigate-adjust-quant-block-ac")]
                            super::aqba_diag::record_perblock(
                                bx as u32,
                                by as u32,
                                c as u8,
                                raw_strategy,
                                _orig_quant_c,
                                quant_c,
                                hflags,
                            );
                            if c == 1 {
                                thresholds_y = thres;
                                debug_rect!(
                                    "quant/heur",
                                    bx * 8,
                                    by * 8,
                                    cx * 8,
                                    cy * 8,
                                    "c=Y flags={:06b} vals={:.0} err={:.1} act={} q={}→{}",
                                    hflags,
                                    vals,
                                    err,
                                    activity,
                                    quant_int,
                                    quant_c
                                );
                            }
                            max_quant = max_quant.max(quant_c);
                        }
                        quant_int = max_quant;
                        let new_quant = quant_int.clamp(1, 255) as u8;
                        result.quant_adjustments.push((quant_idx, new_quant));
                        debug_rect!(
                            "quant/adjust",
                            bx * 8,
                            by * 8,
                            cx * 8,
                            cy * 8,
                            "strat={} q={}→{} (e>=5 AdjustQuantBlockAC)",
                            raw_strategy,
                            quant_field[quant_idx],
                            new_quant
                        );
                    } else {
                        // effort < Hare: fixed thresholds, no per-block adjustment
                        // (enc_group.cc:358-363)
                        thresholds_y = self.profile.fixed_thresholds_y;
                        #[cfg(feature = "std")]
                        if adaptive_ac {
                            thresholds_y = super::adaptive_rdo::ac_quant::thresholds(
                                1,
                                cx,
                                cy,
                                params.distance,
                                1.0,
                            );
                        }
                    }
                    qac = params.scale * quant_int as f32;
                    quant_final_i32 = quant_int;
                    #[cfg(feature = "std")]
                    {
                        qac_quant_i32 = quant_int;
                    }
                }

                // ── Step 3: Quantize Y AC with thresholding ────────────────
                {
                    let c = 1;
                    let weights = if strict_qm {
                        super::quant::inv_dequant_matrix_lj(raw_strategy as usize, c)
                    } else {
                        super::quant::quant_weights_for(
                            params.custom_dequant.as_deref(),
                            raw_strategy as usize,
                            c,
                        )
                    };
                    #[cfg(feature = "std")]
                    if coeff_in_dump_enabled && bx == 41 && by == 0 {
                        let mut ob = alloc::format!(
                            "QPAR {} {} c={} kind={} quant={} qac={:.9} qm_mul={:.9}\nQM",
                            bx,
                            by,
                            c,
                            raw_strategy,
                            quant_field[by * xsize_blocks + bx],
                            qac,
                            1.0f32
                        );
                        for (k, &w) in weights[..size].iter().enumerate() {
                            let qm = if strict_qm { w } else { 1.0 / w };
                            ob.push_str(&alloc::format!(" {}:{:.9}", k, qm));
                        }
                        eprintln!("{ob}");
                        let mut tb = String::from("THR");
                        for (i, &t) in thresholds_y.iter().enumerate() {
                            tb.push_str(&alloc::format!(" {}:{:.9}", i, t));
                        }
                        eprintln!("{tb}");
                    }
                    let zigzag = if self.error_diffusion {
                        zigzag_cache
                            .iter()
                            .find(|(cx2, cy2, _)| *cx2 == cx && *cy2 == cy)
                            .map(|(_, _, v)| v.as_slice())
                    } else {
                        None
                    };
                    let planned_band =
                        initial_luma_bands.and_then(|plan| plan.harmonics_at(bx, by, raw_strategy));
                    if let Some(harmonics) = planned_band {
                        super::ac_trellis::luma_band::zero_outside(
                            &mut dct_coeffs[c],
                            (cx, cy),
                            harmonics,
                        );
                    }
                    Self::quantize_ac_block_with_rdoq(
                        &dct_coeffs[c],
                        weights,
                        qac,
                        1.0, // no x_qm_mul for Y
                        &thresholds_y,
                        block_width,
                        block_height,
                        covered_x,
                        covered_y,
                        covered_blocks,
                        size,
                        raw_strategy,
                        bx - xoff,
                        by - yoff,
                        &mut quant_ac[c],
                        width,
                        self.error_diffusion,
                        zigzag,
                        if self.error_diffusion {
                            Some(&mut error_scratch)
                        } else {
                            None
                        },
                        &mut quant_flat_scratch,
                        strict_qm,
                        c,
                        ac_rdoq,
                        adaptive_weights(c),
                        &mut rdoq_nz_scratch,
                    );
                    if let Some(harmonics) = planned_band {
                        super::ac_trellis::luma_band::zero_scattered_luma(
                            &mut quant_ac[c],
                            width,
                            (bx - xoff, by - yoff),
                            (covered_x, covered_y),
                            harmonics,
                        );
                    }
                }

                // ── Step 4: Dequantize Y back (AdjustQuantBias roundtrip) ──
                // C++ QuantizeRoundtripYBlockAC: quantize all → dequantize all.
                // We already quantized AC; now also quantize LLF (temporarily)
                // and dequantize everything back into dct_coeffs[1].
                {
                    // Strict: w_row = libjxl DequantMatrix (1/qm), inv_qac =
                    // inv_global_scale/quant (quantizer.inv_quant_ac), and the
                    // LLF quantize uses the InvDequantMatrix (qm) directly.
                    let weights = if strict_qm {
                        super::quant::dequant_matrix_lj(raw_strategy as usize, 1)
                    } else {
                        super::quant::quant_weights_for(
                            params.custom_dequant.as_deref(),
                            raw_strategy as usize,
                            1,
                        )
                    };
                    let qm_weights = if strict_qm {
                        super::quant::inv_dequant_matrix_lj(raw_strategy as usize, 1)
                    } else {
                        weights
                    };
                    let inv_qac = if strict_qm {
                        params.inv_scale / quant_final_i32 as f32
                    } else {
                        1.0 / qac
                    };
                    let transpose_slots = covered_y > covered_x;
                    // Use post-swap dimensions for grid (matches C++ and quantize_ac_block).
                    // Nested loops eliminate per-element integer divisions.
                    // Pre-slice weights and dct_coeffs rows to eliminate inner bounds checks.
                    for coef_slot_y in 0..cy {
                        for pos_y in 0..BLOCK_DIM {
                            let y = coef_slot_y * BLOCK_DIM + pos_y;
                            let is_llf_row = y < cy;
                            let row_off = y * block_width;
                            let w_row = &weights[row_off..row_off + block_width];
                            let coeff_row = &mut dct_coeffs[1][row_off..row_off + block_width];
                            for coef_slot_x in 0..cx {
                                for pos_x in 0..BLOCK_DIM {
                                    let x = coef_slot_x * BLOCK_DIM + pos_x;
                                    let is_llf = is_llf_row && x < cx;
                                    let q = if is_llf {
                                        Self::quantize_coeff_ac(
                                            coeff_row[x],
                                            if strict_qm {
                                                qm_weights[row_off + x]
                                            } else {
                                                1.0 / w_row[x]
                                            },
                                            qac,
                                            1.0,
                                            &thresholds_y,
                                            y,
                                            x,
                                            block_height,
                                            block_width,
                                            strict_qm,
                                        )
                                    } else {
                                        let (phys_row_off, phys_col_off) = if transpose_slots {
                                            (coef_slot_x, coef_slot_y)
                                        } else {
                                            (coef_slot_y, coef_slot_x)
                                        };
                                        let pos_in_8x8 = pos_y * BLOCK_DIM + pos_x;
                                        quant_ac[1][(by - yoff + phys_row_off) * width
                                            + (bx - xoff + phys_col_off)][pos_in_8x8]
                                    };
                                    let adj = if strict_qm {
                                        adjust_quant_bias_lj(q, 1)
                                    } else {
                                        adjust_quant_bias(q, 1)
                                    };
                                    coeff_row[x] = adj * w_row[x] * inv_qac;
                                }
                            }
                        }
                    }
                }

                // ── Step 5: CfL on AC coefficients using roundtripped Y ───
                // X/B DCTs were done in Step 2b (before AdjustQuantBlockAC).
                // C++ applies CfL to ALL positions (0..size) including DC/LLF,
                // but the decoder's DequantBlock calls LowestFrequenciesFromDC
                // AFTER DequantLane, overwriting LLF positions with DC-derived
                // values. So coefficient-level CfL on LLF is discarded by the
                // decoder. We skip LLF here; DC CfL uses dc_cfl_factor instead.
                #[allow(clippy::needless_range_loop)]
                // Nested loops eliminate per-element div/mod; split_at_mut for disjoint refs;
                // pre-slice rows to eliminate inner bounds checks.
                {
                    let (dc_x, rest) = dct_coeffs.split_at_mut(1);
                    let (dc_y, dc_b) = rest.split_at_mut(1);
                    for y in 0..block_height {
                        let x_start = if y < cy { cx } else { 0 };
                        let row_off = y * block_width;
                        let yr = &dc_y[0][row_off..row_off + block_width];
                        let xr = &mut dc_x[0][row_off..row_off + block_width];
                        let br = &mut dc_b[0][row_off..row_off + block_width];
                        for x in x_start..block_width {
                            xr[x] = source_dct.subtract_cfl(xr[x], yr[x], x_factor);
                            br[x] = source_dct.subtract_cfl(br[x], yr[x], b_factor);
                        }
                    }
                }

                // ── Step 7: Extract X/B DC + quantize X/B AC ───────────────
                // W44-AUDIT-8 Phase 5: multiply inv_factor by
                // `dc_mul = 1 << extra_dc_precision` to match libjxl
                // `nl_dc` gate (see Step 2 comment for full ref).
                let dc_mul = (1u32 << params.extra_dc_precision) as f32;
                for &c in &[0usize, 2] {
                    let dc_cfl_factor = params.dc_cfl_factor(c);
                    let inv_factor = params.inv_dc_quant[c] * params.scale_dc * dc_mul;
                    let qm_multiplier = if c == 0 {
                        x_qm_mul
                    } else if c == 2 {
                        b_qm_mul
                    } else {
                        1.0
                    };

                    // Extract DC from CfL-adjusted coefficients.
                    // Read Y DC into temporaries to avoid borrow conflict
                    // (can't have &quant_dc[1] and &mut quant_dc[c] simultaneously).
                    match raw_strategy {
                        0 => {
                            let dc = dct_coeffs[c][0];
                            float_dc[c][(by - yoff) * width + (bx - xoff)] = dc;
                            let y_dc = quant_dc[1][(by - yoff) * width + (bx - xoff)] as f32;
                            quant_dc[c][(by - yoff) * width + (bx - xoff)] =
                                (dc * inv_factor - y_dc * dc_cfl_factor).round() as i32;
                            // W44-181 read-only probe (DCT8 raw_strategy=0).
                            #[cfg(feature = "std")]
                            super::w44_181_dump::dump_dc(
                                bx,
                                by,
                                c,
                                0,
                                dc,
                                y_dc,
                                inv_factor,
                                dc_cfl_factor,
                            );
                        }
                        RAW_STRATEGY_DCT16X8 => {
                            let dcs = dc_from_dct_16x8(as_array_ref::<128>(&dct_coeffs[c], 0));
                            for iy in 0..2 {
                                float_dc[c][(by - yoff + iy) * width + (bx - xoff)] = dcs[iy];
                                let y_dc =
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff)] as f32;
                                quant_dc[c][(by - yoff + iy) * width + (bx - xoff)] =
                                    (dcs[iy] * inv_factor - y_dc * dc_cfl_factor).round() as i32;
                            }
                        }
                        RAW_STRATEGY_DCT8X16 => {
                            let dcs = dc_from_dct_8x16(as_array_ref::<128>(&dct_coeffs[c], 0));
                            for ix in 0..2 {
                                float_dc[c][(by - yoff) * width + (bx - xoff + ix)] = dcs[ix];
                                let y_dc =
                                    quant_dc[1][(by - yoff) * width + (bx - xoff + ix)] as f32;
                                quant_dc[c][(by - yoff) * width + (bx - xoff + ix)] =
                                    (dcs[ix] * inv_factor - y_dc * dc_cfl_factor).round() as i32;
                            }
                        }
                        RAW_STRATEGY_DCT16X16 => {
                            let dcs = dc_from_dct_16x16(as_array_ref::<256>(&dct_coeffs[c], 0));
                            for iy in 0..2 {
                                for ix in 0..2 {
                                    float_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 2 + ix];
                                    let y_dc = quant_dc[1]
                                        [(by - yoff + iy) * width + (bx - xoff + ix)]
                                        as f32;
                                    quant_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        (dcs[iy * 2 + ix] * inv_factor - y_dc * dc_cfl_factor)
                                            .round() as i32;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT32X32 => {
                            // W45-RECON part 20: strict parity uses the
                            // libjxl SIMD-lane-order `ReinterpretingIDCT`
                            // port (dct_pass_order_libjxl).
                            let dcs = if strict_dct_order {
                                dc_from_dct_32x32_lj(as_array_ref::<1024>(&dct_coeffs[c], 0))
                            } else {
                                dc_from_dct_32x32(as_array_ref::<1024>(&dct_coeffs[c], 0))
                            };
                            for iy in 0..4 {
                                for ix in 0..4 {
                                    float_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 4 + ix];
                                    let y_dc = quant_dc[1]
                                        [(by - yoff + iy) * width + (bx - xoff + ix)]
                                        as f32;
                                    quant_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        (dcs[iy * 4 + ix] * inv_factor - y_dc * dc_cfl_factor)
                                            .round() as i32;
                                    // W44-181 read-only probe.
                                    #[cfg(feature = "std")]
                                    super::w44_181_dump::dump_dc(
                                        bx + ix,
                                        by + iy,
                                        c,
                                        RAW_STRATEGY_DCT32X32,
                                        dcs[iy * 4 + ix],
                                        y_dc,
                                        inv_factor,
                                        dc_cfl_factor,
                                    );
                                }
                            }
                        }
                        RAW_STRATEGY_DCT32X16 => {
                            let dcs = dc_from_dct_32x16(as_array_ref::<512>(&dct_coeffs[c], 0));
                            for iy in 0..4 {
                                for ix in 0..2 {
                                    float_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 2 + ix];
                                    let y_dc = quant_dc[1]
                                        [(by - yoff + iy) * width + (bx - xoff + ix)]
                                        as f32;
                                    quant_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        (dcs[iy * 2 + ix] * inv_factor - y_dc * dc_cfl_factor)
                                            .round() as i32;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT16X32 => {
                            let dcs = dc_from_dct_16x32(as_array_ref::<512>(&dct_coeffs[c], 0));
                            for iy in 0..2 {
                                for ix in 0..4 {
                                    float_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 4 + ix];
                                    let y_dc = quant_dc[1]
                                        [(by - yoff + iy) * width + (bx - xoff + ix)]
                                        as f32;
                                    quant_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        (dcs[iy * 4 + ix] * inv_factor - y_dc * dc_cfl_factor)
                                            .round() as i32;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT32X8 => {
                            let dcs = dc_from_dct_32x8(as_array_ref::<256>(&dct_coeffs[c], 0));
                            for iy in 0..4 {
                                float_dc[c][(by - yoff + iy) * width + (bx - xoff)] = dcs[iy];
                                let y_dc =
                                    quant_dc[1][(by - yoff + iy) * width + (bx - xoff)] as f32;
                                quant_dc[c][(by - yoff + iy) * width + (bx - xoff)] =
                                    (dcs[iy] * inv_factor - y_dc * dc_cfl_factor).round() as i32;
                            }
                        }
                        RAW_STRATEGY_DCT8X32 => {
                            let dcs = dc_from_dct_8x32(as_array_ref::<256>(&dct_coeffs[c], 0));
                            for ix in 0..4 {
                                float_dc[c][(by - yoff) * width + (bx - xoff + ix)] = dcs[ix];
                                let y_dc =
                                    quant_dc[1][(by - yoff) * width + (bx - xoff + ix)] as f32;
                                quant_dc[c][(by - yoff) * width + (bx - xoff + ix)] =
                                    (dcs[ix] * inv_factor - y_dc * dc_cfl_factor).round() as i32;
                            }
                        }
                        RAW_STRATEGY_DCT64X64 => {
                            let dcs = dc_from_dct_64x64(&dct_coeffs[c]);
                            for iy in 0..8 {
                                for ix in 0..8 {
                                    float_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 8 + ix];
                                    let y_dc = quant_dc[1]
                                        [(by - yoff + iy) * width + (bx - xoff + ix)]
                                        as f32;
                                    quant_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        (dcs[iy * 8 + ix] * inv_factor - y_dc * dc_cfl_factor)
                                            .round() as i32;
                                    // W44-181 read-only probe: dump DC quant inputs to
                                    // measure f32 evaluation-order divergence vs libjxl.
                                    // Zero overhead when JXL_W44_181_DUMP_DC env unset.
                                    #[cfg(feature = "std")]
                                    super::w44_181_dump::dump_dc(
                                        bx + ix,
                                        by + iy,
                                        c,
                                        RAW_STRATEGY_DCT64X64,
                                        dcs[iy * 8 + ix],
                                        y_dc,
                                        inv_factor,
                                        dc_cfl_factor,
                                    );
                                }
                            }
                        }
                        RAW_STRATEGY_DCT64X32 => {
                            let dcs = dc_from_dct_64x32(&dct_coeffs[c]);
                            for iy in 0..8 {
                                for ix in 0..4 {
                                    float_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 4 + ix];
                                    let y_dc = quant_dc[1]
                                        [(by - yoff + iy) * width + (bx - xoff + ix)]
                                        as f32;
                                    quant_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        (dcs[iy * 4 + ix] * inv_factor - y_dc * dc_cfl_factor)
                                            .round() as i32;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT32X64 => {
                            let dcs = dc_from_dct_32x64(&dct_coeffs[c]);
                            for iy in 0..4 {
                                for ix in 0..8 {
                                    float_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 8 + ix];
                                    let y_dc = quant_dc[1]
                                        [(by - yoff + iy) * width + (bx - xoff + ix)]
                                        as f32;
                                    quant_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        (dcs[iy * 8 + ix] * inv_factor - y_dc * dc_cfl_factor)
                                            .round() as i32;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT128X128 => {
                            let dcs = dc_from_dct_128x128(&dct_coeffs[c]);
                            for iy in 0..16 {
                                for ix in 0..16 {
                                    float_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 16 + ix];
                                    let y_dc = quant_dc[1]
                                        [(by - yoff + iy) * width + (bx - xoff + ix)]
                                        as f32;
                                    quant_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        (dcs[iy * 16 + ix] * inv_factor - y_dc * dc_cfl_factor)
                                            .round() as i32;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT128X64 => {
                            let dcs = dc_from_dct_128x64(&dct_coeffs[c]);
                            for iy in 0..16 {
                                for ix in 0..8 {
                                    float_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 8 + ix];
                                    let y_dc = quant_dc[1]
                                        [(by - yoff + iy) * width + (bx - xoff + ix)]
                                        as f32;
                                    quant_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        (dcs[iy * 8 + ix] * inv_factor - y_dc * dc_cfl_factor)
                                            .round() as i32;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT64X128 => {
                            let dcs = dc_from_dct_64x128(&dct_coeffs[c]);
                            for iy in 0..8 {
                                for ix in 0..16 {
                                    float_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        dcs[iy * 16 + ix];
                                    let y_dc = quant_dc[1]
                                        [(by - yoff + iy) * width + (bx - xoff + ix)]
                                        as f32;
                                    quant_dc[c][(by - yoff + iy) * width + (bx - xoff + ix)] =
                                        (dcs[iy * 16 + ix] * inv_factor - y_dc * dc_cfl_factor)
                                            .round() as i32;
                                }
                            }
                        }
                        RAW_STRATEGY_DCT4X8 => {
                            let dc = dc_from_dct_4x8_full(as_array_ref::<64>(&dct_coeffs[c], 0));
                            float_dc[c][(by - yoff) * width + (bx - xoff)] = dc;
                            let y_dc = quant_dc[1][(by - yoff) * width + (bx - xoff)] as f32;
                            quant_dc[c][(by - yoff) * width + (bx - xoff)] =
                                (dc * inv_factor - y_dc * dc_cfl_factor).round() as i32;
                        }
                        RAW_STRATEGY_DCT8X4 => {
                            let dc = dc_from_dct_8x4_full(as_array_ref::<64>(&dct_coeffs[c], 0));
                            float_dc[c][(by - yoff) * width + (bx - xoff)] = dc;
                            let y_dc = quant_dc[1][(by - yoff) * width + (bx - xoff)] as f32;
                            quant_dc[c][(by - yoff) * width + (bx - xoff)] =
                                (dc * inv_factor - y_dc * dc_cfl_factor).round() as i32;
                        }
                        RAW_STRATEGY_DCT4X4 => {
                            let dc = dc_from_dct_4x4_full(as_array_ref::<64>(&dct_coeffs[c], 0));
                            float_dc[c][(by - yoff) * width + (bx - xoff)] = dc;
                            let y_dc = quant_dc[1][(by - yoff) * width + (bx - xoff)] as f32;
                            quant_dc[c][(by - yoff) * width + (bx - xoff)] =
                                (dc * inv_factor - y_dc * dc_cfl_factor).round() as i32;
                        }
                        RAW_STRATEGY_AFV0 | RAW_STRATEGY_AFV1 | RAW_STRATEGY_AFV2
                        | RAW_STRATEGY_AFV3 => {
                            let dc = dc_from_afv(as_array_ref::<64>(&dct_coeffs[c], 0));
                            float_dc[c][(by - yoff) * width + (bx - xoff)] = dc;
                            let y_dc = quant_dc[1][(by - yoff) * width + (bx - xoff)] as f32;
                            quant_dc[c][(by - yoff) * width + (bx - xoff)] =
                                (dc * inv_factor - y_dc * dc_cfl_factor).round() as i32;
                        }
                        RAW_STRATEGY_IDENTITY | RAW_STRATEGY_DCT2X2 => {
                            // IDENTITY/DCT2X2: 1×1 coverage, DC at position [0]
                            let dc = dct_coeffs[c][0];
                            float_dc[c][(by - yoff) * width + (bx - xoff)] = dc;
                            let y_dc = quant_dc[1][(by - yoff) * width + (bx - xoff)] as f32;
                            quant_dc[c][(by - yoff) * width + (bx - xoff)] =
                                (dc * inv_factor - y_dc * dc_cfl_factor).round() as i32;
                        }
                        _ => unreachable!(),
                    }

                    // Quantize AC with thresholding
                    // libjxl uses [0.58, 0.62, 0.62, 0.62] for X/B channels
                    // (different from libjxl-tiny's per-channel adjustments)
                    let thresholds_xb = Self::default_thresholds(c, covered_x, covered_y);
                    #[cfg(feature = "std")]
                    let thresholds_xb = if adaptive_ac {
                        super::adaptive_rdo::ac_quant::thresholds(
                            c,
                            cx,
                            cy,
                            params.distance,
                            qm_multiplier,
                        )
                    } else {
                        thresholds_xb
                    };
                    let weights = if strict_qm {
                        super::quant::inv_dequant_matrix_lj(raw_strategy as usize, c)
                    } else {
                        super::quant::quant_weights_for(
                            params.custom_dequant.as_deref(),
                            raw_strategy as usize,
                            c,
                        )
                    };
                    #[cfg(feature = "std")]
                    if coeff_in_dump_enabled && bx == 41 && by == 0 {
                        let mut ob = alloc::format!(
                            "QPAR {} {} c={} kind={} quant={} qac={:.9} qm_mul={:.9}\nQM",
                            bx,
                            by,
                            c,
                            raw_strategy,
                            quant_field[by * xsize_blocks + bx],
                            qac,
                            qm_multiplier
                        );
                        for (k, &w) in weights[..size].iter().enumerate() {
                            let qm = if strict_qm { w } else { 1.0 / w };
                            ob.push_str(&alloc::format!(" {}:{:.9}", k, qm));
                        }
                        eprintln!("{ob}");
                        let mut tb = String::from("THR");
                        for (i, &t) in thresholds_xb.iter().enumerate() {
                            tb.push_str(&alloc::format!(" {}:{:.9}", i, t));
                        }
                        eprintln!("{tb}");
                    }
                    let zigzag = if self.error_diffusion {
                        zigzag_cache
                            .iter()
                            .find(|(cx2, cy2, _)| *cx2 == cx && *cy2 == cy)
                            .map(|(_, _, v)| v.as_slice())
                    } else {
                        None
                    };
                    Self::quantize_ac_block_with_rdoq(
                        &dct_coeffs[c],
                        weights,
                        qac,
                        qm_multiplier,
                        &thresholds_xb,
                        block_width,
                        block_height,
                        covered_x,
                        covered_y,
                        covered_blocks,
                        size,
                        raw_strategy,
                        bx - xoff,
                        by - yoff,
                        &mut quant_ac[c],
                        width,
                        self.error_diffusion,
                        zigzag,
                        if self.error_diffusion {
                            Some(&mut error_scratch)
                        } else {
                            None
                        },
                        &mut quant_flat_scratch,
                        strict_qm,
                        c,
                        ac_rdoq,
                        adaptive_weights(c),
                        &mut rdoq_nz_scratch,
                    );
                }

                // W44-AUDIT-8 Phase 4 read-only DC probe (env-gated).
                // After Step 7 completes the DC has been populated in
                // float_dc + quant_dc for ALL channels and ALL strategies via
                // the per-strategy `dc_from_dct_*` calls; the iteration shape
                // (covered_y × covered_x) matches every match-arm above.
                // Coordinates are absolute block indices (after rect origin).
                // Zero overhead when JXL_W44_AUDIT_8_P4_DUMP env unset.
                #[cfg(feature = "std")]
                for iy in 0..covered_y {
                    for ix in 0..covered_x {
                        let dc_idx = (by - yoff + iy) * width + (bx - xoff + ix);
                        for c in 0..3 {
                            super::w44_audit_8_p4_dump::dump_dc(
                                bx + ix,
                                by + iy,
                                c,
                                raw_strategy,
                                float_dc[c][dc_idx],
                                quant_dc[c][dc_idx],
                            );
                        }
                    }
                }

                // ── Step 8: Count non-zeros for all 3 channels ─────────────
                let transpose_slots = covered_y > covered_x;
                for c in 0..3 {
                    if covered_blocks == 1 {
                        num_nonzero_8x8_except_dc(
                            &quant_ac[c][(by - yoff) * width + (bx - xoff)],
                            &mut nzeros[c][(by - yoff) * width + (bx - xoff)],
                        );
                        raw_nzeros[c][(by - yoff) * width + (bx - xoff)] =
                            nzeros[c][(by - yoff) * width + (bx - xoff)] as u16;
                    } else {
                        // Build flat block in cx*8 × cy*8 layout (stride = cx*8).
                        // num_nonzero_except_llf expects block[y * stride + x] for y,x in 0..cy*8, 0..cx*8.
                        // The 8x8 block storage uses quant_ac[slot_by][slot_bx][pos_in_8x8].
                        let stride = cx * BLOCK_DIM;
                        let full_block = &mut nz_full_block_scratch[..size];
                        // Nested loops eliminate per-element integer divisions.
                        // Pre-slice full_block rows to eliminate inner bounds checks.
                        for coef_slot_y in 0..cy {
                            for pos_y in 0..BLOCK_DIM {
                                let y = coef_slot_y * BLOCK_DIM + pos_y;
                                let fb_row = &mut full_block[y * stride..y * stride + stride];
                                for coef_slot_x in 0..cx {
                                    let (phys_row_off, phys_col_off) = if transpose_slots {
                                        (coef_slot_x, coef_slot_y)
                                    } else {
                                        (coef_slot_y, coef_slot_x)
                                    };
                                    let row = &quant_ac[c][(by - yoff + phys_row_off) * width
                                        + (bx - xoff + phys_col_off)];
                                    for pos_x in 0..BLOCK_DIM {
                                        let x = coef_slot_x * BLOCK_DIM + pos_x;
                                        fb_row[x] = row[pos_y * BLOCK_DIM + pos_x];
                                    }
                                }
                            }
                        }
                        let flat_len = (covered_y - 1) * width + covered_x;
                        let flat_nz = &mut nz_flat_scratch[..flat_len];
                        flat_nz.fill(0);
                        let raw_nz = num_nonzero_except_llf(
                            cx, cy, full_block, width, flat_nz, covered_x, covered_y,
                        );
                        for dy in 0..covered_y {
                            for dx in 0..covered_x {
                                nzeros[c][(by - yoff + dy) * width + (bx - xoff + dx)] =
                                    flat_nz[dx + dy * width];
                            }
                        }
                        raw_nzeros[c][(by - yoff) * width + (bx - xoff)] = raw_nz;
                    }
                }

                // W45-RECON part 14 probe: full quantized-coeff dump in the
                // same binary record format as the instrumented cjxl's
                // JXL_QAC_DUMP — hdr {magic,bx,by,strat,size} u32×5 then
                // 3*size f32 (dct_coeffs post-CfL/post-Y-roundtrip) then
                // 3*size i32 flat-quantized in cx*8-stride layout.
                #[cfg(feature = "std")]
                if let Some(path) = &qac_dump_path {
                    use std::io::Write;
                    // Assemble the whole record in memory, then one
                    // locked write — per-word writes interleave across
                    // the band-parallel workers.
                    let mut rec = alloc::vec::Vec::with_capacity(24 + size * 32 + 4);
                    for w in [
                        0x5141_4342u32,
                        0u32, // group_idx — our bx/by are already global
                        bx as u32,
                        by as u32,
                        raw_strategy as u32,
                        size as u32,
                    ] {
                        rec.extend_from_slice(&w.to_le_bytes());
                    }
                    for v in &qac_pre_y[..size] {
                        rec.extend_from_slice(&v.to_le_bytes());
                    }
                    rec.extend_from_slice(&qac_quant_i32.to_le_bytes());
                    let stride = cx * BLOCK_DIM;
                    let mut flat = alloc::vec![0f32; size];
                    for channel in dct_coeffs.iter() {
                        flat[..size].copy_from_slice(&channel[..size]);
                        for v in &flat[..size] {
                            rec.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    let mut qflat = alloc::vec![0i32; size];
                    for channel in quant_ac.iter() {
                        if covered_blocks == 1 {
                            qflat[..size].copy_from_slice(
                                &channel[(by - yoff) * width + (bx - xoff)][..size],
                            );
                        } else {
                            for coef_slot_y in 0..cy {
                                for pos_y in 0..BLOCK_DIM {
                                    let y = coef_slot_y * BLOCK_DIM + pos_y;
                                    for coef_slot_x in 0..cx {
                                        let (phys_row_off, phys_col_off) = if transpose_slots {
                                            (coef_slot_x, coef_slot_y)
                                        } else {
                                            (coef_slot_y, coef_slot_x)
                                        };
                                        let row = &channel[(by - yoff + phys_row_off) * width
                                            + (bx - xoff + phys_col_off)];
                                        for pos_x in 0..BLOCK_DIM {
                                            let x = coef_slot_x * BLOCK_DIM + pos_x;
                                            qflat[y * stride + x] = row[pos_y * BLOCK_DIM + pos_x];
                                        }
                                    }
                                }
                            }
                        }
                        for v in &qflat[..size] {
                            rec.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    static QAC_VALID: std::sync::Mutex<bool> = std::sync::Mutex::new(true);
                    let mut valid = QAC_VALID
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    assert!(*valid, "QAC dump was interrupted during an earlier append");
                    let mut f = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path)
                        .unwrap();
                    // An interrupted write can leave an incomplete binary
                    // record. Further appends would make it undecodable.
                    *valid = false;
                    f.write_all(&rec).unwrap();
                    *valid = true;
                }
            }
        }
    }

    /// Perform DCT and quantization on all blocks (parallel over groups).
    ///
    /// Supports all AC strategies. For multi-block transforms, only first blocks
    /// are processed; sub-block slots store their portion of the coefficients.
    ///
    /// Processing order per block matches C++ WriteACGroup:
    /// 1. DCT Y → extract Y DC → quantize Y AC (with thresholding)
    /// 2. Dequantize Y AC back (AdjustQuantBias) → roundtripped Y
    /// 3. DCT X, B → apply CfL using roundtripped Y → extract X/B DC
    /// 4. Quantize X/B AC (with thresholding + x_qm_mul for X)
    ///
    /// Groups are processed in parallel; results are scattered into the output.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    /// Diagnostic-only wrapper around `transform_and_quantize` that
    /// returns the raw `TransformOutput`. Used by the
    /// `__pre_quantized` test path to feed CPU-produced
    /// transform output into `encode_from_pre_quantized_ac` and
    /// isolate "is the entry point itself correct?" from "is the
    /// GPU producer correct?".
    #[cfg(feature = "__pre_quantized")]
    pub fn transform_and_quantize_for_test(
        &self,
        precomputed: &super::precomputed::EncoderPrecomputed,
        quant_field: &mut [u8],
        params: &DistanceParams,
    ) -> Result<TransformOutput> {
        self.transform_and_quantize(
            &precomputed.xyb_x,
            &precomputed.xyb_y,
            &precomputed.xyb_b,
            precomputed.padded_width,
            precomputed.xsize_blocks,
            precomputed.ysize_blocks,
            params,
            quant_field,
            &precomputed.cfl_map,
            &precomputed.ac_strategy,
            None,
        )
    }

    /// Pull-style variant of [`Self::transform_and_quantize`] that
    /// reads XYB data through a [`super::region_source::XybRegionSource`].
    ///
    /// **Streaming refactor chunk 8b (#11)**: this is the seam that
    /// lets the encoder pull XYB data per-region instead of holding
    /// three whole-image plane borrows for the lifetime of the call.
    /// Chunk-8b ships only the *seam* — the body still calls
    /// `xyb_full()` once and delegates to the existing whole-image
    /// implementation, so every byte produced is identical to the
    /// pre-refactor path (verified by `hash_lock_features.rs` 36/36).
    ///
    /// The trait abstraction unlocks two future wins:
    /// 1. **Per-DC-group source materialisation (chunk 8c)** — a
    ///    streaming source can materialise one DC group's region at
    ///    a time, dropping it before the next region is pulled.
    /// 2. **Region-aware AC-group fan-out (chunk 8c)** — the per-tile
    ///    `transform_blocks_into` loop body can be lifted out into a
    ///    per-DC-group orchestrator that pulls + releases per region.
    ///
    /// See [`super::region_source`] module docs for the chunk-8b
    /// scope and the list of remaining whole-image consumers.
    #[cfg(any(feature = "rate-control", feature = "__pre_quantized"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transform_and_quantize_with_source(
        &self,
        source: &dyn super::region_source::XybRegionSource,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &mut [u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<TransformOutput> {
        self.transform_and_quantize_with_source_rdoq(
            source,
            xsize_blocks,
            ysize_blocks,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            None,
            None,
            stop,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::vardct) fn transform_and_quantize_with_source_rdoq(
        &self,
        source: &dyn super::region_source::XybRegionSource,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &mut [u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        ac_rdoq: Option<super::tuning_policy::AcRdoqConfig>,
        initial_luma_bands: Option<&super::ac_trellis::luma_band::Plan>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<TransformOutput> {
        let padded_width = source.padded_width();
        let (xyb_x, xyb_y, xyb_b) = source.xyb_full();
        let out = self.transform_and_quantize_rdoq(
            xyb_x,
            xyb_y,
            xyb_b,
            padded_width,
            xsize_blocks,
            ysize_blocks,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            ac_rdoq,
            initial_luma_bands,
            stop,
        )?;
        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        if let Some(bands) = initial_luma_bands
            && std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT_TRACE").as_deref()
                == Some("1".as_ref())
        {
            let checked = bands.verify(ac_strategy, &out.quant_ac[1])?;
            eprintln!("layout_luma_band scalar_checked_owners={checked}");
        }
        // W44-112 Layer-1.5 hook: capture the post-production quant_field
        // (after AdjustQuantBlockAC second-application) + the `DistanceParams`
        // used by production. Compared against the buttloop's internal
        // post-final-iter `quant_field` to discriminate the W44-111 candidates.
        // Zero cost when feature off; cheap atomic load + early-exit when on
        // but capture disabled.
        #[cfg(feature = "__internal_recon_hook")]
        if super::butteraugli_loop::recon_hook::production_qf_capture_enabled() {
            super::butteraugli_loop::recon_hook::store_production_qf(
                super::butteraugli_loop::recon_hook::ProductionQf {
                    xsize_blocks,
                    ysize_blocks,
                    quant_field_u8: quant_field.to_vec(),
                    global_scale: params.global_scale,
                    scale: params.scale,
                    inv_scale: params.inv_scale,
                },
            );
        }
        Ok(out)
    }

    // Internal hot-path entry: factoring these into a struct
    // would force per-call packing/unpacking on the per-group
    // parallel reduce. All call sites are within this crate; the
    // signature is exercised by butteraugli/ssim2/zensim loops.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transform_and_quantize(
        &self,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &mut [u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<TransformOutput> {
        self.transform_and_quantize_rdoq(
            xyb_x,
            xyb_y,
            xyb_b,
            padded_width,
            xsize_blocks,
            ysize_blocks,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            None,
            None,
            stop,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::vardct) fn transform_and_quantize_rdoq(
        &self,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &mut [u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        ac_rdoq: Option<super::tuning_policy::AcRdoqConfig>,
        initial_luma_bands: Option<&super::ac_trellis::luma_band::Plan>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<TransformOutput> {
        let mut out = TransformOutput::new(xsize_blocks, ysize_blocks, self.budget.as_ref())?;

        let xsize_groups = div_ceil(xsize_blocks, GROUP_DIM_IN_BLOCKS);
        let ysize_groups = div_ceil(ysize_blocks, GROUP_DIM_IN_BLOCKS);
        let num_groups = xsize_groups * ysize_groups;

        // W44-89 HONEST-STOP: a parallel-vs-serial guard was investigated
        // here per the W44-88 follow-on task. Paired interleaved A/B
        // benchmark (5 trials × 12 cells, baseline-binary vs guard-binary,
        // `benchmarks/parallel_xform_guard_AB_2026-05-19.tsv`) showed the
        // W44-88 "terminal e3 regression" is NOT reproducible on stable
        // measurements — 8T parallel reliably beats 1T serial by 1.62-1.72×
        // even at 35 AC groups (terminal e3 8T median 21.8 ms vs 1T 37.6 ms
        // across 5 interleaved trials). W44-88's high-variance non-paired
        // measurement was likely contaminated by cold rayon thread-pool
        // wake-up or thermal noise on trial 1. Forcing serial at any group
        // count INTRODUCED a +16 ms regression on terminal e3. Guard NOT
        // shipped. The helper `parallel_map_min` was added to `parallel.rs`
        // for future use if a real regression appears.
        let group_results = crate::parallel::parallel_map(num_groups, |group_idx| {
            // Cooperative cancellation: one poll per AC group. A fired token
            // returns the zeroed group result; the post-map `check_stop`
            // propagates `Error::Cancelled` before the scatter consumes it.
            if crate::error::check_stop(stop).is_err() {
                let gy = group_idx / xsize_groups;
                let gx = group_idx % xsize_groups;
                let start_bx = gx * GROUP_DIM_IN_BLOCKS;
                let start_by = gy * GROUP_DIM_IN_BLOCKS;
                let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
                let end_by = (start_by + GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
                return GroupTransformResult::new(
                    start_bx,
                    start_by,
                    end_bx - start_bx,
                    end_by - start_by,
                );
            }
            let gy = group_idx / xsize_groups;
            let gx = group_idx % xsize_groups;
            let start_bx = gx * GROUP_DIM_IN_BLOCKS;
            let start_by = gy * GROUP_DIM_IN_BLOCKS;
            let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
            let end_by = (start_by + GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
            let width = end_bx - start_bx;
            let height = end_by - start_by;

            let mut result = GroupTransformResult::new(start_bx, start_by, width, height);
            self.transform_blocks_into_with_rdoq(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                start_by,
                end_by,
                start_bx,
                end_bx,
                ac_rdoq,
                &mut result,
                None,
                initial_luma_bands,
            );
            // W44-27: flush worker thread's AdjustQuantBlockAC firing
            // counts to the global aggregate before this rayon task
            // returns. Without this, the main-thread emit_and_reset
            // sees only the main thread's contributions.
            #[cfg(feature = "investigate-adjust-quant-block-ac")]
            super::aqba_diag::flush_tl_to_global();
            // SA-A (2026-05-24): also flush per-block dump TLS to global.
            #[cfg(feature = "investigate-adjust-quant-block-ac")]
            super::aqba_diag::flush_tl_perblock_public();
            result
        });

        crate::error::check_stop(stop)?;
        for result in group_results {
            for &(idx, val) in &result.quant_adjustments {
                quant_field[idx] = val;
            }
            result.scatter_into(&mut out, xsize_blocks);
        }

        Ok(out)
    }

    /// Fill pre-allocated `TransformOutput` buffers (parallel across groups,
    /// for buttloop / ssim2-loop / zensim-loop iterations).
    ///
    /// Processes groups via `transform_blocks_into` and scatters results into
    /// the pre-allocated `out`. Used by every per-iter quantization loop that
    /// reuses the same `TransformOutput` across iterations.
    ///
    /// # W44-175: per-group parallelism (rayon)
    ///
    /// Pre-W44-175 this loop was a sequential `for gy { for gx { … } }`. The
    /// sibling [`Self::transform_and_quantize`] (called once per encode for the
    /// AC-strategy-search pass) ALREADY ran parallel across groups via
    /// [`crate::parallel::parallel_map`] (W44-89, `e0178b550c38`), but the
    /// `_into` variant — invoked once per buttloop iter (typically 2-4× per
    /// encode at e8+) — was left sequential. On large screenshots that ate
    /// 50-200 ms of buttloop wall per encode.
    ///
    /// ## Why the parallelization is safe
    ///
    /// `transform_blocks_into` takes `quant_field` by `&[u8]` (read-only) and
    /// writes its per-block quant adjustments into
    /// `GroupTransformResult.quant_adjustments`. The "Apply quant adjustments
    /// immediately so later groups see them" comment in the pre-W44-175 code
    /// was misleading: groups process DISJOINT block ranges (a group covers
    /// `[start_by..end_by, start_bx..end_bx]`), so the `quant_field[idx]`
    /// reads in one group cannot observe writes from another. Sequencing the
    /// writes within a single iter changes nothing about the per-block
    /// output. The merge phase (after the parallel fan-out) applies every
    /// group's adjustments to `quant_field` before the NEXT buttloop iter
    /// reads it — same observation order as the sequential code.
    ///
    /// ## Output ordering
    ///
    /// [`crate::parallel::parallel_map`] uses `into_par_iter().map(f).collect()`,
    /// which preserves index order in the returned `Vec`. We then iterate
    /// the results in order to merge into `out` and `quant_field`, so the
    /// final state is byte-identical to the sequential version.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn transform_and_quantize_into(
        &self,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &mut [u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        out: &mut TransformOutput,
        stop: Option<&dyn enough::Stop>,
    ) {
        self.transform_and_quantize_into_rdoq(
            xyb_x,
            xyb_y,
            xyb_b,
            padded_width,
            xsize_blocks,
            ysize_blocks,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            out,
            None,
            stop,
        );
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn transform_and_quantize_into_rdoq(
        &self,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &mut [u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        out: &mut TransformOutput,
        ac_rdoq: Option<super::tuning_policy::AcRdoqConfig>,
        stop: Option<&dyn enough::Stop>,
    ) {
        self.transform_and_quantize_cached(
            xyb_x,
            xyb_y,
            xyb_b,
            padded_width,
            xsize_blocks,
            ysize_blocks,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            out,
            ac_rdoq,
            None,
            stop,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn transform_and_quantize_cached(
        &self,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &mut [u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        out: &mut TransformOutput,
        ac_rdoq: Option<super::tuning_policy::AcRdoqConfig>,
        cache: Option<&FrameDctCache>,
        stop: Option<&dyn enough::Stop>,
    ) {
        let xsize_groups = div_ceil(xsize_blocks, GROUP_DIM_IN_BLOCKS);
        let ysize_groups = div_ceil(ysize_blocks, GROUP_DIM_IN_BLOCKS);
        let num_groups = xsize_groups * ysize_groups;

        // W44-175: parallel per-group fan-out. Mirrors `transform_and_quantize`
        // (the AC-strategy-search variant). `quant_field` is captured as
        // `&[u8]` inside the closure — `transform_blocks_into` only reads it;
        // writes are recorded into `GroupTransformResult.quant_adjustments`
        // and applied serially after collection so the merge order is
        // deterministic.
        let quant_field_ro: &[u8] = quant_field;
        let group_results = crate::parallel::parallel_map(num_groups, |group_idx| {
            // Cooperative cancellation: one poll per AC group. A fired token
            // returns the zeroed group result; the post-map `check_stop`
            // propagates `Error::Cancelled` before the scatter consumes it.
            if crate::error::check_stop(stop).is_err() {
                let gy = group_idx / xsize_groups;
                let gx = group_idx % xsize_groups;
                let start_bx = gx * GROUP_DIM_IN_BLOCKS;
                let start_by = gy * GROUP_DIM_IN_BLOCKS;
                let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
                let end_by = (start_by + GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
                return GroupTransformResult::new(
                    start_bx,
                    start_by,
                    end_bx - start_bx,
                    end_by - start_by,
                );
            }
            let gy = group_idx / xsize_groups;
            let gx = group_idx % xsize_groups;
            let start_bx = gx * GROUP_DIM_IN_BLOCKS;
            let start_by = gy * GROUP_DIM_IN_BLOCKS;
            let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
            let end_by = (start_by + GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
            let width = end_bx - start_bx;
            let height = end_by - start_by;

            let mut result = GroupTransformResult::new(start_bx, start_by, width, height);
            self.transform_blocks_into_with_rdoq(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                params,
                quant_field_ro,
                cfl_map,
                ac_strategy,
                start_by,
                end_by,
                start_bx,
                end_bx,
                ac_rdoq,
                &mut result,
                cache,
                None,
            );
            // W44-27 parity: flush worker thread's AdjustQuantBlockAC firing
            // counts to the global aggregate before this rayon task returns,
            // matching the sibling `transform_and_quantize` invariant. Without
            // this, the main-thread emit_and_reset would see only the main
            // thread's contributions on rayon-parallel callers.
            #[cfg(feature = "investigate-adjust-quant-block-ac")]
            super::aqba_diag::flush_tl_to_global();
            // SA-A (2026-05-24): also flush per-block dump TLS to global.
            #[cfg(feature = "investigate-adjust-quant-block-ac")]
            super::aqba_diag::flush_tl_perblock_public();
            result
        });

        // Merge phase: apply quant_adjustments serially (in group order) and
        // scatter each group's output into `out`. This preserves the exact
        // post-merge state of `quant_field` and `out` from the sequential
        // version — see the function doc-comment for the disjoint-indices
        // argument.
        for result in group_results {
            for &(idx, val) in &result.quant_adjustments {
                quant_field[idx] = val;
            }
            result.scatter_into(out, xsize_blocks);
        }
    }
}

#[cfg(test)]
mod budget_tests {
    use super::TransformOutput;
    use crate::budget::MemoryBudget;

    // Per-channel bytes formula mirrored from `TransformOutput::new`.
    fn one_transform_output_bytes(xb: usize, yb: usize) -> u64 {
        (xb as u64) * (yb as u64) * (265 * 3)
    }

    /// The perceptual loop (`perceptual_loop.rs` / `ssim2_loop.rs` /
    /// `zensim_loop.rs`) allocates a scratch `TransformOutput` that is
    /// dropped before the base-encode `TransformOutput` is built — the two
    /// never coexist in real memory. Before the RAII fix, `new` reserved
    /// the ~149 MB (at 12 MP) **permanently**, so the second
    /// `TransformOutput` was charged against a budget the first one's
    /// already-freed bytes still occupied — a chunk of the 12 MP HDR
    /// 2 GiB-cap overrun. This pins the release-on-drop contract: a budget
    /// sized for one-and-a-half `TransformOutput`s must admit a second one
    /// once the first drops.
    #[test]
    fn transform_output_reservation_released_on_drop() {
        let (xb, yb) = (64usize, 64usize); // 4096 blocks
        let one = one_transform_output_bytes(xb, yb);
        let budget = MemoryBudget::new(one + one / 2); // fits one, not two
        {
            let _t1 = TransformOutput::new(xb, yb, Some(&budget)).expect("first fits");
            assert!(budget.used() >= one, "first reservation must be charged");
        }
        // _t1 dropped: its RAII guard releases the reservation.
        assert_eq!(budget.used(), 0, "drop must release the reservation");
        let _t2 = TransformOutput::new(xb, yb, Some(&budget))
            .expect("second TransformOutput must fit after the first is dropped");
    }

    /// Inverse guard: two *simultaneously live* `TransformOutput`s still
    /// exceed a 1.5× cap — proves the guard tracks real peak (the fix did
    /// not simply stop charging the reservation).
    #[test]
    fn transform_output_two_live_still_exceed_cap() {
        let (xb, yb) = (64usize, 64usize);
        let one = one_transform_output_bytes(xb, yb);
        let budget = MemoryBudget::new(one + one / 2);
        let _t1 = TransformOutput::new(xb, yb, Some(&budget)).expect("first fits");
        let r2 = TransformOutput::new(xb, yb, Some(&budget));
        assert!(
            r2.is_err(),
            "two concurrently-live TransformOutputs must exceed a 1.5x cap"
        );
    }
}

#[cfg(all(test, feature = "adaptive-rdo"))]
#[test]
fn adaptive_source_dct_round_trips_through_native_inverse() {
    use super::ac_strategy::{COVERED_X, COVERED_Y, NUM_RAW_STRATEGIES, apply_idct_for_strategy};
    // The adaptive path shares the native forward transforms; every VarDCT
    // geometry must invert through the native inverse with the same layout.
    for raw in 0..NUM_RAW_STRATEGIES as u8 {
        let (w, h) = (COVERED_X[raw as usize] * 8, COVERED_Y[raw as usize] * 8);
        let stride = w + 13;
        let plane: Vec<f32> = (0..stride * h)
            .map(|i| ((i * 37 + (i / stride) * 11) % 97) as f32 / 97.0 - 0.4)
            .collect();
        let mut coeffs = vec![0.0f32; w * h];
        let mut pixels = vec![0.0f32; w * h];
        let mut native = vec![0.0f32; w * h];
        SourceDct::ADAPTIVE.apply(&plane, stride, 0, 0, raw, &mut coeffs);
        VarDctEncoder::apply_dct(&plane, stride, 0, 0, raw, &mut native, false);
        assert_eq!(coeffs, native, "raw={raw}");
        apply_idct_for_strategy(raw, &coeffs, &mut pixels, false);
        let err = pixels
            .iter()
            .enumerate()
            .map(|(i, v)| (v - plane[(i / w) * stride + i % w]).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-5, "raw={raw} {w}x{h} round-trip error {err:e}");
    }
}
