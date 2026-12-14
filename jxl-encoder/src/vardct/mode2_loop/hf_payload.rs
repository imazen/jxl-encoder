// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Alternative HF payloads for a single closed VarDCT transform. Preserve the
//! quantizer and all LF levels. Chroma can rely on the decoder's CfL prediction
//! and each proposal goes through ordinary group tokenization and reconstruction.

use super::super::ac_trellis::{GroupRect, GroupTrellisOut, scatter_and_count_nz};
use super::super::common::{BLOCK_DIM, DCT_BLOCK_SIZE};
use super::super::transform::{GroupTransformResult, TransformOutput};

/// Two fixed-QF cuts on an incumbent transform. Distances are normalized
/// by the transform's LLF rectangle, including for rectangular transforms.
#[derive(Clone, Copy)]
pub(super) enum TailCut {
    WeakTail,
    OuterBand,
}

impl TailCut {
    fn removes(self, value: i32, x: usize, y: usize, cx: usize, cy: usize) -> bool {
        let distance = x * cy + y * cx;
        match self {
            Self::WeakTail => value.unsigned_abs() == 1 && distance >= 2 * cx * cy,
            Self::OuterBand => value != 0 && distance >= 4 * cx * cy,
        }
    }

    /// Read and write the same coefficient slots as group tokenization.
    /// DC, quantizers and layout are outside the returned AC edit.
    pub(super) fn propose(
        self,
        rect: GroupRect,
        source: &TransformOutput,
    ) -> Option<GroupTrellisOut> {
        let GroupRect { x: bx, y: by, w, h } = rect;
        let (cx, cy) = (w.max(h), w.min(h));
        let (width, height) = (cx * BLOCK_DIM, cy * BLOCK_DIM);
        let transpose = h > w;
        let mut coefficients = vec![0; width * height];
        let mut counts = vec![0; w * h];
        let mut out = GroupTrellisOut {
            rect,
            quant_ac: core::array::from_fn(|_| vec![[0; DCT_BLOCK_SIZE]; w * h]),
            nzeros: core::array::from_fn(|_| vec![0; w * h]),
            raw_nzeros: core::array::from_fn(|_| vec![0; w * h]),
        };
        let mut removed = false;
        for c in 0..3 {
            for (y, row) in coefficients.chunks_exact_mut(width).enumerate() {
                for (x, value) in row.iter_mut().enumerate() {
                    let (dx, dy) = if transpose {
                        (y / BLOCK_DIM, x / BLOCK_DIM)
                    } else {
                        (x / BLOCK_DIM, y / BLOCK_DIM)
                    };
                    let i = (y % BLOCK_DIM) * BLOCK_DIM + x % BLOCK_DIM;
                    let stock = source.quant_ac[c][by + dy][bx + dx][i];
                    let cut = self.removes(stock, x, y, cx, cy);
                    *value = if cut { 0 } else { stock };
                    removed |= cut;
                }
            }
            scatter_and_count_nz(
                &coefficients,
                w,
                h,
                cx,
                cy,
                width,
                height,
                transpose,
                0,
                0,
                w,
                &mut out.quant_ac[c],
                &mut out.nzeros[c],
                &mut out.raw_nzeros[c],
                &mut counts,
            );
        }
        removed.then_some(out)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Payload {
    Full,
    CflOnly,
    LfOnly,
    NearLf,
}

impl Payload {
    pub(super) fn alternatives(
        source: &GroupTransformResult,
        search_band: bool,
    ) -> impl Iterator<Item = Self> {
        let luma = source.raw_nzeros[1][0] != 0;
        let chroma = source.raw_nzeros[0][0] != 0 || source.raw_nzeros[2][0] != 0;
        [
            (luma && chroma).then_some(Self::CflOnly),
            (luma || chroma).then_some(Self::LfOnly),
            (search_band && (luma || chroma)).then_some(Self::NearLf),
        ]
        .into_iter()
        .flatten()
    }

    pub(super) fn levels(self, source: &GroupTransformResult) -> Option<GroupTransformResult> {
        let mut result = GroupTransformResult::new(
            source.start_bx,
            source.start_by,
            source.width,
            source.height,
        );
        for c in 0..3 {
            result.quant_dc[c].copy_from_slice(&source.quant_dc[c]);
            result.float_dc[c].copy_from_slice(&source.float_dc[c]);
            if matches!(self, Self::Full) || (matches!(self, Self::CflOnly) && c == 1) {
                result.quant_ac[c].copy_from_slice(&source.quant_ac[c]);
                result.nzeros[c].copy_from_slice(&source.nzeros[c]);
                result.raw_nzeros[c].copy_from_slice(&source.raw_nzeros[c]);
            }
        }
        if matches!(self, Self::NearLf) && !retain_near_lf(source, &mut result) {
            return None;
        }
        Some(result)
    }
}

/// Keep the first horizontal and vertical frequencies bordering the LLF
/// rectangle. Retain the same frequency support in all channels so that CfL
/// acts on the same Y levels at every retained chroma position.
fn retain_near_lf(source: &GroupTransformResult, result: &mut GroupTransformResult) -> bool {
    let (w, h) = (source.width, source.height);
    let (cx, cy) = (w.max(h), w.min(h));
    let (block_width, block_height) = (cx * BLOCK_DIM, cy * BLOCK_DIM);
    let transpose = h > w;
    let mut coefficients = vec![0; w * h * DCT_BLOCK_SIZE];
    let mut counts = vec![0; w * h];
    let mut original = 0u32;
    let mut retained = 0u32;
    for c in 0..3 {
        for y in 0..=cy {
            for x in 0..=cx {
                let (bx, by) = if transpose {
                    (y / BLOCK_DIM, x / BLOCK_DIM)
                } else {
                    (x / BLOCK_DIM, y / BLOCK_DIM)
                };
                let i = (y % BLOCK_DIM) * BLOCK_DIM + x % BLOCK_DIM;
                coefficients[y * block_width + x] = source.quant_ac[c][by * w + bx][i];
            }
        }
        scatter_and_count_nz(
            &coefficients,
            w,
            h,
            cx,
            cy,
            block_width,
            block_height,
            transpose,
            0,
            0,
            w,
            &mut result.quant_ac[c],
            &mut result.nzeros[c],
            &mut result.raw_nzeros[c],
            &mut counts,
        );
        original += u32::from(source.raw_nzeros[c][0]);
        retained += u32::from(result.raw_nzeros[c][0]);
    }
    // The undeleted and LF-only cases have already been tested.
    retained > 0 && retained < original
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_cut_preserves_llf_and_counts_rectangular_slots() {
        for (w, h) in [(8, 4), (4, 8)] {
            let rect = GroupRect { x: 2, y: 1, w, h };
            let mut source = TransformOutput::new(w + rect.x, h + rect.y, None).unwrap();
            let (cx, cy) = (w.max(h), w.min(h));
            let position = |x: usize, y: usize| {
                let (sx, sy) = if h > w {
                    (y / BLOCK_DIM, x / BLOCK_DIM)
                } else {
                    (x / BLOCK_DIM, y / BLOCK_DIM)
                };
                let i = (y % BLOCK_DIM) * BLOCK_DIM + x % BLOCK_DIM;
                (sx, sy, i)
            };
            let values = [(1, 1, -1), (cx, 0, 1), (2 * cx, 0, -1), (3 * cx, cy, 2)];
            for &(x, y, v) in &values {
                let (sx, sy, i) = position(x, y);
                source.quant_ac[1][rect.y + sy][rect.x + sx][i] = v;
            }
            let weak = TailCut::WeakTail.propose(rect, &source).unwrap();
            let band = TailCut::OuterBand.propose(rect, &source).unwrap();
            for ((x, y, _), weak_expected, band_expected) in [
                (values[0], -1, -1),
                (values[1], 1, 1),
                (values[2], 0, -1),
                (values[3], 2, 0),
            ] {
                let (sx, sy, i) = position(x, y);
                assert_eq!(weak.quant_ac[1][sy * w + sx][i], weak_expected);
                assert_eq!(band.quant_ac[1][sy * w + sx][i], band_expected);
            }
            assert_eq!(weak.raw_nzeros[1][0], 2);
            assert_eq!(band.raw_nzeros[1][0], 2);
        }
    }
}
