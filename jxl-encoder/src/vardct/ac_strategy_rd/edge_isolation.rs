// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Keep strong, isolated one-pixel borders in a single row or column of
//! VarDCT blocks. The decision only restricts transform geometry.

use super::super::common::BLOCK_DIM;

pub(in crate::vardct) struct EdgeIsolation {
    blocks: (usize, usize),
    top: Vec<bool>,
    bottom: Vec<bool>,
    left: Vec<bool>,
    right: Vec<bool>,
}

impl EdgeIsolation {
    pub(in crate::vardct) fn from_env(
        eligible: bool,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
    ) -> Option<Self> {
        if !eligible
            || !std::env::var_os("IMAZEN_JXLRDO_EDGE_LAYOUT").is_some_and(|s| s == "isolated-v1")
        {
            return None;
        }
        Self::detect(linear_rgb, width, height)
    }

    fn detect(rgb: &[f32], w: usize, h: usize) -> Option<Self> {
        if w < 4 || h < 4 {
            return None;
        }
        let luma = |x, y| {
            let i = (y * w + x) * 3;
            0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2]
        };
        let mask = Self {
            blocks: (w.div_ceil(BLOCK_DIM), h.div_ceil(BLOCK_DIM)),
            top: edge_segments(w, luma),
            bottom: edge_segments(w, |along, inward| luma(along, h - 1 - inward)),
            left: edge_segments(h, |along, inward| luma(inward, along)),
            right: edge_segments(h, |along, inward| luma(w - 1 - inward, along)),
        };
        let found = [&mask.top, &mask.bottom, &mask.left, &mask.right]
            .into_iter()
            .any(|side| side.iter().any(|&isolate| isolate));
        found.then_some(mask)
    }

    pub(in crate::vardct) fn excludes(&self, x: usize, y: usize, w: usize, h: usize) -> bool {
        let (xb, yb) = self.blocks;
        let spans =
            |side: &[bool], start, count| side[start..start + count].iter().any(|&isolate| isolate);
        (h > 1
            && ((y == 0 && spans(&self.top, x, w)) || (y + h == yb && spans(&self.bottom, x, w))))
            || (w > 1
                && ((x == 0 && spans(&self.left, y, h))
                    || (x + w == xb && spans(&self.right, y, h))))
    }
}

fn edge_segments(length: usize, sample: impl Fn(usize, usize) -> f32) -> Vec<bool> {
    (0..length)
        .step_by(BLOCK_DIM)
        .map(|start| {
            let end = (start + BLOCK_DIM).min(length);
            let mut edge = 0.0f32;
            let mut abs_edge = 0.0f32;
            let mut interior = 0.0f32;
            for along in start..end {
                let d = sample(along, 1) - sample(along, 0);
                edge += d;
                abs_edge += d.abs();
                interior += (sample(along, 2) - sample(along, 1)).abs()
                    + (sample(along, 3) - sample(along, 2)).abs();
            }
            // Test an isolated coherent edge in normalized linear RGB luma.
            // These are the cutoffs of the private layout experiment.
            edge.abs() >= 0.04 * (end - start) as f32
                && edge.abs() >= 0.75 * abs_edge
                && edge.abs() >= 4.0 * interior
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strong_border_does_not_restrict_parallel_or_interior_transforms() {
        let (w, h) = (73, 65);
        let mut rgb = vec![0.8; w * h * 3];
        assert!(EdgeIsolation::detect(&rgb, w, h).is_none());
        rgb[..w * 3].fill(0.02);
        let border = EdgeIsolation::detect(&rgb, w, h).unwrap();
        assert!(border.excludes(0, 0, 8, 4));
        assert!(border.excludes(8, 0, 2, 2));
        assert!(!border.excludes(0, 0, 8, 1));
        assert!(!border.excludes(0, 1, 8, 4));
        for y in 0..h {
            rgb[y * w * 3..y * w * 3 + 3].fill(0.02);
        }
        let corner = EdgeIsolation::detect(&rgb, w, h).unwrap();
        assert!(corner.excludes(0, 1, 2, 4));
        assert!(!corner.excludes(0, 1, 1, 4));
        assert!(!corner.excludes(2, 1, 2, 4));
    }
}
