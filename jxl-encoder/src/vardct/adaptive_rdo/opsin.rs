// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

/// The visible, strided XYB input of an ExtraSlow frame decision.
#[derive(Clone, Copy)]
pub(in crate::vardct) struct Opsin<'a> {
    planes: [&'a [f32]; 3],
    pub(super) width: usize,
    pub(super) height: usize,
    stride: usize,
}

impl<'a> Opsin<'a> {
    pub(in crate::vardct) fn new(
        planes: [&'a [f32]; 3],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Self {
        assert!(width > 0 && height > 0 && stride >= width);
        assert!(planes.iter().all(|plane| plane.len() >= stride * height));
        Self {
            planes,
            width,
            height,
            stride,
        }
    }

    #[inline]
    pub(super) fn row(self, channel: usize, y: usize) -> &'a [f32] {
        let start = y.min(self.height - 1) * self.stride;
        &self.planes[channel][start..start + self.width]
    }

    pub(super) fn stride(self) -> usize {
        self.stride
    }

    pub(super) fn plane(self, channel: usize) -> &'a [f32] {
        self.planes[channel]
    }
}
