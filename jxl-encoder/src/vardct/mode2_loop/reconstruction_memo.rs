// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Retain the accepted frame before the loop filters. A trial inverse-
//! transforms its dirty blocks and takes the unchanged crop halo from the
//! memo. The candidate's filters and metric still run on the complete ROI.

use super::super::common::BLOCK_DIM;
use super::super::epf;
use super::super::patches::add_patches_in_rect;
use super::super::reconstruct::{
    gab_smooth_visible, normalize_metric_rgb, reconstruct_xyb_into, xyb_to_linear_rgb_planar,
};
use super::crop::LocalCropBuffers;
use super::ssim2_checkpoint::{Rect, Region};
use super::state::{FrameState, Mode2Context};
use crate::budget::{BudgetGuard, MemoryBudget};
use crate::error::{Error, Result};

pub(super) struct ReconstructionMemo {
    raw: [Vec<f32>; 3],
    stride: usize,
    origin: (usize, usize),
    frame_stride: usize,
    tight_filter: bool,
    _budget: BudgetGuard,
}

pub(super) struct PendingReconstruction {
    pixels: [Vec<f32>; 3],
    rect: Rect,
}

impl ReconstructionMemo {
    pub(super) fn start(
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
    ) -> Result<(Option<Self>, [Vec<f32>; 3])> {
        Self::start_with_default(ctx, state, false)
    }

    pub(super) fn start_with_default(
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        default_tile: bool,
    ) -> Result<(Option<Self>, [Vec<f32>; 3])> {
        let option = std::env::var_os("IMAZEN_JXLRDO_TRANSFORM_MEMO");
        let tight_filter = if default_tile && ctx.patches_data.is_some() {
            true
        } else {
            match option.as_deref().and_then(std::ffi::OsStr::to_str) {
                Some("prefilter-v1") => false,
                Some("filter-tile-v1") => true,
                None if default_tile => true,
                _ => return Ok((None, ctx.render_metric_frame(state)?)),
            }
        };
        let _budget = match MemoryBudget::reserve_opt(
            ctx.encoder.budget.as_ref(),
            ctx.padded_n as u64 * (3 * size_of::<f32>()) as u64,
        ) {
            Ok(guard) => guard,
            Err(Error::AllocationLimit { .. }) => {
                return Ok((None, ctx.render_metric_frame(state)?));
            }
            Err(err) => return Err(err),
        };
        let raw = ctx.unfiltered_frame(state);
        let metric = ctx.metric_frame_from_unfiltered(state, raw.clone())?;
        Ok((
            Some(Self {
                raw,
                stride: ctx.padded_width,
                origin: (0, 0),
                frame_stride: ctx.padded_width,
                tight_filter,
                _budget,
            }),
            metric,
        ))
    }

    #[cfg(feature = "adaptive-rdo")]
    pub(super) fn fork(
        &self,
        rect: Rect,
        budget: Option<&alloc::sync::Arc<MemoryBudget>>,
    ) -> Result<Self> {
        let _budget =
            MemoryBudget::reserve_opt(budget, (rect.width() * rect.height() * 12) as u64)?;
        Ok(Self {
            raw: self.copy(rect),
            stride: rect.width(),
            origin: (rect.x0, rect.y0),
            frame_stride: self.frame_stride,
            tight_filter: self.tight_filter,
            _budget,
        })
    }

    fn copy(&self, rect: Rect) -> [Vec<f32>; 3] {
        let (x, y) = self.origin;
        copy_rect(
            self.raw.each_ref().map(Vec::as_slice),
            self.stride,
            Rect {
                x0: rect.x0 - x,
                y0: rect.y0 - y,
                x1: rect.x1 - x,
                y1: rect.y1 - y,
            },
        )
    }

    pub(super) fn draw(
        &self,
        crop: &mut LocalCropBuffers,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        (x0, y0, x1, y1): (usize, usize, usize, usize),
        metric: Rect,
    ) -> Result<PendingReconstruction> {
        self.draw_region(crop, ctx, state, (x0, y0, x1, y1), metric, true)
            .map(|patch| patch.expect("capture requested"))
    }

    pub(super) fn draw_region(
        &self,
        crop: &mut LocalCropBuffers,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        (x0, y0, x1, y1): (usize, usize, usize, usize),
        metric: Rect,
        capture: bool,
    ) -> Result<Option<PendingReconstruction>> {
        let geom = crop.geom;
        let stride = geom.bw() * BLOCK_DIM;
        let footprint = Rect {
            x0: geom.cbx0 * BLOCK_DIM,
            y0: geom.cby0 * BLOCK_DIM,
            x1: geom.cbx1 * BLOCK_DIM,
            y1: geom.cby1 * BLOCK_DIM,
        };
        let mut raw = self.copy(footprint);
        let bounds = [
            x0 - geom.cbx0,
            y0 - geom.cby0,
            x1 - geom.cbx0,
            y1 - geom.cby0,
        ];
        let smooth = state
            .params
            .dc_adaptive_smoothing(ctx.encoder.resolved_improvements.dc_adaptive_smoothing);
        reconstruct_xyb_into(
            &crop.sub_qdc,
            &crop.sub_qac,
            state.params,
            &crop.sub_qf,
            &crop.sub_cfl,
            &crop.sub_acs,
            geom.bw(),
            geom.bh(),
            smooth,
            ctx.encoder.profile.quant_weights_libjxl,
            ctx.encoder.profile.dct_pass_order_libjxl,
            bounds,
            &mut raw,
        );
        let [rx0, ry0, rx1, ry1] = bounds.map(|block| block * BLOCK_DIM);
        let pending = capture.then(|| PendingReconstruction {
            pixels: copy_rect(
                raw.each_ref().map(Vec::as_slice),
                stride,
                Rect {
                    x0: rx0,
                    y0: ry0,
                    x1: rx1,
                    y1: ry1,
                },
            ),
            rect: Rect {
                x0: x0 * BLOCK_DIM,
                y0: y0 * BLOCK_DIM,
                x1: x1 * BLOCK_DIM,
                y1: y1 * BLOCK_DIM,
            },
        });
        if self.tight_filter {
            filter_metric_tile(crop, ctx, state, footprint, metric, raw)?;
        } else {
            crop.finish_linear(
                ctx.encoder,
                state.params,
                None,
                ctx.patches_data,
                self.frame_stride,
                raw,
            )?;
        }
        if ctx.trace {
            let roi = crop.metric_region(metric)?;
            let start = Rect::full(metric.width(), metric.height());
            let cached = copy_rect(roi.pixels, roi.stride, start);
            let fresh = crop.reconstruct_unfiltered(ctx.encoder, state.params, smooth);
            crop.finish_linear(
                ctx.encoder,
                state.params,
                None,
                ctx.patches_data,
                self.frame_stride,
                fresh,
            )?;
            let fresh = crop.metric_region(metric)?;
            for (predicted, plane) in cached.iter().zip(fresh.pixels) {
                for (y, row) in predicted.chunks_exact(metric.width()).enumerate() {
                    let offset = y * fresh.stride;
                    if row
                        .iter()
                        .zip(&plane[offset..offset + metric.width()])
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                    {
                        return Err(Error::InvalidInput(format!(
                            "transform memo disagrees with full crop at row {} of {metric:?}",
                            y
                        )));
                    }
                }
            }
        }
        Ok(pending)
    }

    pub(super) fn keep(&mut self, pending: PendingReconstruction) {
        let rect = pending.rect;
        let (x0, y0) = self.origin;
        for (frame, patch) in self.raw.iter_mut().zip(pending.pixels) {
            for (y, row) in (rect.y0..rect.y1).zip(patch.chunks_exact(rect.width())) {
                let offset = (y - y0) * self.stride + rect.x0 - x0;
                frame[offset..offset + rect.width()].copy_from_slice(row);
            }
        }
    }

    /// Refilter a region after committing all its contributing AC groups.
    /// The raw samples and transform-owner sigma values are already current.
    pub(super) fn refilter(
        &self,
        ctx: &Mode2Context<'_>,
        state: &FrameState<'_>,
        sigma: Option<&[f32]>,
        metric: Rect,
        pixels: &mut [Vec<f32>; 3],
    ) -> Result<usize> {
        let halo = usize::from(ctx.encoder.enable_gaborish || sigma.is_some());
        let blocks = Rect {
            x0: (metric.x0 / BLOCK_DIM).saturating_sub(halo),
            y0: (metric.y0 / BLOCK_DIM).saturating_sub(halo),
            x1: (metric.x1.div_ceil(BLOCK_DIM) + halo).min(ctx.xsize_blocks),
            y1: (metric.y1.div_ceil(BLOCK_DIM) + halo).min(ctx.ysize_blocks),
        };
        let tile = Rect {
            x0: blocks.x0 * BLOCK_DIM,
            y0: blocks.y0 * BLOCK_DIM,
            x1: blocks.x1 * BLOCK_DIM,
            y1: blocks.y1 * BLOCK_DIM,
        };
        let stride = tile.width();
        let height = tile.height();
        let visible = (
            stride.min(ctx.width - tile.x0),
            height.min(ctx.height - tile.y0),
        );
        let mut planes = self.copy(tile);
        if ctx.encoder.enable_gaborish {
            gab_smooth_visible(&mut planes, stride, height, visible.0, visible.1);
        }
        if let Some(sigma) = sigma {
            let sigma = copy_plane(sigma, ctx.xsize_blocks, blocks);
            epf::apply_epf_banded(
                &mut planes,
                &sigma,
                state.params.epf_iters,
                blocks.width(),
                stride,
                height,
                visible,
                None,
                state.params.epf_sigma,
            )?;
        }
        if let Some(patches) = ctx.patches_data {
            add_patches_in_rect(
                &mut planes,
                stride,
                patches,
                ctx.encoder.distance,
                (tile.x0, tile.y0, visible.0, visible.1),
            );
        }
        let n = stride * height;
        let [mut r, mut g, mut b] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        xyb_to_linear_rgb_planar(
            &planes[0], &planes[1], &planes[2], &mut r, &mut g, &mut b, n,
        );
        normalize_metric_rgb(
            [&mut r, &mut g, &mut b],
            visible.0,
            visible.1,
            stride,
            ctx.encoder.intensity_target,
        );
        let offset = (metric.y0 - tile.y0) * stride + metric.x0 - tile.x0;
        Region {
            pixels: [&r[offset..], &g[offset..], &b[offset..]],
            stride,
            rect: metric,
        }
        .copy_into(pixels, ctx.width);
        Ok(n)
    }
}

/// The frame checkpoint only reads the scored rectangle. Keep one block of
/// input on each edge for gaborish and the EPF stencil, preserving the 8x8
/// phase and slicing the already broadcast transform sigma values.
fn filter_metric_tile(
    crop: &mut LocalCropBuffers,
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    footprint: Rect,
    metric: Rect,
    raw: [Vec<f32>; 3],
) -> Result<()> {
    let geom = crop.geom;
    let stride = geom.bw() * BLOCK_DIM;
    let filtered = ctx.encoder.enable_gaborish || state.params.epf_iters > 0;
    let halo = usize::from(filtered) * BLOCK_DIM;
    let tiles = Rect {
        x0: (metric.x0 - footprint.x0).saturating_sub(halo) / BLOCK_DIM,
        y0: (metric.y0 - footprint.y0).saturating_sub(halo) / BLOCK_DIM,
        x1: (metric.x1 - footprint.x0 + halo)
            .div_ceil(BLOCK_DIM)
            .min(geom.bw()),
        y1: (metric.y1 - footprint.y0 + halo)
            .div_ceil(BLOCK_DIM)
            .min(geom.bh()),
    };
    if tiles.width() == geom.bw() && tiles.height() == geom.bh() {
        crop.finish_linear(
            ctx.encoder,
            state.params,
            None,
            ctx.patches_data,
            ctx.padded_width,
            raw,
        )?;
        return Ok(());
    }
    let tile = Rect {
        x0: tiles.x0 * BLOCK_DIM,
        y0: tiles.y0 * BLOCK_DIM,
        x1: tiles.x1 * BLOCK_DIM,
        y1: tiles.y1 * BLOCK_DIM,
    };
    let visible = (
        (geom.pw - tile.x0).min(tile.width()),
        (geom.ph - tile.y0).min(tile.height()),
    );
    let mut planes = copy_rect(raw.each_ref().map(Vec::as_slice), stride, tile);
    drop(raw);
    if ctx.encoder.enable_gaborish {
        gab_smooth_visible(
            &mut planes,
            tile.width(),
            tile.height(),
            visible.0,
            visible.1,
        );
    }
    let params = &*state.params;
    if params.epf_iters > 0 {
        let sigma = epf::compute_inv_sigma_map_with_sigma(
            &crop.sub_qf,
            &crop.sub_sharp,
            params.scale,
            geom.bw(),
            geom.bh(),
            &crop.sub_acs,
            params.epf_sigma,
        );
        let sigma = copy_plane(&sigma, geom.bw(), tiles);
        epf::apply_epf_banded(
            &mut planes,
            &sigma,
            params.epf_iters,
            tiles.width(),
            tile.width(),
            tile.height(),
            visible,
            None,
            params.epf_sigma,
        )?;
    }
    if let Some(patches) = ctx.patches_data {
        add_patches_in_rect(
            &mut planes,
            tile.width(),
            patches,
            ctx.encoder.distance,
            (
                footprint.x0 + tile.x0,
                footprint.y0 + tile.y0,
                visible.0,
                visible.1,
            ),
        );
    }
    for (row, y) in (tile.y0..tile.y0 + visible.1).enumerate() {
        let w = tile.width();
        let src = row * w..(row + 1) * w;
        let dst = y * stride + tile.x0..y * stride + tile.x1;
        let r = &mut crop.recon_r[dst.clone()];
        let g = &mut crop.recon_g[dst.clone()];
        let b = &mut crop.recon_b[dst];
        xyb_to_linear_rgb_planar(
            &planes[0][src.clone()],
            &planes[1][src.clone()],
            &planes[2][src],
            r,
            g,
            b,
            w,
        );
        normalize_metric_rgb([r, g, b], visible.0, 1, w, ctx.encoder.intensity_target);
    }
    Ok(())
}

fn copy_rect(planes: [&[f32]; 3], stride: usize, rect: Rect) -> [Vec<f32>; 3] {
    planes.map(|plane| copy_plane(plane, stride, rect))
}

fn copy_plane(plane: &[f32], stride: usize, rect: Rect) -> Vec<f32> {
    let mut pixels = Vec::with_capacity(rect.width() * rect.height());
    for y in rect.y0..rect.y1 {
        let offset = y * stride + rect.x0;
        pixels.extend_from_slice(&plane[offset..offset + rect.width()]);
    }
    pixels
}
