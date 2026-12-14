// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Local crop geometry, reconstruction scratch, and bit-cost / DC pricing helpers for Mode 2.

use alloc::vec;
use alloc::vec::Vec;

use super::super::ac_context::{BlockCtxMap, compute_block_ctx_map};
use super::super::ac_group::{collect_ac_coefficients_into, predict_from_top_and_left};
use super::super::ac_strategy::AcStrategyMap;
use super::super::ac_trellis::AnsCostTable;
use super::super::chroma_from_luma::CflMap;
use super::super::coeff_order::{
    compute_custom_orders_with_tuning, count_zero_coefficients, get_custom_order,
};
use super::super::common::{
    BLOCK_DIM, DCT_BLOCK_SIZE, GROUP_DIM_IN_BLOCKS, TILE_DIM_IN_BLOCKS, div_ceil,
};
use super::super::encoder::VarDctEncoder;
use super::super::epf;
use super::super::frame::DistanceParams;
use super::super::patches::{PatchesData, add_patches_in_rect};
use super::super::rdo_oracle::CropObjective;
use super::super::reconstruct::{
    gab_smooth_visible, normalize_metric_rgb, reconstruct_xyb, xyb_to_linear_rgb_planar,
};
use super::super::ssim2_adjoint::{
    DcEntropyModel, build_ans_cost_and_bits, dc_residual_bits, gather_flat_block,
};
use super::super::ssim2_rdo::{Ssim2Ref, Ssim2Scratch};
use super::super::transform::{GroupTransformResult, TransformOutput};
use super::super::tuning_policy::Ssim2TuneKnobs;
use super::ssim2_checkpoint::{Rect as PixelRect, Region};
use super::state::{FrameState, Mode2Context};
use crate::entropy_coding::token::Token;
use crate::error::{Error, Result};

/// Lightweight local crop descriptor aligned to 8-block (64 px) tile boundaries
/// so `CflMap` tiles map 1-to-1 and no multi-block transform straddles a crop edge.
#[derive(Clone, Copy, Debug)]
pub(super) struct CropGeom {
    pub(super) cbx0: usize,
    pub(super) cby0: usize,
    pub(super) cbx1: usize,
    pub(super) cby1: usize,
    /// Visible pixel origin and dimensions within the full image.
    px0: usize,
    py0: usize,
    pub(super) pw: usize,
    pub(super) ph: usize,
}

impl CropGeom {
    pub(super) fn from_site(
        acs: &AcStrategyMap,
        sx: usize,
        sy: usize,
        sw: usize,
        sh: usize,
        halo_blocks: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        width: usize,
        height: usize,
    ) -> Self {
        // Crop-local metrics require enough extent for the full scale pyramid.
        Self::aligned(
            acs,
            (sx, sy, sx + sw, sy + sh),
            halo_blocks,
            (xsize_blocks, ysize_blocks),
            (width, height),
            16,
        )
    }

    fn aligned(
        acs: &AcStrategyMap,
        (sx, sy, sx1, sy1): (usize, usize, usize, usize),
        halo_blocks: usize,
        (xsize_blocks, ysize_blocks): (usize, usize),
        (width, height): (usize, usize),
        min_blocks: usize,
    ) -> Self {
        let mut x0 = sx.saturating_sub(halo_blocks) & !7;
        let mut y0 = sy.saturating_sub(halo_blocks) & !7;
        let mut x1 = (sx1 + halo_blocks).min(xsize_blocks);
        let mut y1 = (sy1 + halo_blocks).min(ysize_blocks);
        if x1 - x0 < min_blocks && xsize_blocks >= min_blocks {
            let need = min_blocks - (x1 - x0);
            let add_r = (need / 2).min(xsize_blocks - x1);
            x1 += add_r;
            let rem = min_blocks.saturating_sub(x1 - x0);
            x0 = x0.saturating_sub(rem) & !7;
            if x1 - x0 < min_blocks {
                x1 = (x0 + min_blocks).min(xsize_blocks);
            }
        }
        if y1 - y0 < min_blocks && ysize_blocks >= min_blocks {
            let need = min_blocks - (y1 - y0);
            let add_b = (need / 2).min(ysize_blocks - y1);
            y1 += add_b;
            let rem = min_blocks.saturating_sub(y1 - y0);
            y0 = y0.saturating_sub(rem) & !7;
            if y1 - y0 < min_blocks {
                y1 = (y0 + min_blocks).min(ysize_blocks);
            }
        }

        // Expand bounds until no transform in `acs` straddles any edge of `[x0..x1, y0..y1]`.
        loop {
            let mut changed = false;
            // Scan a small band around current edges (max transform span is 16 blocks).
            let scan_y0 = y0.saturating_sub(16);
            let scan_y1 = (y1 + 16).min(ysize_blocks);
            let scan_x0 = x0.saturating_sub(16);
            let scan_x1 = (x1 + 16).min(xsize_blocks);
            for by in scan_y0..scan_y1 {
                for bx in scan_x0..scan_x1 {
                    if !acs.is_first(bx, by) {
                        continue;
                    }
                    let tx1 = bx + acs.covered_blocks_x(bx, by);
                    let ty1 = by + acs.covered_blocks_y(bx, by);
                    let overlaps = tx1 > x0 && bx < x1 && ty1 > y0 && by < y1;
                    if !overlaps {
                        continue;
                    }
                    if bx < x0 {
                        x0 = bx & !7;
                        changed = true;
                    }
                    if by < y0 {
                        y0 = by & !7;
                        changed = true;
                    }
                    if tx1 > x1 {
                        x1 = tx1.min(xsize_blocks);
                        changed = true;
                    }
                    if ty1 > y1 {
                        y1 = ty1.min(ysize_blocks);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let px0 = x0 * BLOCK_DIM;
        let py0 = y0 * BLOCK_DIM;
        let pw = (x1 * BLOCK_DIM).min(width).saturating_sub(px0).max(1);
        let ph = (y1 * BLOCK_DIM).min(height).saturating_sub(py0).max(1);
        Self {
            cbx0: x0,
            cby0: y0,
            cbx1: x1,
            cby1: y1,
            px0,
            py0,
            pw,
            ph,
        }
    }

    pub(super) fn bw(&self) -> usize {
        self.cbx1 - self.cbx0
    }
    pub(super) fn bh(&self) -> usize {
        self.cby1 - self.cby0
    }
    pub(super) fn area_share(&self, full_w: usize, full_h: usize) -> f64 {
        (full_w * full_h) as f64 / (self.pw * self.ph).max(1) as f64
    }
}

pub(super) fn affected_blocks(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    low: (usize, usize),
    high: (usize, usize),
) -> (usize, usize, usize, usize) {
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    if state
        .params
        .dc_adaptive_smoothing(ctx.encoder.resolved_improvements.dc_adaptive_smoothing)
    {
        expand_to_transforms(
            state.ac_strategy,
            low.0.saturating_sub(1),
            low.1.saturating_sub(1),
            (high.0 + 1).min(xb),
            (high.1 + 1).min(yb),
            xb,
            yb,
        )
    } else {
        (low.0, low.1, high.0, high.1)
    }
}

pub(super) fn edit_crop(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    low: (usize, usize),
    high: (usize, usize),
) -> CropGeom {
    let (x0, y0, x1, y1) = affected_blocks(ctx, state, low, high);
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    // First include the filters' output footprint and then their input
    // footprint. Every inverse transform intersecting the latter is needed
    // in full, even when its other edge is distant from the edit.
    let halo = if state.params.epf_iters > 0 || ctx.encoder.enable_gaborish {
        2
    } else {
        0
    };
    let (x0, y0, x1, y1) = expand_to_transforms(
        state.ac_strategy,
        x0.saturating_sub(halo),
        y0.saturating_sub(halo),
        (x1 + halo).min(xb),
        (y1 + halo).min(yb),
        xb,
        yb,
    );
    // DC smoothing needs one more block beyond those transform owners.
    let dc_halo = usize::from(
        state
            .params
            .dc_adaptive_smoothing(ctx.encoder.resolved_improvements.dc_adaptive_smoothing),
    );
    CropGeom::from_site(
        state.ac_strategy,
        x0,
        y0,
        x1 - x0,
        y1 - y0,
        dc_halo,
        xb,
        yb,
        ctx.width,
        ctx.height,
    )
}

/// Output footprint affected by an edit to a transform-closed block region.
pub(super) fn affected_metric_rect(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    low: (usize, usize),
    high: (usize, usize),
) -> PixelRect {
    block_metric_rect(ctx, state, affected_blocks(ctx, state, low, high))
}

/// Output footprint of an AC or quant-field edit with fixed DC and layout.
pub(super) fn block_metric_rect(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
) -> PixelRect {
    // Gaborish and the three EPF stencils propagate at most seven pixels.
    let halo = if state.params.epf_iters > 0 || ctx.encoder.enable_gaborish {
        BLOCK_DIM
    } else {
        0
    };
    PixelRect {
        x0: (x0 * BLOCK_DIM).saturating_sub(halo),
        y0: (y0 * BLOCK_DIM).saturating_sub(halo),
        x1: (x1 * BLOCK_DIM + halo).min(ctx.width),
        y1: (y1 * BLOCK_DIM + halo).min(ctx.height),
    }
}

/// Inputs required to reconstruct these output pixels. The frame metric
/// supplies the remaining pyramid pixels and needs no minimum crop extent.
pub(super) fn reconstruction_crop(
    ctx: &Mode2Context<'_>,
    state: &FrameState<'_>,
    rect: PixelRect,
) -> CropGeom {
    let (xb, yb) = (ctx.xsize_blocks, ctx.ysize_blocks);
    let halo = usize::from(state.params.epf_iters > 0 || ctx.encoder.enable_gaborish);
    let block_bounds = expand_to_transforms(
        state.ac_strategy,
        (rect.x0 / BLOCK_DIM).saturating_sub(halo),
        (rect.y0 / BLOCK_DIM).saturating_sub(halo),
        (rect.x1.div_ceil(BLOCK_DIM) + halo).min(xb),
        (rect.y1.div_ceil(BLOCK_DIM) + halo).min(yb),
        xb,
        yb,
    );
    let dc_halo = usize::from(
        state
            .params
            .dc_adaptive_smoothing(ctx.encoder.resolved_improvements.dc_adaptive_smoothing),
    );
    CropGeom::aligned(
        state.ac_strategy,
        block_bounds,
        dc_halo,
        (xb, yb),
        (ctx.width, ctx.height),
        0,
    )
}

/// Extract interleaved + planar linear RGB reference for a crop directly from
/// interleaved frame `linear_rgb` (avoids holding a permanent full-frame planar copy).
pub(super) fn slice_ref_crop(
    linear_rgb: &[f32],
    width: usize,
    geom: CropGeom,
) -> ([Vec<f32>; 3], Vec<f32>) {
    let n = geom.pw * geom.ph;
    let mut pr = Vec::with_capacity(n);
    let mut pg = Vec::with_capacity(n);
    let mut pb = Vec::with_capacity(n);
    let mut inter = Vec::with_capacity(n * 3);
    for dy in 0..geom.ph {
        let row_start = ((geom.py0 + dy) * width + geom.px0) * 3;
        let row_slice = &linear_rgb[row_start..row_start + geom.pw * 3];
        inter.extend_from_slice(row_slice);
        for rgb in row_slice.as_chunks::<3>().0 {
            pr.push(rgb[0]);
            pg.push(rgb[1]);
            pb.push(rgb[2]);
        }
    }
    ([pr, pg, pb], inter)
}

/// Slice a local `CflMap` aligned on 8-block (64 px) tile boundaries.
pub(super) fn slice_cfl_crop(cfl: &CflMap, geom: CropGeom) -> CflMap {
    debug_assert_eq!(geom.cbx0 % TILE_DIM_IN_BLOCKS, 0);
    debug_assert_eq!(geom.cby0 % TILE_DIM_IN_BLOCKS, 0);
    let tx0 = geom.cbx0 / TILE_DIM_IN_BLOCKS;
    let ty0 = geom.cby0 / TILE_DIM_IN_BLOCKS;
    let tw = div_ceil(geom.bw(), TILE_DIM_IN_BLOCKS);
    let th = div_ceil(geom.bh(), TILE_DIM_IN_BLOCKS);
    let mut sub = CflMap::zeros(tw, th);
    for dy in 0..th {
        let sy = (ty0 + dy).min(cfl.ysize_tiles.saturating_sub(1));
        for dx in 0..tw {
            let sx = (tx0 + dx).min(cfl.xsize_tiles.saturating_sub(1));
            let si = sy * cfl.xsize_tiles + sx;
            let di = dy * sub.xsize_tiles + dx;
            sub.ytox[di] = cfl.ytox[si];
            sub.ytob[di] = cfl.ytob[si];
        }
    }
    sub
}

/// Reusable local crop state for fast bit-exact cropped reconstruction (`reconstruct_xyb`
/// + `gab_smooth_visible` + `apply_epf_with_sigma` + `xyb_to_linear_rgb_planar`).
pub(super) struct LocalCropBuffers {
    pub(super) geom: CropGeom,
    pub(super) sub_acs: AcStrategyMap,
    pub(super) sub_qf: Vec<u8>,
    pub(super) sub_sharp: Vec<u8>,
    pub(super) sub_cfl: CflMap,
    pub(super) sub_qdc: [Vec<Vec<i32>>; 3],
    pub(super) sub_qac: [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    pub(super) recon_r: Vec<f32>,
    pub(super) recon_g: Vec<f32>,
    pub(super) recon_b: Vec<f32>,
}

impl LocalCropBuffers {
    /// Read the already rendered pixels in frame coordinates.
    pub(super) fn metric_region(&self, rect: PixelRect) -> Result<Region<'_>> {
        let geom = self.geom;
        let (cx, cy) = (geom.cbx0 * BLOCK_DIM, geom.cby0 * BLOCK_DIM);
        if rect.x0 < cx || rect.y0 < cy || rect.x1 > cx + geom.pw || rect.y1 > cy + geom.ph {
            return Err(Error::InvalidInput(
                "edit escaped the metric reconstruction halo".into(),
            ));
        }
        let stride = geom.bw() * BLOCK_DIM;
        let off = (rect.y0 - cy) * stride + rect.x0 - cx;
        Ok(Region {
            pixels: [
                &self.recon_r[off..],
                &self.recon_g[off..],
                &self.recon_b[off..],
            ],
            stride,
            rect,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_frame(
        geom: CropGeom,
        acs: &AcStrategyMap,
        qf: &[u8],
        sharp: &[u8],
        cfl: &CflMap,
        tout: &TransformOutput,
        xsize_blocks: usize,
    ) -> Self {
        Self::from_levels(
            geom,
            acs,
            qf,
            Some(sharp),
            cfl,
            &tout.quant_dc,
            &tout.quant_ac,
            xsize_blocks,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_levels(
        geom: CropGeom,
        acs: &AcStrategyMap,
        qf: &[u8],
        sharp: Option<&[u8]>,
        cfl: &CflMap,
        quant_dc: &[Vec<Vec<i32>>; 3],
        quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
        xsize_blocks: usize,
    ) -> Self {
        let bw = geom.bw();
        let bh = geom.bh();
        let mut sub_acs = AcStrategyMap::new_dct8(bw, bh);
        for ly in 0..bh {
            let by = geom.cby0 + ly;
            for lx in 0..bw {
                let bx = geom.cbx0 + lx;
                if acs.is_first(bx, by) {
                    sub_acs.set_crop_local(lx, ly, acs.raw_strategy(bx, by));
                }
            }
        }
        let mut sub_qf = vec![0u8; bw * bh];
        let mut sub_sharp = vec![0u8; bw * bh];
        for ly in 0..bh {
            let srow = (geom.cby0 + ly) * xsize_blocks + geom.cbx0;
            let drow = ly * bw;
            sub_qf[drow..drow + bw].copy_from_slice(&qf[srow..srow + bw]);
            if let Some(sharp) = sharp {
                sub_sharp[drow..drow + bw].copy_from_slice(&sharp[srow..srow + bw]);
            }
        }
        let sub_cfl = slice_cfl_crop(cfl, geom);
        let sub_qdc: [Vec<Vec<i32>>; 3] = core::array::from_fn(|c| {
            (0..bh)
                .map(|ly| quant_dc[c][geom.cby0 + ly][geom.cbx0..geom.cbx1].to_vec())
                .collect()
        });
        let sub_qac: [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3] = core::array::from_fn(|c| {
            (0..bh)
                .map(|ly| quant_ac[c][geom.cby0 + ly][geom.cbx0..geom.cbx1].to_vec())
                .collect()
        });
        let padded_px = bw * BLOCK_DIM * bh * BLOCK_DIM;
        Self {
            geom,
            sub_acs,
            sub_qf,
            sub_sharp,
            sub_cfl,
            sub_qdc,
            sub_qac,
            recon_r: vec![0.0f32; padded_px],
            recon_g: vec![0.0f32; padded_px],
            recon_b: vec![0.0f32; padded_px],
        }
    }

    /// Reconstruct this crop into `recon_r/g/b` (stride = `bw * 8`, visible dims `pw x ph`),
    /// applying precomputed patches/splines XYB overlay when present so crop scores match `eval_full`.
    pub(super) fn reconstruct_linear(
        &mut self,
        encoder: &VarDctEncoder,
        params: &DistanceParams,
        dc_smooth: bool,
        overlay_xyb: Option<&[Vec<f32>; 3]>,
        frame_pad_w: usize,
    ) -> Result<usize> {
        let planes = self.reconstruct_unfiltered(encoder, params, dc_smooth);
        self.finish_linear(encoder, params, overlay_xyb, None, frame_pad_w, planes)
    }

    pub(super) fn reconstruct_unfiltered(
        &self,
        encoder: &VarDctEncoder,
        params: &DistanceParams,
        dc_smooth: bool,
    ) -> [Vec<f32>; 3] {
        reconstruct_xyb(
            &self.sub_qdc,
            &self.sub_qac,
            params,
            &self.sub_qf,
            &self.sub_cfl,
            &self.sub_acs,
            self.geom.bw(),
            self.geom.bh(),
            dc_smooth,
            encoder.profile.quant_weights_libjxl,
            encoder.profile.dct_pass_order_libjxl,
        )
    }

    pub(super) fn finish_linear(
        &mut self,
        encoder: &VarDctEncoder,
        params: &DistanceParams,
        overlay_xyb: Option<&[Vec<f32>; 3]>,
        patches: Option<&PatchesData>,
        frame_pad_w: usize,
        mut planes: [Vec<f32>; 3],
    ) -> Result<usize> {
        let bw = self.geom.bw();
        let bh = self.geom.bh();
        let pad_w = bw * BLOCK_DIM;
        let pad_h = bh * BLOCK_DIM;
        let pw = self.geom.pw;
        let ph = self.geom.ph;
        if encoder.enable_gaborish {
            gab_smooth_visible(&mut planes, pad_w, pad_h, pw, ph);
        }
        if params.epf_iters > 0 {
            epf::apply_epf_with_sigma(
                &mut planes,
                &self.sub_qf,
                &self.sub_sharp,
                params.scale,
                params.epf_iters,
                bw,
                bh,
                pad_w,
                pad_h,
                &self.sub_acs,
                (pw, ph),
                None,
                params.epf_sigma,
            )?;
        }
        if let Some(patches) = patches {
            add_patches_in_rect(
                &mut planes,
                pad_w,
                patches,
                encoder.distance,
                (self.geom.px0, self.geom.py0, pw, ph),
            );
        }
        if let Some(ov) = overlay_xyb {
            let x0 = self.geom.cbx0 * BLOCK_DIM;
            let y0 = self.geom.cby0 * BLOCK_DIM;
            for c in 0..3 {
                let ov_c = &ov[c];
                let pl_c = &mut planes[c];
                for ly in 0..ph {
                    let srow = (y0 + ly) * frame_pad_w + x0;
                    let drow = ly * pad_w;
                    for lx in 0..pw {
                        pl_c[drow + lx] += ov_c[srow + lx];
                    }
                }
            }
        }
        let n_px = pad_w * pad_h;
        xyb_to_linear_rgb_planar(
            &planes[0],
            &planes[1],
            &planes[2],
            &mut self.recon_r,
            &mut self.recon_g,
            &mut self.recon_b,
            n_px,
        );
        normalize_metric_rgb(
            [&mut self.recon_r, &mut self.recon_g, &mut self.recon_b],
            pw,
            ph,
            pad_w,
            encoder.intensity_target,
        );
        Ok(pad_w)
    }

    pub(super) fn score_with(
        &self,
        pad_w: usize,
        crop_s2_ref: Option<&Ssim2Ref>,
        crop_s2_scratch: &mut Option<Ssim2Scratch>,
        crop_obj: &mut CropObjective,
    ) -> Vec<f64> {
        let ssim2_loss = if let (Some(sref), Some(sc)) = (crop_s2_ref, crop_s2_scratch.as_mut()) {
            let (s2, _) = sref.compare_and_block_grad(
                &self.recon_r,
                &self.recon_g,
                &self.recon_b,
                pad_w,
                self.geom.bw(),
                self.geom.bh(),
                1.0,
                1.0,
                &[],
                &[],
                &mut [],
                &mut [],
                sc,
            );
            (100.0 - s2).max(0.0)
        } else {
            0.0
        };
        crop_obj.score_crop(
            ssim2_loss,
            [&self.recon_r, &self.recon_g, &self.recon_b],
            pad_w,
            self.geom.pw,
            self.geom.ph,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn score_and_eval_with(
        &self,
        pad_w: usize,
        cur_sc: &[f64],
        dr_pct: f64,
        crop_s2_ref: Option<&Ssim2Ref>,
        crop_s2_scratch: &mut Option<Ssim2Scratch>,
        crop_obj: &mut CropObjective,
    ) -> (bool, f64, Option<Vec<f64>>) {
        let ssim2_loss = if let (Some(sref), Some(sc)) = (crop_s2_ref, crop_s2_scratch.as_mut()) {
            let (s2, _) = sref.compare_and_block_grad(
                &self.recon_r,
                &self.recon_g,
                &self.recon_b,
                pad_w,
                self.geom.bw(),
                self.geom.bh(),
                1.0,
                1.0,
                &[],
                &[],
                &mut [],
                &mut [],
                sc,
            );
            (100.0 - s2).max(0.0)
        } else {
            0.0
        };
        crop_obj.score_and_eval_crop(
            cur_sc,
            ssim2_loss,
            [&self.recon_r, &self.recon_g, &self.recon_b],
            pad_w,
            self.geom.pw,
            self.geom.ph,
            dr_pct,
        )
    }
}

/// Estimate AC metadata bits (gradient-predicted `qf` residuals + transform strategy tokens).
pub(super) fn estimate_ac_meta_bits(
    acs: &AcStrategyMap,
    qf: &[u8],
    xsize_blocks: usize,
    ysize_blocks: usize,
) -> f64 {
    // 1D raster residual empirical entropy for `quant_field` (matches JXL AC metadata coding
    // and accurately prices compact 4/6/8-level QF palettes vs fragmented 20+ level QF).
    let mut hist = [0u32; 512];
    let mut n_xforms = 0usize;
    let mut prev_qf = 0i32;
    let mut extra_tail = 0.0f64;
    for by in 0..ysize_blocks {
        for bx in 0..xsize_blocks {
            if !acs.is_first(bx, by) {
                continue;
            }
            n_xforms += 1;
            let q = qf[by * xsize_blocks + bx] as i32;
            let pred = if by == 0 && bx == 0 {
                q
            } else if by == 0 {
                prev_qf
            } else if bx == 0 {
                qf[(by - 1) * xsize_blocks + bx] as i32
            } else {
                let w = prev_qf;
                let n = qf[(by - 1) * xsize_blocks + bx] as i32;
                let nw = qf[(by - 1) * xsize_blocks + (bx - 1)] as i32;
                (w + n - nw).clamp(w.min(n), w.max(n))
            };
            let diff = q - pred;
            let packed = if diff >= 0 {
                (diff as usize) * 2
            } else {
                ((-diff) as usize) * 2 - 1
            };
            if packed < 512 {
                hist[packed] += 1;
            } else {
                extra_tail += dc_residual_bits(diff);
            }
            prev_qf = q;
        }
    }
    let total = n_xforms.max(1) as f64;
    let mut qf_bits = extra_tail;
    let mut uniq_syms = 0usize;
    for &cnt in &hist {
        if cnt > 0 {
            uniq_syms += 1;
            let c = cnt as f64;
            qf_bits += c * (total / c).log2();
        }
    }
    // Small symbol-table overhead per distinct QF residual symbol + ~2.4 bits/xform for strategy.
    qf_bits += 6.0 * uniq_syms as f64;
    qf_bits + 2.4 * n_xforms as f64
}

/// Estimate modular bits for chroma-from-luma (`ytox`, `ytob`) tile planes (0.0 when all zeros).
pub(super) fn estimate_cfl_bits(cfl: &CflMap) -> f64 {
    let plane_bits = |plane: &[i8], w: usize, h: usize| -> f64 {
        if plane.is_empty() || plane.iter().all(|&v| v == 0) {
            return 0.0;
        }
        let mut hist = [0u32; 512];
        let mut extra = 0.0f64;
        for ty in 0..h {
            for tx in 0..w {
                let v = plane[ty * w + tx] as i32;
                let pred = if tx == 0 && ty == 0 {
                    0
                } else if ty == 0 {
                    plane[tx - 1] as i32
                } else if tx == 0 {
                    plane[(ty - 1) * w] as i32
                } else {
                    let l = plane[ty * w + (tx - 1)] as i32;
                    let t = plane[(ty - 1) * w + tx] as i32;
                    let tl = plane[(ty - 1) * w + (tx - 1)] as i32;
                    (l + t - tl).clamp(l.min(t), l.max(t))
                };
                let diff = v - pred;
                let packed = if diff >= 0 {
                    (diff as usize) * 2
                } else {
                    ((-diff) as usize) * 2 - 1
                };
                if packed < 512 {
                    hist[packed] += 1;
                } else {
                    extra += dc_residual_bits(diff);
                }
            }
        }
        let tot = (w * h).max(1) as f64;
        let mut bits = extra;
        let mut uniq = 0usize;
        for &cnt in &hist {
            if cnt > 0 {
                uniq += 1;
                let c = cnt as f64;
                bits += c * (tot / c).log2();
            }
        }
        bits + 6.0 * uniq as f64 + 16.0
    };
    plane_bits(&cfl.ytox, cfl.xsize_tiles, cfl.ysize_tiles)
        + plane_bits(&cfl.ytob, cfl.xsize_tiles, cfl.ysize_tiles)
}

/// Exact serialized `HfGlobal.DequantMatrices` bit cost delta vs `all_default = 1` (1 bit)
/// for the currently active transform slots in `acs`.
pub(super) fn exact_custom_dequant_header_bits(
    custom: Option<&super::super::quant::CustomDequantTables>,
    acs: &AcStrategyMap,
) -> f64 {
    let Some(cdt) = custom else {
        return 0.0;
    };
    let mask = super::super::quant::active_slot_mask(acs);
    let mut bw = crate::bit_writer::BitWriter::with_capacity(512);
    if cdt.write_to_bitstream_masked(mask, &mut bw).is_ok() {
        (bw.bits_written() as f64 - 1.0).max(0.0)
    } else {
        2392.0
    }
}

/// Partition blocks that changed between `saved_acs`/`saved_qf` and `cand_acs`/`cand_qf`
/// into minimal disjoint closed conflict components. Each component is closed under BOTH
///
/// Measure AC token bits for a single transform unit at `(bx, by)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn measure_single_transform_ac_bits(
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    nzeros: &[Vec<Vec<u8>>; 3],
    raw_nzeros: &[Vec<Vec<u16>>; 3],
    acs: &AcStrategyMap,
    qf: &[u8],
    bx: usize,
    by: usize,
    xsize_blocks: usize,
    block_ctx_map: &BlockCtxMap,
    custom_orders: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    ans_cost: &AnsCostTable,
    first_nzero_prediction: i32,
    toks: &mut Vec<Token>,
    full_block: &mut [i32],
) -> f64 {
    let covered_x = acs.covered_blocks_x(bx, by);
    let covered_y = acs.covered_blocks_y(bx, by);
    let covered_blocks = covered_x * covered_y;
    let size = covered_blocks * DCT_BLOCK_SIZE;
    let raw_strategy = acs.raw_strategy(bx, by);
    let strategy_code = acs.strategy_code(bx, by);
    let qf_val = qf[by * xsize_blocks + bx] as u32;
    let (cx, cy) = if covered_y > covered_x {
        (covered_y, covered_x)
    } else {
        (covered_x, covered_y)
    };
    let transpose = covered_y > covered_x;

    let start_bx = (bx / GROUP_DIM_IN_BLOCKS) * GROUP_DIM_IN_BLOCKS;
    let start_by = (by / GROUP_DIM_IN_BLOCKS) * GROUP_DIM_IN_BLOCKS;
    let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
    let local_bx = bx - start_bx;

    toks.clear();
    for &c in &[1usize, 0, 2] {
        let custom_ord =
            custom_orders.and_then(|o| get_custom_order(o, used_orders, strategy_code, c));
        let block_ctx = block_ctx_map.block_context(c, strategy_code, qf_val);
        let fb: &[i32] = if covered_blocks == 1 {
            &quant_ac[c][by][bx]
        } else {
            gather_flat_block(&quant_ac[c], bx, by, cx, cy, transpose, full_block);
            &full_block[..size]
        };
        let nz = raw_nzeros[c][by][bx];
        let row_top = if by > start_by {
            Some(&nzeros[c][by - 1][start_bx..end_bx])
        } else {
            None
        };
        let row_cur = &nzeros[c][by][start_bx..end_bx];
        let predicted_nz =
            predict_from_top_and_left(row_top, row_cur, local_bx, first_nzero_prediction);
        collect_ac_coefficients_into(
            toks,
            fb,
            raw_strategy,
            nz,
            predicted_nz,
            block_ctx,
            block_ctx_map.num_ctxs,
            custom_ord,
        );
    }
    let mut bits = 0.0f64;
    for t in toks.iter() {
        bits += ans_cost.token_bits(t.context() as usize, t.value) as f64;
    }
    bits
}

/// Measure AC + DC + AC-meta bits for all transforms covering rectangular block site
/// `[sx..sx+sw, sy..sy+sh]` using `GroupTransformResult` + full-frame context.
#[allow(clippy::too_many_arguments)]
pub(super) fn measure_site_bits(
    acs: &AcStrategyMap,
    qf: &[u8],
    quant_dc: &[Vec<Vec<i32>>; 3],
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    nzeros: &[Vec<Vec<u8>>; 3],
    raw_nzeros: &[Vec<Vec<u16>>; 3],
    sx: usize,
    sy: usize,
    sw: usize,
    sh: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    block_ctx_map: &BlockCtxMap,
    custom_orders: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    ans_cost: &AnsCostTable,
    dc_emp: &DcEntropyModel,
) -> f64 {
    let mut toks = Vec::with_capacity(512);
    let mut full_block = vec![0i32; 16384];
    let mut ac_bits = 0.0f64;
    let mut n_xforms = 0usize;
    let mut qf_bits = 0.0f64;
    for by in sy..(sy + sh) {
        for bx in sx..(sx + sw) {
            if !acs.is_first(bx, by) {
                continue;
            }
            n_xforms += 1;
            ac_bits += measure_single_transform_ac_bits(
                quant_ac,
                nzeros,
                raw_nzeros,
                acs,
                qf,
                bx,
                by,
                xsize_blocks,
                block_ctx_map,
                custom_orders,
                used_orders,
                ans_cost,
                0,
                &mut toks,
                &mut full_block,
            );
            let q = qf[by * xsize_blocks + bx] as i32;
            let pred = if bx > 0 && by > 0 {
                let w = qf[by * xsize_blocks + (bx - 1)] as i32;
                let n = qf[(by - 1) * xsize_blocks + bx] as i32;
                let nw = qf[(by - 1) * xsize_blocks + (bx - 1)] as i32;
                (w + n - nw).clamp(w.min(n), w.max(n))
            } else if bx > 0 {
                qf[by * xsize_blocks + (bx - 1)] as i32
            } else if by > 0 {
                qf[(by - 1) * xsize_blocks + bx] as i32
            } else {
                q
            };
            qf_bits += dc_residual_bits(q - pred);
        }
    }
    // DC bits over `[sx..min(sx+sw+1, xb), sy..min(sy+sh+1, yb)]` to capture causal edge effects!
    // Uses non-causal `dc_emp.bits` scaled by MA-tree factor 0.75 so it matches
    // `measure_candidate_site_bits` identically.
    let dx1 = (sx + sw + 1).min(xsize_blocks);
    let dy1 = (sy + sh + 1).min(ysize_blocks);
    let mut dc_bits = 0.0f64;
    for c in 0..3 {
        let plane = &quant_dc[c];
        for by in sy..dy1 {
            for bx in sx..dx1 {
                let pred = if bx == 0 && by == 0 {
                    0
                } else if by == 0 {
                    plane[by][bx - 1]
                } else if bx == 0 {
                    plane[by - 1][bx]
                } else {
                    let w = plane[by][bx - 1];
                    let n = plane[by - 1][bx];
                    let nw = plane[by - 1][bx - 1];
                    (w + n - nw).clamp(w.min(n), w.max(n))
                };
                dc_bits += dc_emp.bits(c, plane[by][bx] - pred);
            }
        }
    }
    ac_bits + 0.75 * dc_bits + qf_bits + 2.4 * n_xforms as f64
}

/// Check whether every existing transform intersecting `[sx..sx+sw, sy..sy+sh]` lies
/// completely inside `[sx..sx+sw, sy..sy+sh]` AND the site stays inside a single AC group.
pub(super) fn site_is_closed(
    acs: &AcStrategyMap,
    sx: usize,
    sy: usize,
    sw: usize,
    sh: usize,
) -> bool {
    if sw == 0 || sh == 0 {
        return false;
    }
    // Must stay inside one 32x32-block AC group (JXL bitstream requirement).
    if sx / GROUP_DIM_IN_BLOCKS != (sx + sw - 1) / GROUP_DIM_IN_BLOCKS
        || sy / GROUP_DIM_IN_BLOCKS != (sy + sh - 1) / GROUP_DIM_IN_BLOCKS
    {
        return false;
    }
    let sx1 = sx + sw;
    let sy1 = sy + sh;
    // Check if any transform starting inside extends outside.
    for by in sy..sy1 {
        for bx in sx..sx1 {
            if acs.is_first(bx, by)
                && (bx + acs.covered_blocks_x(bx, by) > sx1
                    || by + acs.covered_blocks_y(bx, by) > sy1)
            {
                return false;
            }
        }
    }
    // Check if any transform starting outside extends inside (max span 16 blocks).
    let py0 = sy.saturating_sub(16);
    let px0 = sx.saturating_sub(16);
    for by in py0..sy1 {
        for bx in px0..sx1 {
            if bx >= sx && by >= sy {
                continue;
            }
            if acs.is_first(bx, by) {
                let tx1 = bx + acs.covered_blocks_x(bx, by);
                let ty1 = by + acs.covered_blocks_y(bx, by);
                if tx1 > sx && ty1 > sy {
                    return false;
                }
            }
        }
    }
    true
}

/// Clone an `AcStrategyMap` cleanly via `is_first` + `set`.
pub(super) fn clone_acs(acs: &AcStrategyMap, xb: usize, yb: usize) -> AcStrategyMap {
    let mut out = AcStrategyMap::new_dct8(xb, yb);
    for by in 0..yb {
        for bx in 0..xb {
            if acs.is_first(bx, by) {
                out.set(bx, by, acs.raw_strategy(bx, by));
            }
        }
    }
    out
}

/// Median quant field value over `[sx..sx+sw, sy..sy+sh]`.
pub(super) fn site_median_qf(
    qf: &[u8],
    sx: usize,
    sy: usize,
    sw: usize,
    sh: usize,
    xb: usize,
) -> u8 {
    let mut vals = Vec::with_capacity(sw * sh);
    for by in sy..(sy + sh) {
        for bx in sx..(sx + sw) {
            vals.push(qf[by * xb + bx]);
        }
    }
    vals.sort_unstable();
    vals[vals.len() / 2].max(1)
}

/// Write a `GroupTransformResult` into `TransformOutput`.
pub(super) fn scatter_group_result(res: &GroupTransformResult, tout: &mut TransformOutput) {
    let gw = res.width;
    for c in 0..3 {
        for ly in 0..res.height {
            let by = res.start_by + ly;
            let row = ly * gw;
            for lx in 0..gw {
                let bx = res.start_bx + lx;
                tout.quant_dc[c][by][bx] = res.quant_dc[c][row + lx];
                tout.quant_ac[c][by][bx] = res.quant_ac[c][row + lx];
                tout.nzeros[c][by][bx] = res.nzeros[c][row + lx];
                tout.raw_nzeros[c][by][bx] = res.raw_nzeros[c][row + lx];
                tout.float_dc[c][by * tout.quant_dc[0][0].len() + bx] = res.float_dc[c][row + lx];
            }
        }
    }
}

/// Copy a `GroupTransformResult` into `LocalCropBuffers` (only touching `[sx..sx+sw, sy..sy+sh]`).
pub(super) fn scatter_group_into_crop(res: &GroupTransformResult, crop: &mut LocalCropBuffers) {
    let gw = res.width;
    let ox = res.start_bx - crop.geom.cbx0;
    let oy = res.start_by - crop.geom.cby0;
    for c in 0..3 {
        for ly in 0..res.height {
            let row = ly * gw;
            for lx in 0..gw {
                crop.sub_qdc[c][oy + ly][ox + lx] = res.quant_dc[c][row + lx];
                crop.sub_qac[c][oy + ly][ox + lx] = res.quant_ac[c][row + lx];
            }
        }
    }
}

/// Apply standard DC quantization / pricing matching `encoder.rs`.
pub(super) fn apply_dc_quant_pass(
    encoder: &VarDctEncoder,
    params: &DistanceParams,
    tout: &mut TransformOutput,
    xsize_blocks: usize,
    ysize_blocks: usize,
    knobs: &Ssim2TuneKnobs,
) {
    if knobs.dc_nl_wp {
        super::super::quantize_wp::requantize_dc_group_custom_wp(
            &mut tout.quant_dc,
            &tout.float_dc,
            xsize_blocks,
            ysize_blocks,
            params.inv_dc_quant,
            params.dc_cfl_factors(),
            params.scale_dc,
            params.extra_dc_precision,
            knobs.dc_nl_wp_dz,
            knobs.dc_nl_wp_snap,
        );
    } else if encoder.profile.use_libjxl_wp_dc_quant {
        super::super::quantize_wp::requantize_dc_group(
            &mut tout.quant_dc,
            &tout.float_dc,
            xsize_blocks,
            0,
            0,
            xsize_blocks,
            ysize_blocks,
            params.scale_dc,
            params.extra_dc_precision,
            encoder.uses_gradient_dc_quantization(),
            encoder.reference_dc_y_factor(params),
        );
    } else {
        let dc_cfl = params.dc_cfl_factors();
        if knobs.dc_y_price_lambda > 0.0 || knobs.dc_chroma_price_lambda > 0.0 {
            super::super::quantize_wp::price_all_dc_group(
                &mut tout.quant_dc,
                &tout.float_dc,
                xsize_blocks,
                ysize_blocks,
                params.inv_dc_quant,
                dc_cfl,
                params.scale_dc,
                params.extra_dc_precision,
                knobs.dc_y_price_lambda,
                knobs.dc_chroma_price_lambda,
            );
        } else {
            super::super::quantize_wp::price_chroma_dc_group(
                &mut tout.quant_dc,
                &tout.float_dc,
                xsize_blocks,
                ysize_blocks,
                params.inv_dc_quant,
                dc_cfl,
                params.scale_dc,
                params.extra_dc_precision,
            );
        }
    }
}

/// Build `BlockCtxMap`, custom coeff orders, `AnsCostTable`, and `DcEntropyModel`.
#[allow(clippy::too_many_arguments)]
pub(super) fn rebuild_entropy_models(
    encoder: &VarDctEncoder,
    tout: &TransformOutput,
    acs: &AcStrategyMap,
    qf: &[u8],
    params: &DistanceParams,
    xsize_blocks: usize,
    ysize_blocks: usize,
    knobs: &Ssim2TuneKnobs,
) -> Result<(
    BlockCtxMap,
    Option<Vec<Vec<Vec<u32>>>>,
    u32,
    AnsCostTable,
    DcEntropyModel,
)> {
    let (block_ctx_map, custom_orders, used_orders) = prepare_ac_contexts(
        encoder,
        tout,
        acs,
        qf,
        params,
        (xsize_blocks, ysize_blocks),
        knobs,
        None,
    )?;
    let (ans_cost, _) = build_ans_cost_and_bits(
        encoder,
        tout,
        acs,
        qf,
        xsize_blocks,
        ysize_blocks,
        &block_ctx_map,
        custom_orders.as_deref(),
        used_orders,
    )?;
    let dc_emp = DcEntropyModel::from_dc(&tout.quant_dc, xsize_blocks, ysize_blocks, true);
    Ok((block_ctx_map, custom_orders, used_orders, ans_cost, dc_emp))
}

/// The shared AC syntax decisions needed before collecting a group's tokens.
pub(super) fn prepare_ac_contexts(
    encoder: &VarDctEncoder,
    tout: &TransformOutput,
    acs: &AcStrategyMap,
    qf: &[u8],
    params: &DistanceParams,
    (xsize_blocks, ysize_blocks): (usize, usize),
    knobs: &Ssim2TuneKnobs,
    price_contexts: Option<BlockCtxMap>,
) -> Result<(BlockCtxMap, Option<Vec<Vec<Vec<u32>>>>, u32)> {
    let block_ctx_map = if let Some(contexts) = price_contexts {
        contexts
    } else if knobs.bcm_15_ctx {
        BlockCtxMap::libjxl_default()
    } else {
        let bcm_dist = if knobs.bcm_no_dist_scale {
            1.0
        } else {
            params.distance
        };
        compute_block_ctx_map(
            qf,
            acs,
            bcm_dist,
            xsize_blocks,
            ysize_blocks,
            encoder.resolved_improvements.block_ctx_map_15_cluster,
            encoder.profile.bcm_qf_zero_based,
        )
    };
    let (custom_orders, used_orders) = if xsize_blocks >= 5 || ysize_blocks >= 5 {
        let zc = count_zero_coefficients(&tout.quant_ac, acs, xsize_blocks, ysize_blocks, false)?;
        #[cfg(feature = "adaptive-rdo")]
        if block_ctx_map.is_extraslow_price_map() {
            let (orders, used) =
                super::super::coeff_order::extraslow_orders(&zc, acs, (xsize_blocks, ysize_blocks));
            return Ok((block_ctx_map, (used != 0).then_some(orders), used));
        }
        let (orders, used) = compute_custom_orders_with_tuning(
            &zc,
            false,
            false,
            false,
            true,
            knobs.hf_order_factor_override.or(Some(0.40)),
        );
        if used != 0 {
            (Some(orders), used)
        } else {
            (None, 0u32)
        }
    } else {
        (None, 0u32)
    };
    Ok((block_ctx_map, custom_orders, used_orders))
}

/// Expand block rect `[x0..x1, y0..y1]` so no transform straddles its border.
pub(super) fn expand_to_transforms(
    acs: &AcStrategyMap,
    mut x0: usize,
    mut y0: usize,
    mut x1: usize,
    mut y1: usize,
    xb: usize,
    yb: usize,
) -> (usize, usize, usize, usize) {
    loop {
        let mut changed = false;
        let sy0 = y0.saturating_sub(16);
        let sy1 = (y1 + 16).min(yb);
        let sx0 = x0.saturating_sub(16);
        let sx1 = (x1 + 16).min(xb);
        for by in sy0..sy1 {
            for bx in sx0..sx1 {
                if !acs.is_first(bx, by) {
                    continue;
                }
                let tx1 = bx + acs.covered_blocks_x(bx, by);
                let ty1 = by + acs.covered_blocks_y(bx, by);
                if tx1 > x0 && bx < x1 && ty1 > y0 && by < y1 {
                    if bx < x0 {
                        x0 = bx;
                        changed = true;
                    }
                    if by < y0 {
                        y0 = by;
                        changed = true;
                    }
                    if tx1 > x1 {
                        x1 = tx1.min(xb);
                        changed = true;
                    }
                    if ty1 > y1 {
                        y1 = ty1.min(yb);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    (x0, y0, x1, y1)
}

/// Measure AC + DC + meta bits for a candidate `GroupTransformResult` overlaid onto
/// `[sx..sx+sw, sy..sy+sh]` without cloning the full frame!
#[allow(clippy::too_many_arguments)]
pub(super) fn measure_candidate_site_bits(
    acs: &AcStrategyMap,
    qf: &[u8],
    base_qdc: &[Vec<Vec<i32>>; 3],
    res: &GroupTransformResult,
    sx: usize,
    sy: usize,
    sw: usize,
    sh: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    bcm: &BlockCtxMap,
    custom_orders: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    ans_cost: &AnsCostTable,
    dc_emp: &DcEntropyModel,
) -> f64 {
    let mut toks = Vec::with_capacity(512);
    let mut full_block = vec![0i32; 16384];
    let gw = res.width;
    let mut ac_bits = 0.0f64;
    let mut n_xforms = 0usize;
    let mut qf_bits = 0.0f64;

    // Build small local 2D slices for AC nzeros prediction within the site.
    let local_qac: [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3] = core::array::from_fn(|c| {
        (0..sh)
            .map(|ly| res.quant_ac[c][ly * gw..(ly + 1) * gw].to_vec())
            .collect()
    });
    let local_nz: [Vec<Vec<u8>>; 3] = core::array::from_fn(|c| {
        (0..sh)
            .map(|ly| res.nzeros[c][ly * gw..(ly + 1) * gw].to_vec())
            .collect()
    });
    let local_rnz: [Vec<Vec<u16>>; 3] = core::array::from_fn(|c| {
        (0..sh)
            .map(|ly| res.raw_nzeros[c][ly * gw..(ly + 1) * gw].to_vec())
            .collect()
    });

    for ly in 0..sh {
        let by = sy + ly;
        for lx in 0..sw {
            let bx = sx + lx;
            if !acs.is_first(bx, by) {
                continue;
            }
            n_xforms += 1;
            ac_bits += measure_local_transform_bits(
                &local_qac,
                &local_nz,
                &local_rnz,
                acs,
                qf,
                bx,
                by,
                sx,
                sy,
                xsize_blocks,
                bcm,
                custom_orders,
                used_orders,
                ans_cost,
                &mut toks,
                &mut full_block,
            );
            let q = qf[by * xsize_blocks + bx] as i32;
            let pred = if bx > 0 && by > 0 {
                let w = qf[by * xsize_blocks + (bx - 1)] as i32;
                let n = qf[(by - 1) * xsize_blocks + bx] as i32;
                let nw = qf[(by - 1) * xsize_blocks + (bx - 1)] as i32;
                (w + n - nw).clamp(w.min(n), w.max(n))
            } else if bx > 0 {
                qf[by * xsize_blocks + (bx - 1)] as i32
            } else if by > 0 {
                qf[(by - 1) * xsize_blocks + bx] as i32
            } else {
                q
            };
            qf_bits += dc_residual_bits(q - pred);
        }
    }

    // Patch DC in tiny window `[max(0,sx-1)..min(sx+sw+1,xb), max(0,sy-1)..min(sy+sh+1,yb)]`.
    let px0 = sx.saturating_sub(1);
    let py0 = sy.saturating_sub(1);
    let px1 = (sx + sw + 1).min(xsize_blocks);
    let py1 = (sy + sh + 1).min(ysize_blocks);
    let mut dc_bits = 0.0f64;
    for c in 0..3 {
        let mut sub_dc = vec![vec![0i32; px1 - px0]; py1 - py0];
        for by in py0..py1 {
            for bx in px0..px1 {
                sub_dc[by - py0][bx - px0] = if bx >= sx && bx < sx + sw && by >= sy && by < sy + sh
                {
                    res.quant_dc[c][(by - sy) * gw + (bx - sx)]
                } else {
                    base_qdc[c][by][bx]
                };
            }
        }
        for by in sy..py1 {
            for bx in sx..px1 {
                let lx = bx - px0;
                let ly = by - py0;
                let pred = if bx == 0 && by == 0 {
                    0
                } else if by == 0 {
                    sub_dc[ly][lx - 1]
                } else if bx == 0 {
                    sub_dc[ly - 1][lx]
                } else {
                    let w = sub_dc[ly][lx - 1];
                    let n = sub_dc[ly - 1][lx];
                    let nw = sub_dc[ly - 1][lx - 1];
                    (w + n - nw).clamp(w.min(n), w.max(n))
                };
                // Exact match with `measure_site_bits`'s `dc_emp.bits_at` (non-causal).
                dc_bits += dc_emp.bits(c, sub_dc[ly][lx] - pred);
            }
        }
    }
    ac_bits + 0.75 * dc_bits + qf_bits + 2.4 * n_xforms as f64
}

#[allow(clippy::too_many_arguments)]
pub(super) fn measure_local_transform_bits(
    local_qac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    local_nz: &[Vec<Vec<u8>>; 3],
    local_rnz: &[Vec<Vec<u16>>; 3],
    acs: &AcStrategyMap,
    qf: &[u8],
    bx: usize,
    by: usize,
    origin_x: usize,
    origin_y: usize,
    xsize_blocks: usize,
    bcm: &BlockCtxMap,
    custom_orders: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    ans_cost: &AnsCostTable,
    toks: &mut Vec<Token>,
    full_block: &mut [i32],
) -> f64 {
    let lx = bx - origin_x;
    let ly = by - origin_y;
    let covered_x = acs.covered_blocks_x(bx, by);
    let covered_y = acs.covered_blocks_y(bx, by);
    let covered_blocks = covered_x * covered_y;
    let size = covered_blocks * DCT_BLOCK_SIZE;
    let raw_strategy = acs.raw_strategy(bx, by);
    let strategy_code = acs.strategy_code(bx, by);
    let qf_val = qf[by * xsize_blocks + bx] as u32;
    let (cx, cy) = if covered_y > covered_x {
        (covered_y, covered_x)
    } else {
        (covered_x, covered_y)
    };
    let transpose = covered_y > covered_x;

    toks.clear();
    for &c in &[1usize, 0, 2] {
        let custom_ord =
            custom_orders.and_then(|o| get_custom_order(o, used_orders, strategy_code, c));
        let block_ctx = bcm.block_context(c, strategy_code, qf_val);
        let fb: &[i32] = if covered_blocks == 1 {
            &local_qac[c][ly][lx]
        } else {
            gather_flat_block(&local_qac[c], lx, ly, cx, cy, transpose, full_block);
            &full_block[..size]
        };
        let nz = local_rnz[c][ly][lx];
        let row_top = if ly > 0 {
            Some(local_nz[c][ly - 1].as_slice())
        } else {
            None
        };
        let row_cur = local_nz[c][ly].as_slice();
        let predicted_nz = predict_from_top_and_left(row_top, row_cur, lx, 0);
        collect_ac_coefficients_into(
            toks,
            fb,
            raw_strategy,
            nz,
            predicted_nz,
            block_ctx,
            bcm.num_ctxs,
            custom_ord,
        );
    }
    let mut bits = 0.0f64;
    for t in toks.iter() {
        bits += ans_cost.token_bits(t.context() as usize, t.value) as f64;
    }
    bits
}

pub(super) fn dc_levels_in_range(quant_dc: &[Vec<Vec<i32>>; 3]) -> bool {
    const MAX_DC_ABS: i32 = 24_000;
    for plane in quant_dc {
        for row in plane {
            for &v in row {
                if v.abs() > MAX_DC_ABS {
                    return false;
                }
            }
        }
    }
    true
}

pub(super) fn requant_dc_only(
    params: &DistanceParams,
    float_dc: &[Vec<f32>; 3],
    quant_dc: &mut [Vec<Vec<i32>>; 3],
    xsize_blocks: usize,
    ysize_blocks: usize,
) {
    let dc_mul = (1u32 << params.extra_dc_precision) as f32;
    let inv_y = params.inv_dc_quant[1] * params.scale_dc * dc_mul;
    let inv_x = params.inv_dc_quant[0] * params.scale_dc * dc_mul;
    let inv_b = params.inv_dc_quant[2] * params.scale_dc * dc_mul;
    let cfl_x = params.ytox_lf as f32 / 84.0;
    let cfl_b = 1.0 + params.ytob_lf as f32 / 84.0;
    let deq_y = 1.0 / inv_y;
    for by in 0..ysize_blocks {
        for bx in 0..xsize_blocks {
            let idx = by * xsize_blocks + bx;
            let qy = (float_dc[1][idx] * inv_y).round() as i32;
            let y_rec = qy as f32 * deq_y;
            let qx = ((float_dc[0][idx] - cfl_x * y_rec) * inv_x).round() as i32;
            let qb = ((float_dc[2][idx] - cfl_b * y_rec) * inv_b).round() as i32;
            quant_dc[1][by][bx] = qy;
            quant_dc[0][by][bx] = qx;
            quant_dc[2][by][bx] = qb;
        }
    }
}

#[inline]
pub(super) fn local_dc_pred(
    sub_qdc_c: &[Vec<i32>],
    ox: usize,
    oy: usize,
    gx: usize,
    gy: usize,
) -> i32 {
    if gx == 0 && gy == 0 {
        0
    } else if gy == 0 {
        sub_qdc_c[oy][ox - 1]
    } else if gx == 0 {
        sub_qdc_c[oy - 1][ox]
    } else {
        let w = sub_qdc_c[oy][ox - 1];
        let n = sub_qdc_c[oy - 1][ox];
        let nw = sub_qdc_c[oy - 1][ox - 1];
        (w + n - nw).clamp(w.min(n), w.max(n))
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn local_dc_2x2_bits(
    dc_emp: &DcEntropyModel,
    c: usize,
    sub_qdc_c: &[Vec<i32>],
    ox: usize,
    oy: usize,
    gx: usize,
    gy: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
) -> f64 {
    let mut bits = 0.0f64;
    let dx_max = usize::from(gx + 1 < xsize_blocks);
    let dy_max = usize::from(gy + 1 < ysize_blocks);
    for dy in 0..=dy_max {
        for dx in 0..=dx_max {
            let p = local_dc_pred(sub_qdc_c, ox + dx, oy + dy, gx + dx, gy + dy);
            bits += dc_emp.bits(c, sub_qdc_c[oy + dy][ox + dx] - p);
        }
    }
    0.75 * bits
}

#[inline]
pub(super) fn flat_index_to_cell(cx: usize, cy: usize, k: usize) -> (usize, usize, usize) {
    if cx == 1 && cy == 1 {
        return (0, 0, k);
    }
    let (scx, _scy) = if cy > cx { (cy, cx) } else { (cx, cy) };
    let transpose = cy > cx;
    let stride = scx * BLOCK_DIM;
    let fy = k / stride;
    let fx = k % stride;
    let slot_y = fy / BLOCK_DIM;
    let pos_y = fy % BLOCK_DIM;
    let slot_x = fx / BLOCK_DIM;
    let pos_x = fx % BLOCK_DIM;
    let (pr, pc) = if transpose {
        (slot_x, slot_y)
    } else {
        (slot_y, slot_x)
    };
    (pc, pr, pos_y * BLOCK_DIM + pos_x)
}

#[inline]
pub(super) fn get_flat_coeff(
    qac: &[[i32; DCT_BLOCK_SIZE]],
    lx: usize,
    ly: usize,
    gw: usize,
    cx: usize,
    cy: usize,
    k: usize,
) -> i32 {
    let (dcx, dcy, pos) = flat_index_to_cell(cx, cy, k);
    qac[(ly + dcy) * gw + (lx + dcx)][pos]
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn set_flat_coeff(
    qac: &mut [[i32; DCT_BLOCK_SIZE]],
    lx: usize,
    ly: usize,
    gw: usize,
    cx: usize,
    cy: usize,
    k: usize,
    val: i32,
) {
    let (dcx, dcy, pos) = flat_index_to_cell(cx, cy, k);
    qac[(ly + dcy) * gw + (lx + dcx)][pos] = val;
}

#[allow(clippy::too_many_arguments)]
pub(super) fn update_local_block_views(
    _c: usize,
    lx: usize,
    ly: usize,
    ox: usize,
    oy: usize,
    gw: usize,
    cx: usize,
    cy: usize,
    out_qac_c: &[[i32; DCT_BLOCK_SIZE]],
    out_nz_c: &mut [u8],
    out_raw_nz_c: &mut [u16],
    local_qac_c: &mut [Vec<[i32; DCT_BLOCK_SIZE]>],
    local_nz_c: &mut [Vec<u8>],
    local_rnz_c: &mut [Vec<u16>],
    crop_qac_c: &mut [Vec<[i32; DCT_BLOCK_SIZE]>],
    old_q: i32,
    new_q: i32,
) {
    let area = cx * cy;
    // Exact recomputation of non-LLF nonzeros prevents any possible ANS bitstream desync.
    let stride = cx.max(cy) * BLOCK_DIM;
    let scx = cx.max(cy);
    let scy = cx.min(cy);
    let mut nz_cnt = 0u16;
    for k in 0..(area * DCT_BLOCK_SIZE) {
        let kx = k % stride;
        let ky = k / stride;
        if kx < scx && ky < scy {
            continue;
        }
        if get_flat_coeff(out_qac_c, lx, ly, gw, cx, cy, k) != 0 {
            nz_cnt += 1;
        }
    }
    let _ = (old_q, new_q);
    let new_rnz = nz_cnt;
    let per_blk = (new_rnz as usize).div_ceil(area).min(255) as u8;
    for dy in 0..cy {
        for dx in 0..cx {
            let idx = (ly + dy) * gw + (lx + dx);
            let blk = out_qac_c[idx];
            local_qac_c[ly + dy][lx + dx] = blk;
            crop_qac_c[oy + dy][ox + dx] = blk;
            out_nz_c[idx] = per_blk;
            out_raw_nz_c[idx] = new_rnz;
            local_nz_c[ly + dy][lx + dx] = per_blk;
            local_rnz_c[ly + dy][lx + dx] = new_rnz;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifted_crop_keeps_the_full_frame_transform_owner() {
        use super::super::super::ac_strategy::RAW_STRATEGY_DCT64X128;

        let (width, height) = (64, 32);
        let mut full = AcStrategyMap::new_dct8(width, height);
        full.set(34, 8, RAW_STRATEGY_DCT64X128);
        let geom = CropGeom::from_site(
            &full,
            16,
            8,
            32,
            8,
            8,
            width,
            height,
            width * BLOCK_DIM,
            height * BLOCK_DIM,
        );
        assert_eq!(geom.cbx0, 8);
        let dc = core::array::from_fn(|_| vec![vec![0; width]; height]);
        let ac = core::array::from_fn(|_| vec![vec![[0; DCT_BLOCK_SIZE]; width]; height]);
        let qf = vec![1; width * height];
        let cfl = CflMap::zeros(8, 4);
        let crop = LocalCropBuffers::from_levels(geom, &full, &qf, None, &cfl, &dc, &ac, width);
        let x = 34 - geom.cbx0;
        let y = 8 - geom.cby0;
        assert!(crop.sub_acs.is_first(x, y));
        assert_eq!(crop.sub_acs.raw_strategy(x, y), RAW_STRATEGY_DCT64X128);
        assert!(x < 32 && x + crop.sub_acs.covered_blocks_x(x, y) > 32);
        assert!(!crop.sub_acs.is_first(32, y));
    }
}
