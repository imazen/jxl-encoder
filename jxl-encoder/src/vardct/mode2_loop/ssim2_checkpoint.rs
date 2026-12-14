// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Whole-frame SSIMULACRA2 state for regional RDO trials. The Gaussian uses
//! the finite impulse response of the native recurrence. The dense encoder
//! judge continues to use its original recursive floating-point schedule.
//! Store the native moments minus the finite convolution of the incumbent,
//! so regional proposals update the native frame by the finite delta.

use super::super::ac_trellis::GroupRect;
use super::super::common::BLOCK_DIM;
use super::super::ssim2_rdo::{
    K_C2, MAX_SCALES, RefChannel, SSIM2_WEIGHTS, Ssim2Ref, fast_gaussian_2d, gaussian_fir_taps,
    linear_rgb_to_pos_xyb, linear_rgb_to_pos_y, ssim2_transform, to_4th,
};
use crate::budget::{BudgetGuard, MemoryBudget, vec_with_capacity_fallible};
use crate::error::{Error, Result, check_stop};
use std::sync::Arc;

const TAPS: [f32; 9] = gaussian_fir_taps();
const TILE: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rect {
    pub(super) x0: usize,
    pub(super) y0: usize,
    pub(super) x1: usize,
    pub(super) y1: usize,
}

impl Rect {
    pub(super) fn full(width: usize, height: usize) -> Self {
        Self {
            x0: 0,
            y0: 0,
            x1: width,
            y1: height,
        }
    }

    pub(super) fn width(self) -> usize {
        self.x1 - self.x0
    }
    pub(super) fn height(self) -> usize {
        self.y1 - self.y0
    }

    pub(super) fn intersection(self, other: Self) -> Option<Self> {
        let rect = Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        };
        (rect.x0 < rect.x1 && rect.y0 < rect.y1).then_some(rect)
    }

    fn half(self) -> Self {
        Self {
            x0: self.x0 / 2,
            y0: self.y0 / 2,
            x1: self.x1.div_ceil(2),
            y1: self.y1.div_ceil(2),
        }
    }

    fn contains(self, x: usize, y: usize) -> bool {
        x >= self.x0 && x < self.x1 && y >= self.y0 && y < self.y1
    }

    fn index(self, x: usize, y: usize) -> usize {
        (y - self.y0) * self.width() + x - self.x0
    }
}

#[derive(Clone, Copy)]
pub(super) struct Region<'a> {
    pub(super) pixels: [&'a [f32]; 3],
    pub(super) stride: usize,
    pub(super) rect: Rect,
}

impl Region<'_> {
    #[cfg(feature = "adaptive-rdo-polish")]
    pub(super) fn crop(self, rect: Rect) -> Self {
        debug_assert!(self.rect.intersection(rect) == Some(rect));
        let start = (rect.y0 - self.rect.y0) * self.stride + rect.x0 - self.rect.x0;
        Self {
            pixels: self.pixels.map(|plane| &plane[start..]),
            stride: self.stride,
            rect,
        }
    }

    pub(super) fn row(&self, c: usize, y: usize) -> &[f32] {
        let start = y * self.stride;
        &self.pixels[c][start..start + self.rect.width()]
    }

    pub(super) fn copy_into(self, pixels: &mut [Vec<f32>; 3], stride: usize) {
        for (c, plane) in pixels.iter_mut().enumerate() {
            for (local_y, y) in (self.rect.y0..self.rect.y1).enumerate() {
                let start = y * stride + self.rect.x0;
                plane[start..start + self.rect.width()].copy_from_slice(self.row(c, local_y));
            }
        }
    }
}

pub(super) struct SavedPixels {
    pixels: [Vec<f32>; 3],
    rect: Rect,
    _budget: BudgetGuard,
}

impl SavedPixels {
    pub(super) fn capture(region: Region<'_>, budget: Option<&Arc<MemoryBudget>>) -> Result<Self> {
        let rect = region.rect;
        let area = rect.width() * rect.height();
        let _budget = MemoryBudget::reserve_opt(budget, area as u64 * 12)?;
        let mut pixels = [Vec::new(), Vec::new(), Vec::new()];
        for (c, plane) in pixels.iter_mut().enumerate() {
            *plane = vec_with_capacity_fallible(true, area)?;
            for y in 0..rect.height() {
                plane.extend_from_slice(region.row(c, y));
            }
        }
        Ok(Self {
            pixels,
            rect,
            _budget,
        })
    }

    pub(super) fn region(&self) -> Region<'_> {
        Region {
            pixels: self.pixels.each_ref().map(Vec::as_slice),
            stride: self.rect.width(),
            rect: self.rect,
        }
    }
}

type Sums = [f64; 6];

/// Worker-local storage for evaluating proposals against a shared incumbent.
#[derive(Default)]
pub(super) struct ScoreScratch {
    rgb: [Vec<[f32; 3]>; 2],
    xyb: Vec<[f32; 3]>,
    row_moments: Vec<[f32; 3]>,
}

#[derive(Default)]
pub(super) struct Checkpoint {
    rect: Option<Rect>,
    scales: [ScaleUndo; MAX_SCALES],
}

impl Checkpoint {
    pub(super) fn clear(&mut self) {
        self.rect = None;
    }
}

#[derive(Default)]
struct ScaleUndo {
    rgb: [Vec<f32>; 3],
    channels: [ChannelUndo; 3],
}

#[derive(Default)]
struct ChannelUndo {
    xyb: Vec<f32>,
    moments: Vec<[f32; 3]>,
    tiles: Vec<Sums>,
    total: Sums,
}

pub(super) struct FrameSsim2<'a> {
    reference: &'a Ssim2Ref,
    scales: Vec<Scale>,
    base_pixels_budget: BudgetGuard,
    _working: BudgetGuard,
}

struct Scale {
    width: usize,
    height: usize,
    rgb: [Vec<f32>; 3],
    channels: [Option<Channel>; 3],
}

struct Channel {
    xyb: Vec<f32>,
    row_moments: Vec<[f32; 3]>,
    dense_offsets: Vec<[f32; 3]>,
    tiles: Vec<Sums>,
    total: Sums,
}

fn filled<T: Clone>(n: usize, value: T) -> Result<Vec<T>> {
    let mut values = vec_with_capacity_fallible(true, n)?;
    values.resize(n, value);
    Ok(values)
}

impl<'a> FrameSsim2<'a> {
    pub(super) fn new(
        reference: &'a Ssim2Ref,
        rgb: Region<'_>,
        budget: Option<&Arc<MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        debug_assert!(!reference.psy_cfg.is_frame_active());
        debug_assert_eq!(rgb.rect, Rect::full(reference.width, reference.height));
        // An active plane holds XYB, three horizontal candidate moments,
        // three dense offsets and pooled tile statistics. Reserve the
        // three scratch planes used by native dense initialization as well.
        let mut bytes = 12 * (reference.width * reference.height) as u64;
        for r in reference
            .scales
            .iter()
            .filter(|s| s.channels.iter().any(Option::is_some))
        {
            let active = r.channels.iter().flatten().count() as u64;
            let pixels = (r.w * r.h) as u64;
            let tiles = (r.w.div_ceil(TILE) * r.h.div_ceil(TILE)) as u64;
            bytes += pixels * (12 + 28 * active) + tiles * 48 * active;
        }
        let base_bytes = 12 * (reference.width * reference.height) as u64;
        let base_pixels_budget = MemoryBudget::reserve_opt(budget, base_bytes)?;
        let _working = MemoryBudget::reserve_opt(budget, bytes - base_bytes)?;
        let mut frame = Self {
            reference,
            scales: Vec::new(),
            base_pixels_budget,
            _working,
        };
        for r in reference
            .scales
            .iter()
            .take_while(|s| s.channels.iter().any(Option::is_some))
        {
            check_stop(stop)?;
            let n = r.w * r.h;
            let mut channels = [None, None, None];
            for (c, reference) in r.channels.iter().enumerate() {
                if reference.is_some() {
                    channels[c] = Some(Channel::new(r.w, r.h)?);
                }
            }
            frame.scales.push(Scale {
                width: r.w,
                height: r.h,
                rgb: [filled(n, 0.0)?, filled(n, 0.0)?, filled(n, 0.0)?],
                channels,
            });
        }
        frame.replace_pixels(rgb, false, stop)?;
        frame.anchor(stop)?;
        Ok(frame)
    }

    fn anchor(&mut self, stop: Option<&dyn enough::Stop>) -> Result<()> {
        let n = self.reference.width * self.reference.height;
        let mut input = filled(n, 0.0)?;
        let mut horizontal = filled(n, 0.0)?;
        let mut output = filled(n, 0.0)?;
        for (scale, r) in self.scales.iter_mut().zip(&self.reference.scales) {
            let n = scale.width * scale.height;
            for (channel, reference) in scale.channels.iter_mut().zip(&r.channels) {
                if let (Some(ch), Some(reference)) = (channel, reference) {
                    ch.anchor(
                        reference,
                        scale.width,
                        scale.height,
                        [&mut input[..n], &mut horizontal[..n], &mut output[..n]],
                        stop,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn pixels(&self) -> Region<'_> {
        let s = &self.scales[0];
        Region {
            pixels: s.rgb.each_ref().map(Vec::as_slice),
            stride: s.width,
            rect: Rect::full(s.width, s.height),
        }
    }

    pub(super) fn into_pixels(mut self) -> ([Vec<f32>; 3], BudgetGuard) {
        (
            core::mem::take(&mut self.scales[0].rgb),
            self.base_pixels_budget,
        )
    }

    pub(super) fn loss(&self) -> f64 {
        (100.0 - ssim2_transform(self.weighted_sum())).max(0.0)
    }

    pub(super) fn weighted_sum(&self) -> f64 {
        self.scales
            .iter()
            .enumerate()
            .map(|(s, scale)| {
                let reciproc = 1.0 / (scale.width * scale.height) as f64;
                scale
                    .channels
                    .iter()
                    .enumerate()
                    .filter_map(|(c, ch)| {
                        let sum = ch.as_ref()?.total;
                        Some(self.weighted_channel(s, c, sum, reciproc))
                    })
                    .sum::<f64>()
            })
            .sum::<f64>()
    }

    fn weighted_channel(&self, scale: usize, channel: usize, sum: Sums, reciproc: f64) -> f64 {
        let base = (channel * self.reference.n_scales_total + scale) * 6;
        let w = &SSIM2_WEIGHTS[base..base + 6];
        w[0] * (sum[0] * reciproc)
            + w[3] * (sum[3] * reciproc).max(0.0).sqrt().sqrt()
            + w[1] * (sum[1] * reciproc)
            + w[4] * (sum[4] * reciproc).max(0.0).sqrt().sqrt()
            + w[2] * (sum[2] * reciproc)
            + w[5] * (sum[5] * reciproc).max(0.0).sqrt().sqrt()
    }

    /// Compute the same loss as apply() without mutating the incumbent or
    /// copying its checkpoint. Only the changed RGB, XYB and moment rows
    /// are temporary. Every unaffected sample comes from the shared frame.
    pub(super) fn score_region(
        &self,
        rgb: Region<'_>,
        scratch: &mut ScoreScratch,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f64> {
        let weighted = self.score_region_weighted_sum(rgb, scratch, stop)?;
        Ok((100.0 - ssim2_transform(weighted)).max(0.0))
    }

    pub(super) fn score_region_weighted_sum(
        &self,
        rgb: Region<'_>,
        scratch: &mut ScoreScratch,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f64> {
        let mut rect = rgb.rect;
        let mut current = 0;
        let plane = &mut scratch.rgb[current];
        resize_patch(plane, rect)?;
        for (y, row) in plane.chunks_exact_mut(rect.width()).enumerate() {
            let [r, g, b] = core::array::from_fn(|c| rgb.row(c, y));
            for (i, dst) in row.iter_mut().enumerate() {
                *dst = [r[i], g[i], b[i]];
            }
        }
        let mut weighted = 0.0;
        for (s, scale) in self.scales.iter().enumerate() {
            check_stop(stop)?;
            let pixels = &scratch.rgb[current];
            let intensity = self.reference.intensity_scale;
            resize_patch(&mut scratch.xyb, rect)?;
            convert_patch(pixels, &mut scratch.xyb, intensity, s == 0);
            let reciproc = 1.0 / (scale.width * scale.height) as f64;
            let mut scale_weight = 0.0;
            for (c, candidate) in scale.channels.iter().enumerate() {
                if let (Some(ch), Some(reference)) =
                    (candidate, &self.reference.scales[s].channels[c])
                {
                    let sum = ch.score_patch(
                        reference,
                        (scale.width, scale.height),
                        rect,
                        c,
                        &scratch.xyb,
                        &mut scratch.row_moments,
                        stop,
                    )?;
                    scale_weight += self.weighted_channel(s, c, sum, reciproc);
                }
            }
            weighted += scale_weight;
            if s + 1 < self.scales.len() {
                let [a, b] = &mut scratch.rgb;
                let (src, dst) = if current == 0 { (a, b) } else { (b, a) };
                let half = rect.half();
                resize_patch(dst, half)?;
                scale.downsample_patch(rect, src, half, dst);
                rect = half;
                current ^= 1;
            }
        }
        Ok(weighted)
    }

    /// Pooled error per visible pixel in a block-aligned proposal.
    pub(super) fn block_deficit_density(&self, blocks: GroupRect) -> f64 {
        let rect = Rect {
            x0: blocks.x * BLOCK_DIM,
            y0: blocks.y * BLOCK_DIM,
            x1: ((blocks.x + blocks.w) * BLOCK_DIM).min(self.reference.width),
            y1: ((blocks.y + blocks.h) * BLOCK_DIM).min(self.reference.height),
        };
        self.region_deficit(rect) / (rect.width() * rect.height()) as f64
    }

    /// Spatial share of the incumbent's pooled error, using the moments
    /// already kept for checkpoints. Coarse cells contribute proportionally
    /// to their overlap. This ranks proposals; loss() judges the actual edit.
    pub(super) fn region_deficit(&self, mut rect: Rect) -> f64 {
        let mut deficit = 0.0;
        for (s, scale) in self.scales.iter().enumerate() {
            let tiles = tile_bounds(rect);
            let tiles_x = scale.width.div_ceil(TILE);
            let pixels = (scale.width * scale.height) as f64;
            for (c, channel) in scale.channels.iter().enumerate() {
                let Some(ch) = channel else { continue };
                let base = (c * self.reference.n_scales_total + s) * 6;
                let weights: [f64; 6] = core::array::from_fn(|i| {
                    let total = ch.total[i];
                    if i < 3 {
                        SSIM2_WEIGHTS[base + i] / pixels
                    } else if total > 0.0 {
                        SSIM2_WEIGHTS[base + i] * (total / pixels).sqrt().sqrt() / total
                    } else {
                        0.0
                    }
                });
                for ty in tiles.y0..tiles.y1 {
                    let y0 = ty * TILE;
                    let y1 = (y0 + TILE).min(scale.height);
                    let overlap_h = rect.y1.min(y1) - rect.y0.max(y0);
                    for tx in tiles.x0..tiles.x1 {
                        let x0 = tx * TILE;
                        let x1 = (x0 + TILE).min(scale.width);
                        let overlap_w = rect.x1.min(x1) - rect.x0.max(x0);
                        let share = (overlap_w * overlap_h) as f64 / ((x1 - x0) * (y1 - y0)) as f64;
                        let sum = ch.tiles[ty * tiles_x + tx]
                            .iter()
                            .zip(weights)
                            .map(|(v, w)| v * w)
                            .sum::<f64>();
                        deficit += share * sum;
                    }
                }
            }
            rect = rect.half();
        }
        deficit
    }

    pub(super) fn apply(
        &mut self,
        rgb: Region<'_>,
        checkpoint: &mut Checkpoint,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        debug_assert!(checkpoint.rect.is_none());
        let mut rect = rgb.rect;
        for (saved, scale) in checkpoint.scales.iter_mut().zip(&self.scales) {
            for (s, rgb) in saved.rgb.iter_mut().zip(&scale.rgb) {
                save_rect(s, rgb, scale.width, rect)?;
            }
            let blurred = blur_bounds(rect, scale.width, scale.height);
            let rows = Rect {
                y0: rect.y0,
                y1: rect.y1,
                ..blurred
            };
            let tile_rect = tile_bounds(blurred);
            for (saved, ch) in saved.channels.iter_mut().zip(&scale.channels) {
                if let Some(ch) = ch {
                    save_rect(&mut saved.xyb, &ch.xyb, scale.width, rect)?;
                    save_rect(&mut saved.moments, &ch.row_moments, scale.width, rows)?;
                    save_rect(
                        &mut saved.tiles,
                        &ch.tiles,
                        scale.width.div_ceil(TILE),
                        tile_rect,
                    )?;
                    saved.total = ch.total;
                }
            }
            rect = rect.half();
        }
        checkpoint.rect = Some(rgb.rect);
        if let Err(error) = self.replace_pixels(rgb, true, stop) {
            self.restore(checkpoint);
            return Err(error);
        }
        Ok(())
    }

    pub(super) fn apply_quoted(
        &mut self,
        rgb: Region<'_>,
        quoted_loss: f64,
        checkpoint: &mut Checkpoint,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        self.apply_quoted_score(rgb, quoted_loss, checkpoint, stop, Self::loss)
    }

    pub(super) fn apply_quoted_score(
        &mut self,
        rgb: Region<'_>,
        quote: f64,
        checkpoint: &mut Checkpoint,
        stop: Option<&dyn enough::Stop>,
        measure: impl Fn(&Self) -> f64,
    ) -> Result<()> {
        self.apply(rgb, checkpoint, stop)?;
        if measure(self).to_bits() != quote.to_bits() {
            self.restore(checkpoint);
            return Err(Error::InvalidInput(
                "checkpointed SSIMULACRA2 score disagrees with its read-only quote".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn restore(&mut self, checkpoint: &mut Checkpoint) {
        self.transfer::<false>(checkpoint);
        checkpoint.clear();
    }

    /// Exchange the active region with a saved state. After a successful
    /// trial this restores the incumbent and retains the trial for installation.
    pub(super) fn exchange(&mut self, checkpoint: &mut Checkpoint) -> Rect {
        self.transfer::<true>(checkpoint)
    }

    fn transfer<const SWAP: bool>(&mut self, checkpoint: &mut Checkpoint) -> Rect {
        let original = checkpoint.rect.expect("checkpoint has a live trial");
        let mut rect = original;
        for (saved, scale) in checkpoint.scales.iter_mut().zip(&mut self.scales) {
            for (s, rgb) in saved.rgb.iter_mut().zip(&mut scale.rgb) {
                transfer_rect::<_, SWAP>(s, rgb, scale.width, rect);
            }
            let blurred = blur_bounds(rect, scale.width, scale.height);
            let rows = Rect {
                y0: rect.y0,
                y1: rect.y1,
                ..blurred
            };
            let tile_rect = tile_bounds(blurred);
            for (saved, ch) in saved.channels.iter_mut().zip(&mut scale.channels) {
                if let Some(ch) = ch {
                    transfer_rect::<_, SWAP>(&mut saved.xyb, &mut ch.xyb, scale.width, rect);
                    transfer_rect::<_, SWAP>(
                        &mut saved.moments,
                        &mut ch.row_moments,
                        scale.width,
                        rows,
                    );
                    transfer_rect::<_, SWAP>(
                        &mut saved.tiles,
                        &mut ch.tiles,
                        scale.width.div_ceil(TILE),
                        tile_rect,
                    );
                    if SWAP {
                        core::mem::swap(&mut ch.total, &mut saved.total);
                    } else {
                        ch.total = saved.total;
                    }
                }
            }
            rect = rect.half();
        }
        original
    }

    pub(super) fn keep(&mut self, checkpoint: &mut Checkpoint) {
        debug_assert!(checkpoint.rect.is_some());
        checkpoint.clear();
    }

    fn replace_pixels(
        &mut self,
        rgb: Region<'_>,
        update_tiles: bool,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        let mut rect = rgb.rect;
        let s = &mut self.scales[0];
        for (c, plane) in s.rgb.iter_mut().enumerate() {
            for (dy, y) in (rect.y0..rect.y1).enumerate() {
                let off = y * s.width;
                plane[off + rect.x0..off + rect.x1].copy_from_slice(rgb.row(c, dy));
            }
        }
        for i in 0..self.scales.len() {
            check_stop(stop)?;
            let (previous, tail) = self.scales.split_at_mut(i);
            let s = &mut tail[0];
            if let Some(prev) = previous.last() {
                s.downsample(prev, rect);
            }
            let size = self.reference.intensity_scale;
            s.convert(rect, size, i == 0);
            let blurred = blur_bounds(rect, s.width, s.height);
            for (a, b) in s
                .channels
                .iter_mut()
                .zip(&self.reference.scales[i].channels)
            {
                if let (Some(candidate), Some(source)) = (a, b) {
                    candidate.update_rows(source, s.width, rect, blurred, stop)?;
                    if update_tiles {
                        candidate
                            .refresh_tiles::<false>(source, s.width, s.height, blurred, stop)?;
                    }
                }
            }
            rect = rect.half();
        }
        Ok(())
    }
}

fn blur_bounds(dirty: Rect, w: usize, h: usize) -> Rect {
    Rect {
        x0: dirty.x0.saturating_sub(4),
        y0: dirty.y0.saturating_sub(4),
        x1: (dirty.x1 + 4).min(w),
        y1: (dirty.y1 + 4).min(h),
    }
}

fn tile_bounds(r: Rect) -> Rect {
    Rect {
        x0: r.x0 / TILE,
        y0: r.y0 / TILE,
        x1: r.x1.div_ceil(TILE),
        y1: r.y1.div_ceil(TILE),
    }
}

fn resize_patch<T: Copy + Default>(dst: &mut Vec<T>, rect: Rect) -> Result<()> {
    let len = rect.width() * rect.height();
    dst.try_reserve(len.saturating_sub(dst.len()))?;
    dst.resize(len, T::default());
    Ok(())
}

#[archmage::attune(dispatch)]
fn convert_patch(rgb: &[[f32; 3]], xyb: &mut [[f32; 3]], intensity: f32, luma_only: bool) {
    if luma_only {
        for (&[r, g, b], dst) in rgb.iter().zip(xyb) {
            dst[1] = linear_rgb_to_pos_y(r, g, b, intensity);
        }
    } else {
        for (&[r, g, b], dst) in rgb.iter().zip(xyb) {
            *dst = linear_rgb_to_pos_xyb(r, g, b, intensity);
        }
    }
}

fn save_rect<T: Copy>(dst: &mut Vec<T>, src: &[T], stride: usize, rect: Rect) -> Result<()> {
    dst.clear();
    dst.try_reserve(rect.width() * rect.height())?;
    for row in src.chunks_exact(stride).take(rect.y1).skip(rect.y0) {
        dst.extend_from_slice(&row[rect.x0..rect.x1]);
    }
    Ok(())
}

fn transfer_rect<T: Copy, const SWAP: bool>(
    saved: &mut [T],
    active: &mut [T],
    stride: usize,
    rect: Rect,
) {
    for (row, saved) in active
        .chunks_exact_mut(stride)
        .take(rect.y1)
        .skip(rect.y0)
        .zip(saved.chunks_exact_mut(rect.width()))
    {
        let active = &mut row[rect.x0..rect.x1];
        if SWAP {
            active.swap_with_slice(saved);
        } else {
            active.copy_from_slice(saved);
        }
    }
}

impl Scale {
    fn downsample(&mut self, previous: &Self, rect: Rect) {
        let pw = previous.width;
        for (dst, src) in self.rgb.iter_mut().zip(&previous.rgb) {
            for y in rect.y0..rect.y1 {
                let y0 = 2 * y * pw;
                let y1 = (2 * y + 1).min(previous.height - 1) * pw;
                for x in rect.x0..rect.x1 {
                    let x0 = 2 * x;
                    let x1 = (x0 + 1).min(pw - 1);
                    dst[y * self.width + x] =
                        (src[y0 + x0] + src[y0 + x1] + src[y1 + x0] + src[y1 + x1]) * 0.25;
                }
            }
        }
    }

    fn downsample_patch(&self, rect: Rect, pixels: &[[f32; 3]], half: Rect, dst: &mut [[f32; 3]]) {
        let sample = |x, y| {
            if rect.contains(x, y) {
                pixels[rect.index(x, y)]
            } else {
                let idx = y * self.width + x;
                self.rgb.each_ref().map(|plane| plane[idx])
            }
        };
        for y in half.y0..half.y1 {
            let y0 = y * 2;
            let y1 = (y0 + 1).min(self.height - 1);
            for x in half.x0..half.x1 {
                let x0 = x * 2;
                let x1 = (x0 + 1).min(self.width - 1);
                let p00 = sample(x0, y0);
                let p01 = sample(x1, y0);
                let p10 = sample(x0, y1);
                let p11 = sample(x1, y1);
                dst[half.index(x, y)] =
                    core::array::from_fn(|c| (p00[c] + p01[c] + p10[c] + p11[c]) * 0.25);
            }
        }
    }

    #[archmage::attune(dispatch)]
    fn convert(&mut self, rect: Rect, intensity: f32, luminance_only: bool) {
        let [r, g, b] = &self.rgb;
        let [x, y, blue] = &mut self.channels;
        for row in rect.y0..rect.y1 {
            let start = row * self.width;
            for ix in start + rect.x0..start + rect.x1 {
                if luminance_only {
                    y.as_mut().expect("scale-zero luma").xyb[ix] =
                        linear_rgb_to_pos_y(r[ix], g[ix], b[ix], intensity);
                } else {
                    let p = linear_rgb_to_pos_xyb(r[ix], g[ix], b[ix], intensity);
                    if let Some(x) = &mut *x {
                        x.xyb[ix] = p[0];
                    }
                    if let Some(y) = &mut *y {
                        y.xyb[ix] = p[1];
                    }
                    if let Some(b) = &mut *blue {
                        b.xyb[ix] = p[2];
                    }
                }
            }
        }
    }
}

impl Channel {
    fn new(w: usize, h: usize) -> Result<Self> {
        let n = w * h;
        Ok(Self {
            xyb: filled(n, 0.0)?,
            row_moments: filled(n, [0.0; 3])?,
            dense_offsets: filled(n, [0.0; 3])?,
            tiles: filled(w.div_ceil(TILE) * h.div_ceil(TILE), [0.0; 6])?,
            total: [0.0; 6],
        })
    }

    fn anchor(
        &mut self,
        reference: &RefChannel,
        w: usize,
        h: usize,
        work: [&mut [f32]; 3],
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        let [input, horizontal, output] = work;
        for component in 0..3 {
            check_stop(stop)?;
            let src = if component == 0 {
                &self.xyb
            } else {
                let second = if component == 1 {
                    &self.xyb
                } else {
                    &reference.xyb1
                };
                for (dst, (&a, &b)) in input.iter_mut().zip(self.xyb.iter().zip(second)) {
                    *dst = a * b;
                }
                &*input
            };
            fast_gaussian_2d(src, w, h, horizontal, output);
            for (offset, &v) in self.dense_offsets.iter_mut().zip(&*output) {
                offset[component] = v;
            }
        }
        self.refresh_tiles::<true>(reference, w, h, Rect::full(w, h), stop)
    }

    #[archmage::attune(dispatch)]
    fn update_rows(
        &mut self,
        reference: &RefChannel,
        w: usize,
        dirty: Rect,
        blurred: Rect,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        for y in dirty.y0..dirty.y1 {
            check_stop(stop)?;
            let off = y * w;
            for x in blurred.x0..blurred.x1 {
                self.row_moments[off + x] = convolve(x, w, |ix| {
                    let p = self.xyb[off + ix];
                    [p, p * p, p * reference.xyb1[off + ix]]
                });
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[archmage::attune(dispatch)]
    fn score_patch(
        &self,
        reference: &RefChannel,
        (w, h): (usize, usize),
        rect: Rect,
        channel: usize,
        patch: &[[f32; 3]],
        rows: &mut Vec<[f32; 3]>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Sums> {
        let blurred = blur_bounds(rect, w, h);
        let changed_rows = Rect {
            y0: rect.y0,
            y1: rect.y1,
            ..blurred
        };
        resize_patch(rows, changed_rows)?;
        let radius = TAPS.len() / 2;
        let interior_x = rect.x0 + radius..rect.x1.saturating_sub(radius);
        let interior_y = rect.y0 + radius..rect.y1.saturating_sub(radius);
        let patch_stride = rect.width();
        let row_stride = changed_rows.width();
        let sample = |x, y| {
            if rect.contains(x, y) {
                patch[rect.index(x, y)][channel]
            } else {
                self.xyb[y * w + x]
            }
        };
        for y in rect.y0..rect.y1 {
            check_stop(stop)?;
            let off = y * w;
            let py = (y - rect.y0) * patch_stride;
            let patch_row = &patch[py..py + patch_stride];
            for x in blurred.x0..blurred.x1 {
                let moments = if interior_x.contains(&x) {
                    let first = x - radius;
                    let px = first - rect.x0;
                    let candidates = &patch_row[px..px + TAPS.len()];
                    let reference = &reference.xyb1[off + first..off + first + TAPS.len()];
                    convolve(radius, TAPS.len(), |k| {
                        let p = candidates[k][channel];
                        [p, p * p, p * reference[k]]
                    })
                } else {
                    convolve(x, w, |ix| {
                        let p = sample(ix, y);
                        [p, p * p, p * reference.xyb1[off + ix]]
                    })
                };
                rows[changed_rows.index(x, y)] = moments;
            }
        }
        let mut total = self.total;
        let tiles = tile_bounds(blurred);
        let tiles_w = w.div_ceil(TILE);
        for ty in tiles.y0..tiles.y1 {
            check_stop(stop)?;
            for tx in tiles.x0..tiles.x1 {
                let sums = tile_sums(reference, (w, h), (tx, ty), sample, |x, y| {
                    let ix = y * w + x;
                    let mut moments = if interior_y.contains(&y)
                        && (changed_rows.x0..changed_rows.x1).contains(&x)
                    {
                        let start = changed_rows.index(x, y - radius);
                        convolve(radius, TAPS.len(), |k| rows[start + k * row_stride])
                    } else {
                        convolve(y, h, |iy| {
                            if changed_rows.contains(x, iy) {
                                rows[changed_rows.index(x, iy)]
                            } else {
                                self.row_moments[iy * w + x]
                            }
                        })
                    };
                    for (value, offset) in moments.iter_mut().zip(self.dense_offsets[ix]) {
                        *value += offset;
                    }
                    moments
                });
                add_tile_delta(&mut total, sums, self.tiles[ty * tiles_w + tx]);
            }
        }
        Ok(total)
    }

    // The initial read also converts native moments to offsets. This shares
    // the finite convolution with tile pooling and keeps its rounding.
    #[archmage::attune(dispatch)]
    fn refresh_tiles<const ANCHOR: bool>(
        &mut self,
        reference: &RefChannel,
        w: usize,
        h: usize,
        blurred: Rect,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        let tiles_w = w.div_ceil(TILE);
        let tiles = tile_bounds(blurred);
        for ty in tiles.y0..tiles.y1 {
            check_stop(stop)?;
            for tx in tiles.x0..tiles.x1 {
                let sums = tile_sums(
                    reference,
                    (w, h),
                    (tx, ty),
                    |x, y| self.xyb[y * w + x],
                    |x, y| {
                        let ix = y * w + x;
                        let mut moments = convolve(y, h, |iy| self.row_moments[iy * w + x]);
                        if ANCHOR {
                            for (dense, finite) in self.dense_offsets[ix].iter_mut().zip(moments) {
                                *dense -= finite;
                            }
                        }
                        for (value, offset) in moments.iter_mut().zip(self.dense_offsets[ix]) {
                            *value += offset;
                        }
                        moments
                    },
                );
                let old = &mut self.tiles[ty * tiles_w + tx];
                add_tile_delta(&mut self.total, sums, *old);
                *old = sums;
            }
        }
        Ok(())
    }
}

#[inline]
fn add_tile_delta(total: &mut Sums, new: Sums, previous: Sums) {
    for (acc, (new, prior)) in total.iter_mut().zip(new.into_iter().zip(previous)) {
        *acc += new - prior;
    }
}

#[inline]
fn tile_sums(
    reference: &RefChannel,
    (w, h): (usize, usize),
    (tx, ty): (usize, usize),
    sample: impl Fn(usize, usize) -> f32,
    mut moments: impl FnMut(usize, usize) -> [f32; 3],
) -> Sums {
    let mut sums = [0.0; 6];
    for y in ty * TILE..((ty + 1) * TILE).min(h) {
        for x in tx * TILE..((tx + 1) * TILE).min(w) {
            let ix = y * w + x;
            let (m1, s11) = (reference.mu1[ix], reference.s11[ix]);
            let [m2, s22, s12] = moments(x, y);
            let dm = m1 - m2;
            let num_m = 1.0 - dm * dm;
            let num_s = 2.0 * (s12 - m1 * m2) + K_C2;
            let denom_s = (s11 - m1 * m1) + (s22 - m2 * m2) + K_C2;
            let d = (1.0 - f64::from(num_m * num_s / denom_s)).max(0.0);
            let num = 1.0 + f64::from((sample(x, y) - m2).abs());
            let den = 1.0 + f64::from((reference.xyb1[ix] - m1).abs());
            let edge = num / den - 1.0;
            let a = edge.max(0.0);
            let l = (-edge).max(0.0);
            sums[0] += d;
            sums[1] += a;
            sums[2] += l;
            sums[3] += to_4th(d);
            sums[4] += to_4th(a);
            sums[5] += to_4th(l);
        }
    }
    sums
}

#[inline(always)]
fn convolve<const N: usize>(
    position: usize,
    len: usize,
    mut sample: impl FnMut(usize) -> [f32; N],
) -> [f32; N] {
    let mut sum = [0.0; N];
    let start = 4usize.saturating_sub(position);
    let end = (len + 4 - position).min(TAPS.len());
    for (k, &w) in TAPS.iter().enumerate().take(end).skip(start) {
        let v = sample(position + k - 4);
        for (dst, p) in sum.iter_mut().zip(v) {
            *dst = w.mul_add(p, *dst);
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vardct::{jxl_psy::JxlPsyConfig, tuning_policy::ssim2_knobs};

    #[test]
    fn read_only_region_matches_checkpoint_installation() {
        let (width, height, stride) = (137, 113, 144);
        let source = (0..width * height * 3)
            .map(|i| ((i * 53) % 1021) as f32 / 1021.0)
            .collect::<Vec<_>>();
        let planes: [Vec<f32>; 3] = core::array::from_fn(|c| {
            let mut plane = vec![0.0; stride * height];
            for y in 0..height {
                for x in 0..width {
                    plane[y * stride + x] = source[3 * (y * width + x) + c] * 0.98;
                }
            }
            plane
        });
        let psy = JxlPsyConfig {
            frame_w: 0.0,
            ..JxlPsyConfig::from_knobs(&ssim2_knobs())
        };
        let reference =
            Ssim2Ref::new_interleaved_with_psy(&source, width, height, 255.0, psy).unwrap();
        let mut frame = FrameSsim2::new(
            &reference,
            Region {
                pixels: planes.each_ref().map(Vec::as_slice),
                stride,
                rect: Rect::full(width, height),
            },
            None,
            None,
        )
        .unwrap();
        let mut scratch = ScoreScratch::default();
        let mut checkpoint = Checkpoint::default();
        for (x0, y0, x1, y1) in [(0, 0, 11, 19), (17, 23, 68, 44), (103, 79, 137, 113)] {
            let rect = Rect { x0, y0, x1, y1 };
            let pitch = rect.width() + 5;
            let patch: [Vec<f32>; 3] = core::array::from_fn(|c| {
                (0..pitch * rect.height())
                    .map(|i| ((i * 101 + c * 11) % 239) as f32 / 240.0)
                    .collect()
            });
            let trial = Region {
                pixels: patch.each_ref().map(Vec::as_slice),
                stride: pitch,
                rect,
            };
            let before = frame.loss().to_bits();
            let prediction = frame.score_region(trial, &mut scratch, None).unwrap();
            assert_eq!(frame.loss().to_bits(), before);
            frame.apply(trial, &mut checkpoint, None).unwrap();
            assert_eq!(prediction.to_bits(), frame.loss().to_bits(), "{rect:?}");
            frame.keep(&mut checkpoint);
        }
    }
}
