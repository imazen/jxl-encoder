// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::{Proposal, SelectedModel};
use crate::budget::{BudgetGuard, MemoryBudget};
use crate::error::{Error, Result, check_stop};
use crate::modular::channel::ModularImage;
use crate::modular::tree::{Tree, tree_from_wire_tokens};
use crate::modular::tree_learn::{WpCacheMode, collect_residuals_with_tree_offset_with_budget_wp};
use crate::modular::tree_revisit::TreeRaster;
use crate::vardct::ac_strategy::{AcStrategyMap, NUM_RAW_STRATEGIES};
use crate::vardct::adaptive_rdo::llf::Projection;
use crate::vardct::adaptive_rdo::study_arm;
use crate::vardct::bitstream::{PreparedVarDctFrame, build_vardct_dc_stream_image};
use crate::vardct::common::{BLOCK_DIM, DC_GROUP_DIM_IN_BLOCKS, DCT_BLOCK_SIZE};
use crate::vardct::dc_entropy_refit::{LiteralPrices, adaptive::refresh_code};
use crate::vardct::dc_tree_rate::local::LocalDcRates;
use crate::vardct::encoder::VarDctEncoder;
use crate::vardct::entropy_code::BuiltEntropyCode;
use crate::vardct::mode2_loop::extraslow_terminal::{source_to_linear, source_to_linear_in_place};
use crate::vardct::mode2_loop::ssim2_checkpoint::Rect;
use core::ops::Range;
use std::sync::OnceLock;

const TILE: usize = 32;
const MARGIN: usize = 8;
const REACH: usize = 24;
const MAX_BITS: f64 = 8.0;
const CHANNELS: [usize; 3] = [1, 0, 2];

type Planes = [Vec<f32>; 3];

pub(in crate::vardct) struct AcCapture {
    pub(in crate::vardct) pixels: Planes,
    pub(in crate::vardct) rates: [f32; 2],
    pub(in crate::vardct) _memory: BudgetGuard,
}

#[derive(Clone, Copy)]
pub(in crate::vardct) struct Input<'a> {
    pub(in crate::vardct) ac: &'a AcCapture,
    pub(in crate::vardct) source_xyb: [&'a [f32]; 3],
    pub(in crate::vardct) stride: usize,
}

pub(in crate::vardct) fn enabled() -> bool {
    study_arm("IMAZEN_JXLRDO_ADAPTIVE_DC_POLISH").as_deref() == Some("source-v1".as_ref())
}

#[derive(Clone, Copy)]
struct Owner {
    x: usize,
    y: usize,
    raw: u8,
    w: usize,
    h: usize,
}

impl Owner {
    fn bounds(self) -> Rect {
        Rect {
            x0: self.x * BLOCK_DIM,
            y0: self.y * BLOCK_DIM,
            x1: (self.x + self.w) * BLOCK_DIM,
            y1: (self.y + self.h) * BLOCK_DIM,
        }
    }

    fn area(self) -> usize {
        self.w * self.h * DCT_BLOCK_SIZE
    }
}

struct Basis {
    projection: Projection,
    impulses: Vec<OnceLock<Vec<f32>>>,
}

impl Basis {
    fn impulse(&self, owner: Owner, cell: usize) -> &[f32] {
        self.impulses[cell].get_or_init(|| {
            let n = owner.w * owner.h;
            let mut coeffs = vec![0.0; owner.area()];
            let mut output = vec![0.0; owner.area()];
            let mut input = [0.0; 256];
            input[cell] = 1.0;
            self.projection
                .render(&input[..n], &mut coeffs, &mut output);
            output
        })
    }
}

struct Layout {
    owners: Vec<Owner>,
    cover: Vec<usize>,
    bases: [OnceLock<Basis>; NUM_RAW_STRATEGIES],
    _memory: BudgetGuard,
}

impl Layout {
    fn new(
        layout: &AcStrategyMap,
        encoder: &VarDctEncoder,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        let (w, h) = (layout.xsize_blocks, layout.ysize_blocks);
        let mut used = [false; NUM_RAW_STRATEGIES];
        let mut cover = vec![0; w * h];
        let mut owners = Vec::new();
        let mut bytes = (w * h) as u64 * (size_of::<Owner>() + size_of::<usize>()) as u64;
        for y in 0..h {
            check_stop(stop)?;
            for x in 0..w {
                if !layout.is_first(x, y) {
                    continue;
                }
                let raw = layout.raw_strategy(x, y);
                let shape = Owner {
                    x,
                    y,
                    raw,
                    w: layout.covered_blocks_x(x, y),
                    h: layout.covered_blocks_y(x, y),
                };
                let cells = shape.w * shape.h;
                if !core::mem::replace(&mut used[raw as usize], true) {
                    bytes += (cells * (cells + shape.area()) * size_of::<f32>()) as u64;
                }
                for row in y..y + shape.h {
                    cover[row * w + x..][..shape.w].fill(owners.len());
                }
                owners.push(shape);
            }
        }
        let _memory = MemoryBudget::reserve_opt(encoder.budget.as_ref(), bytes)?;
        Ok(Self {
            owners,
            cover,
            bases: core::array::from_fn(|_| OnceLock::new()),
            _memory,
        })
    }

    fn basis(&self, owner: Owner) -> &Basis {
        self.bases[owner.raw as usize].get_or_init(|| Basis {
            projection: Projection::new(owner.raw),
            impulses: (0..owner.w * owner.h).map(|_| OnceLock::new()).collect(),
        })
    }
}

struct Frame<'a> {
    layout: Layout,
    raw: Planes,
    decoded: Planes,
    recon: Planes,
    ref_xyb: [&'a [f32]; 3],
    ref_stride: usize,
    visible: (usize, usize),
    cells: (usize, usize),
    source_dc: &'a Planes,
    steps: [f32; 3],
    cfl: [f32; 3],
    smooth: bool,
    rates: [f32; 2],
    _memory: BudgetGuard,
}

impl Frame<'_> {
    fn value(&self, [x, y, b]: [i32; 3], fused: bool) -> [f32; 3] {
        let y = y as f32;
        let mut dc = [x as f32, y, b as f32];
        for c in [0, 2] {
            dc[c] = if fused {
                y.mul_add(self.cfl[c], dc[c])
            } else {
                y * self.cfl[c] + dc[c]
            };
        }
        core::array::from_fn(|c| dc[c] * self.steps[c])
    }

    fn new<'a>(
        encoder: &VarDctEncoder,
        frame: &PreparedVarDctFrame<'_>,
        source_dc: &'a Planes,
        input: Input<'a>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Frame<'a>> {
        let (w, h) = (frame.width, frame.height);
        let (xb, yb) = (frame.xsize_blocks, frame.ysize_blocks);
        let _memory =
            MemoryBudget::reserve_opt(encoder.budget.as_ref(), (w * h * 12 + xb * yb * 24) as u64)?;
        let params = frame.params;
        let dc_mul = (1u32 << params.extra_dc_precision) as f32;
        let mut this = Frame {
            layout: Layout::new(frame.ac_strategy, encoder, stop)?,
            raw: core::array::from_fn(|_| vec![0.0; xb * yb]),
            decoded: core::array::from_fn(|_| vec![0.0; xb * yb]),
            recon: input.ac.pixels.clone(),
            ref_xyb: input.source_xyb,
            ref_stride: input.stride,
            visible: (w, h),
            cells: (xb, yb),
            source_dc,
            steps: params
                .inv_dc_quant
                .map(|q| (q * params.scale_dc * dc_mul).recip()),
            cfl: params.dc_cfl_factors(),
            smooth: params
                .dc_adaptive_smoothing(encoder.resolved_improvements.dc_adaptive_smoothing),
            rates: input.ac.rates,
            _memory,
        };
        for y in 0..yb {
            check_stop(stop)?;
            for x in 0..xb {
                let start = x / DC_GROUP_DIM_IN_BLOCKS * DC_GROUP_DIM_IN_BLOCKS;
                let span = (xb - start).min(DC_GROUP_DIM_IN_BLOCKS);
                let fused = x - start < span / 8 * 8;
                let dc = this.value(core::array::from_fn(|c| frame.quant_dc[c][y][x]), fused);
                for (c, value) in dc.into_iter().enumerate() {
                    this.raw[c][y * xb + x] = value;
                }
            }
        }
        let all = Rect::full(xb, yb);
        for y in 0..yb {
            check_stop(stop)?;
            for x in 0..xb {
                let dc = decoded_cell(&this.raw, all, x, y, this.steps, this.smooth);
                for (c, value) in dc.into_iter().enumerate() {
                    this.decoded[c][y * xb + x] = value;
                }
            }
        }
        let mut coeffs = vec![0.0; 16384];
        let mut pixels = vec![0.0; 16384];
        let mut cells = [0.0; 256];
        for &owner in &this.layout.owners {
            check_stop(stop)?;
            let basis = this.layout.basis(owner);
            let rect = owner
                .bounds()
                .intersection(Rect::full(w, h))
                .expect("visible owner");
            for c in 0..3 {
                for y in 0..owner.h {
                    for x in 0..owner.w {
                        let i = (owner.y + y) * xb + owner.x + x;
                        cells[y * owner.w + x] = this.decoded[c][i] - source_dc[c][i];
                    }
                }
                basis
                    .projection
                    .render(&cells[..owner.w * owner.h], &mut coeffs, &mut pixels);
                for y in 0..rect.height() {
                    let at = (rect.y0 + y) * w + rect.x0;
                    let sample = y * owner.w * BLOCK_DIM;
                    for (p, &d) in this.recon[c][at..][..rect.width()]
                        .iter_mut()
                        .zip(&pixels[sample..][..rect.width()])
                    {
                        *p += d;
                    }
                }
            }
        }
        Ok(this)
    }
}

fn decoded_cell(
    raw: &Planes,
    bounds: Rect,
    x: usize,
    y: usize,
    steps: [f32; 3],
    smooth: bool,
) -> [f32; 3] {
    const SIDE: f32 = 0.203_451_4;
    const CORNER: f32 = 0.033_482_92;
    const CENTER: f32 = 1.0 - 4.0 * (SIDE + CORNER);
    let w = bounds.width();
    let i = (y - bounds.y0) * w + x - bounds.x0;
    let center = core::array::from_fn(|c| raw[c][i]);
    if !smooth || x == bounds.x0 || y == bounds.y0 || x + 1 == bounds.x1 || y + 1 == bounds.y1 {
        return center;
    }
    let average: [f32; 3] = core::array::from_fn(|c| {
        let p = &raw[c];
        let side = p[i - w] + p[i + w] + p[i - 1] + p[i + 1];
        let corner = p[i - w - 1] + p[i - w + 1] + p[i + w - 1] + p[i + w + 1];
        corner * CORNER + side * SIDE + center[c] * CENTER
    });
    let gap = (0..3).fold(0.5f32, |v, c| {
        v.max((center[c] - average[c]).abs() / steps[c])
    });
    core::array::from_fn(|c| center[c] + (average[c] - center[c]) * (3.0 - 4.0 * gap).max(0.0))
}

#[archmage::attune(_*, dispatch)]
fn axpy_fma(dst: &mut [f32], src: &[f32], scale: f32) {
    for (to, &value) in dst.iter_mut().zip(src) {
        *to = scale.mul_add(value, *to);
    }
}

fn crop(planes: [&[f32]; 3], stride: usize, rect: Rect) -> Planes {
    planes.map(|p| {
        let mut out = Vec::with_capacity(rect.width() * rect.height());
        for y in rect.y0..rect.y1 {
            out.extend_from_slice(&p[y * stride + rect.x0..][..rect.width()]);
        }
        out
    })
}

fn view(planes: &Planes) -> [&[f32]; 3] {
    planes.each_ref().map(Vec::as_slice)
}

fn metric_error(error: impl core::fmt::Display) -> Error {
    Error::InvalidInput(format!("ExtraSlow DC polish: {error}"))
}

struct CvvdpDcVeto {
    state: cvvdp::incremental::IncrementalState,
    reference: cvvdp::incremental::IncrementalRef,
    checkpoint: cvvdp::incremental::Checkpoint,
}

#[allow(clippy::large_enum_variant)]
enum DcVeto {
    Cvvdp(CvvdpDcVeto),
}

struct Judges {
    primary: fast_ssim2::incremental::IncrementalState,
    primary_eval: fast_ssim2::incremental::EvalScratch,
    veto: Option<DcVeto>,
    width: usize,
    height: usize,
    lambda: [f64; 2],
}

impl Judges {
    fn new(frame: &Frame<'_>, rect: Rect, linear: &Planes) -> Result<Self> {
        let (w, h) = (rect.width(), rect.height());
        let mut source = crop(frame.ref_xyb, frame.ref_stride, rect);
        source_to_linear_in_place(source.each_mut().map(Vec::as_mut_slice));
        let reference = fast_ssim2::incremental::IncrementalRef::new(
            fast_ssim2::incremental::LinearPlanes::new(view(&source), w, h, w)
                .map_err(metric_error)?,
        )
        .map_err(metric_error)?;
        let primary = reference
            .incremental(
                fast_ssim2::incremental::LinearPlanes::new(view(linear), w, h, w)
                    .map_err(metric_error)?,
            )
            .map_err(metric_error)?;
        let metric_policy =
            crate::vardct::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive().metric;
        let veto_scale = f64::from(metric_policy.veto_scale());
        let share = (frame.visible.0 * frame.visible.1) as f64 / (w * h) as f64;
        let cv_lambda = if veto_scale > 0.0 {
            (f64::from(frame.rates[1]) / veto_scale) * share
        } else {
            0.0
        };
        let veto = if metric_policy.cvvdp_veto && veto_scale > 0.0 {
            let preset = super::super::extraslow_terminal::active_display_preset();
            let veto_reference = cvvdp::incremental::IncrementalRef::from_preset(
                preset,
                cvvdp::incremental::LinearPlanes::new(view(&source), w, h, w)
                    .map_err(metric_error)?,
            )
            .map_err(metric_error)?;
            let state = cvvdp::incremental::IncrementalState::new(
                &veto_reference,
                cvvdp::incremental::LinearPlanes::new(view(linear), w, h, w)
                    .map_err(metric_error)?,
            )
            .map_err(metric_error)?;
            Some(DcVeto::Cvvdp(CvvdpDcVeto {
                state,
                reference: veto_reference,
                checkpoint: cvvdp::incremental::Checkpoint::default(),
            }))
        } else {
            None
        };
        Ok(Self {
            primary,
            primary_eval: fast_ssim2::incremental::EvalScratch::default(),
            veto,
            width: w,
            height: h,
            lambda: [f64::from(frame.rates[0]) * share, cv_lambda],
        })
    }

    fn accept(&mut self, image: &Planes, rect: Rect, bits: f64) -> Result<bool> {
        let (w, h) = (self.width, self.height);
        let was = self.primary.score();
        let offset = rect.y0 * w + rect.x0;
        let patch_slices = image.each_ref().map(|p| &p[offset..]);
        let ssim_rect = fast_ssim2::incremental::Rect::new(rect.x0, rect.y0, rect.x1, rect.y1);
        let patch_view = fast_ssim2::incremental::LinearPlanes::new(
            patch_slices,
            rect.width(),
            rect.height(),
            w,
        )
        .map_err(metric_error)?;
        let cand_score = self
            .primary
            .eval_patch(ssim_rect, patch_view, &mut self.primary_eval)
            .map_err(metric_error)?;
        if was - cand_score + self.lambda[0] * bits < 0.0 {
            match &mut self.veto {
                Some(DcVeto::Cvvdp(veto)) => {
                    let prior = f64::from(veto.state.score().distortion as f32);
                    let candidate = veto
                        .state
                        .update_checkpointed(
                            &veto.reference,
                            cvvdp::incremental::LinearPlanes::new(view(image), w, h, w)
                                .map_err(metric_error)?,
                            cvvdp::incremental::Rect::new(rect.x0, rect.y0, rect.x1, rect.y1),
                            &mut veto.checkpoint,
                        )
                        .map_err(metric_error)?;
                    if f64::from(candidate.distortion as f32) - prior + self.lambda[1] * bits < 0.0
                    {
                        self.primary
                            .apply_patch(ssim_rect, patch_view)
                            .map_err(metric_error)?;
                        return Ok(true);
                    }
                    veto.state.rollback(&veto.checkpoint);
                }
                None => {
                    self.primary
                        .apply_patch(ssim_rect, patch_view)
                        .map_err(metric_error)?;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}

#[derive(Default)]
struct Patch {
    cells: Vec<(usize, usize, [f32; 3])>,
    parts: Vec<Part>,
    pixels: Vec<f32>,
}

struct Part {
    owner: usize,
    deltas: [Vec<(usize, f32)>; 3],
    spans: [Range<usize>; 3],
}

struct Tile {
    cells: Rect,
    bounds: Rect,
    raw: Planes,
    decoded: Planes,
    recon: Planes,
    linear: Planes,
}

impl Tile {
    fn new(frame: &Frame<'_>, x: Range<usize>, y: Range<usize>) -> Self {
        let cells = Rect {
            x0: x.start.saturating_sub(MARGIN),
            y0: y.start.saturating_sub(MARGIN),
            x1: (x.end + MARGIN).min(frame.cells.0),
            y1: (y.end + MARGIN).min(frame.cells.1),
        };
        let bounds = Rect {
            x0: cells.x0 * BLOCK_DIM,
            y0: cells.y0 * BLOCK_DIM,
            x1: (cells.x1 * BLOCK_DIM).min(frame.visible.0),
            y1: (cells.y1 * BLOCK_DIM).min(frame.visible.1),
        };
        let recon = crop(view(&frame.recon), frame.visible.0, bounds);
        let mut linear = recon.clone();
        source_to_linear_in_place(linear.each_mut().map(Vec::as_mut_slice));
        Self {
            cells,
            bounds,
            raw: crop(view(&frame.raw), frame.cells.0, cells),
            decoded: crop(view(&frame.decoded), frame.cells.0, cells),
            recon,
            linear,
        }
    }

    fn cell(&self, x: usize, y: usize) -> usize {
        (y - self.cells.y0) * self.cells.width() + x - self.cells.x0
    }

    fn patch(&self, frame: &Frame<'_>, x: usize, y: usize, patch: &mut Patch) -> Option<Rect> {
        patch.cells.clear();
        for part in &mut patch.parts {
            part.owner = usize::MAX;
            for plane in &mut part.deltas {
                plane.clear();
            }
            part.spans = core::array::from_fn(|_| 0..0);
        }
        patch.pixels.clear();
        let reach = usize::from(frame.smooth);
        let mut window = None;
        for cy in y.saturating_sub(reach)..(y + reach + 1).min(frame.cells.1) {
            for cx in x.saturating_sub(reach)..(x + reach + 1).min(frame.cells.0) {
                let value = decoded_cell(&self.raw, self.cells, cx, cy, frame.steps, frame.smooth);
                let i = self.cell(cx, cy);
                let delta: [f32; 3] = core::array::from_fn(|c| value[c] - self.decoded[c][i]);
                if delta == [0.0; 3] {
                    continue;
                }
                patch.cells.push((cx, cy, value));
                let owner_id = frame.layout.cover[cy * frame.cells.0 + cx];
                let owner = frame.layout.owners[owner_id];
                let slot = (cy - owner.y) * owner.w + cx - owner.x;
                let index = patch
                    .parts
                    .iter()
                    .position(|p| p.owner == owner_id || p.owner == usize::MAX);
                let index = index.unwrap_or_else(|| {
                    patch.parts.push(Part {
                        owner: usize::MAX,
                        deltas: core::array::from_fn(|_| Vec::new()),
                        spans: core::array::from_fn(|_| 0..0),
                    });
                    patch.parts.len() - 1
                });
                patch.parts[index].owner = owner_id;
                for (c, &d) in delta.iter().enumerate() {
                    if d != 0.0 {
                        patch.parts[index].deltas[c].push((slot, d));
                    }
                }
                let rect = owner.bounds().intersection(self.bounds)?;
                let local = Rect {
                    x0: rect.x0 - self.bounds.x0,
                    y0: rect.y0 - self.bounds.y0,
                    x1: rect.x1 - self.bounds.x0,
                    y1: rect.y1 - self.bounds.y0,
                };
                window = Some(union(window, local));
            }
        }
        for part in patch.parts.iter_mut().take_while(|p| p.owner != usize::MAX) {
            let owner = frame.layout.owners[part.owner];
            let basis = frame.layout.basis(owner);
            for (deltas, span) in part.deltas.iter().zip(&mut part.spans) {
                let Some((&(first, scale), tail)) = deltas.split_first() else {
                    continue;
                };
                let start = patch.pixels.len();
                patch
                    .pixels
                    .extend(basis.impulse(owner, first).iter().map(|v| v * scale));
                *span = start..patch.pixels.len();
                for &(slot, scale) in tail {
                    axpy_fma(
                        &mut patch.pixels[span.clone()],
                        basis.impulse(owner, slot),
                        scale,
                    );
                }
            }
        }
        let reach = patch.cells.iter().fold(None, |area, &(cx, cy, _)| {
            let x = (cx - self.cells.x0) * BLOCK_DIM;
            let y = (cy - self.cells.y0) * BLOCK_DIM;
            Some(union(
                area,
                Rect {
                    x0: x.saturating_sub(REACH),
                    y0: y.saturating_sub(REACH),
                    x1: x + BLOCK_DIM + REACH,
                    y1: y + BLOCK_DIM + REACH,
                },
            ))
        });
        window?.intersection(reach?)
    }

    fn apply(&mut self, frame: &Frame<'_>, patch: &Patch, sign: f32, scored: Rect) {
        let width = self.bounds.width();
        for part in patch.parts.iter().take_while(|p| p.owner != usize::MAX) {
            let owner = frame.layout.owners[part.owner];
            let transform = owner.bounds();
            let rect = transform
                .intersection(self.bounds)
                .expect("visible DC patch");
            for (c, span) in part
                .spans
                .iter()
                .enumerate()
                .filter(|(_, span)| !span.is_empty())
            {
                let target = &mut self.recon[c];
                for y in rect.y0..rect.y1 {
                    let offset = (y - self.bounds.y0) * width + rect.x0 - self.bounds.x0;
                    let src = span.start + (y - transform.y0) * transform.width() + rect.x0
                        - transform.x0;
                    for (to, &v) in target[offset..][..rect.width()]
                        .iter_mut()
                        .zip(&patch.pixels[src..][..rect.width()])
                    {
                        *to += sign * v;
                    }
                }
            }
        }
        let [r, g, b] = &mut self.linear;
        for y in scored.y0..scored.y1 {
            let row = y * width + scored.x0..y * width + scored.x1;
            source_to_linear(
                self.recon.each_ref().map(|p| &p[row.clone()]),
                [&mut r[row.clone()], &mut g[row.clone()], &mut b[row]],
            );
        }
    }

    fn keep(&mut self, patch: &Patch) {
        for &(x, y, values) in &patch.cells {
            let i = self.cell(x, y);
            for (c, value) in values.into_iter().enumerate() {
                self.decoded[c][i] = value;
            }
        }
    }
}

fn union(area: Option<Rect>, rect: Rect) -> Rect {
    area.map_or(rect, |prior| Rect {
        x0: prior.x0.min(rect.x0),
        y0: prior.y0.min(rect.y0),
        x1: prior.x1.max(rect.x1),
        y1: prior.y1.max(rect.y1),
    })
}

struct Move {
    channel: usize,
    x: usize,
    y: usize,
    value: i32,
}

fn polish_tile(
    frame: &Frame<'_>,
    image: &ModularImage,
    base_rates: &LocalDcRates<'_>,
    origin: (usize, usize),
    x: Range<usize>,
    y: Range<usize>,
    encoder: &VarDctEncoder,
    stop: Option<&dyn enough::Stop>,
) -> Result<Vec<Move>> {
    let (ox, oy) = origin;
    let mut tile = Tile::new(frame, ox + x.start..ox + x.end, oy + y.start..oy + y.end);
    let _memory = MemoryBudget::reserve_opt(
        encoder.budget.as_ref(),
        (tile.bounds.width() * tile.bounds.height()) as u64 * 224,
    )?;
    let mut judges = Judges::new(frame, tile.bounds, &tile.linear)?;
    let mut patch = Patch::default();
    let mut levels = image.clone();
    let mut rates = base_rates.tile(y.clone(), encoder.budget.as_ref())?;
    let mut predictor = rates.scratch();
    let mut moves = Vec::new();
    for ly in y {
        for lx in x.clone() {
            check_stop(stop)?;
            let (gx, gy) = (ox + lx, oy + ly);
            for (mc, c) in CHANNELS.into_iter().enumerate() {
                let old = levels.channels[mc].get(lx, ly);
                for dir in [-1, 1] {
                    let Some(value) = old.checked_add(dir).filter(|&v| i16::try_from(v).is_ok())
                    else {
                        continue;
                    };
                    levels.channels[mc].set(lx, ly, value);
                    let physical = frame.value(
                        [
                            levels.channels[1].get(lx, ly),
                            levels.channels[0].get(lx, ly),
                            levels.channels[2].get(lx, ly),
                        ],
                        false,
                    );
                    if (physical[c] - frame.source_dc[c][gy * frame.cells.0 + gx]).abs()
                        / frame.steps[c]
                        <= 1.0
                        && let Some(bits) = rates.quote(&levels, mc, lx, ly, &mut predictor)
                        && bits <= MAX_BITS
                    {
                        let i = tile.cell(gx, gy);
                        let previous: [f32; 3] = core::array::from_fn(|k| tile.raw[k][i]);
                        for (plane, val) in tile.raw.iter_mut().zip(physical) {
                            plane[i] = val;
                        }
                        if let Some(rect) = tile.patch(frame, gx, gy, &mut patch) {
                            tile.apply(frame, &patch, 1.0, rect);
                            if judges.accept(&tile.linear, rect, bits)? {
                                tile.keep(&patch);
                                if !rates.accept(&levels, mc, lx, ly, &mut predictor) {
                                    return Err(Error::InvalidInput(
                                        "DC polish could not reprice a committed leaf".into(),
                                    ));
                                }
                                moves.push(Move {
                                    channel: c,
                                    x: gx,
                                    y: gy,
                                    value,
                                });
                                break;
                            }
                            tile.apply(frame, &patch, -1.0, rect);
                        }
                        for (plane, val) in tile.raw.iter_mut().zip(previous) {
                            plane[i] = val;
                        }
                    }
                    levels.channels[mc].set(lx, ly, old);
                }
            }
        }
    }
    Ok(moves)
}

pub(in crate::vardct) fn polish(
    encoder: &VarDctEncoder,
    frame: &PreparedVarDctFrame<'_>,
    source_dc: &Planes,
    model: &SelectedModel<'_>,
    input: Input<'_>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Option<Proposal>> {
    let Some(tree): Option<Tree> = tree_from_wire_tokens(model.tree_tokens) else {
        return Ok(None);
    };
    if tree.iter().any(|n| n.property < 0 && n.multiplier != 1) {
        return Ok(None);
    }
    let render = Frame::new(encoder, frame, source_dc, input, stop)?;
    let mut levels = frame.quant_dc.clone();
    let mut tokens = model.dc_tokens.to_vec();
    let prices = LiteralPrices::for_adaptive(model.code);
    let budget = encoder.budget.as_ref();
    let (xb, yb) = (frame.xsize_blocks, frame.ysize_blocks);
    let mut changed = 0;
    for (g, original) in tokens.iter_mut().enumerate() {
        check_stop(stop)?;
        let image = build_vardct_dc_stream_image(frame.quant_dc, g, frame.xsize_dc_groups, xb, yb)?;
        let raster = TreeRaster {
            tree: &tree,
            group_id: g as u32 + 1,
        };
        let Some(rates) =
            LocalDcRates::new(&prices, raster, &image, original, model.wp, budget, stop)?
        else {
            return Ok(None);
        };
        let origin = (
            g % frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS,
            g / frame.xsize_dc_groups * DC_GROUP_DIM_IN_BLOCKS,
        );
        let (w, h) = (image.channels[0].width(), image.channels[0].height());
        let tiles_x = w.div_ceil(TILE);
        let tiles_y = h.div_ceil(TILE);
        let tile_memory = (TILE + 2 * MARGIN) * BLOCK_DIM;
        let per_worker = (tile_memory * tile_memory) as u64 * 256;
        let workers = budget.map_or(crate::parallel::effective_threads(), |b| {
            ((b.cap().saturating_sub(b.used()) / per_worker).max(1) as usize)
                .min(crate::parallel::effective_threads())
        });
        let edits = crate::parallel::parallel_map_bounded(tiles_x * tiles_y, workers, |i| {
            let x = i % tiles_x * TILE;
            let y = i / tiles_x * TILE;
            polish_tile(
                &render,
                &image,
                &rates,
                origin,
                x..(x + TILE).min(w),
                y..(y + TILE).min(h),
                encoder,
                stop,
            )
        });
        let mut group_changed = false;
        for row in edits {
            for change in row? {
                levels[change.channel][change.y][change.x] = change.value;
                changed += 1;
                group_changed = true;
            }
        }
        if group_changed {
            let group = build_vardct_dc_stream_image(&levels, g, frame.xsize_dc_groups, xb, yb)?;
            *original = collect_residuals_with_tree_offset_with_budget_wp(
                &group,
                &tree,
                g as u32 + 1,
                0,
                model.wp,
                budget,
                WpCacheMode::Off,
                stop,
            )?;
        }
    }
    if changed == 0 {
        return Ok(None);
    }
    let Some(code) = refresh_code(
        model,
        &tokens,
        encoder.profile.ans_histogram_strategy_vardct,
        true,
        stop,
    )?
    else {
        return Ok(None);
    };
    if std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT_TRACE").is_some() {
        eprintln!(
            "adaptive_source_dc_polish accepted_levels={changed} rates={:?}",
            input.ac.rates
        );
    }
    Ok(Some(Proposal {
        tokens,
        code: BuiltEntropyCode::Ans(code),
        levels,
    }))
}
