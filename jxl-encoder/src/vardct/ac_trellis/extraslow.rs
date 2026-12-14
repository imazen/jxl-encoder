// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! ExtraSlow's fixed-field group encode. Y is reconstructed before coding X/B;
//! the writer sees the normal coefficient slots and both nonzero grids.

use super::*;
use crate::error::check_stop;
use crate::vardct::adaptive_rdo::{ac_quant, rdoq};
use crate::vardct::quant::dequant_weights_for;

use crate::vardct::adaptive_rdo::clip_continuation::{Block as ClipBlock, ClipScratch};

pub(in crate::vardct) struct Owner<'a> {
    pub rect: GroupRect,
    raw: u8,
    strategy: u8,
    pub cx: usize,
    pub cy: usize,
    pub lambda: f32,
    pub cfl: [f32; 3],
    pub distance: f32,
    quant: u8,
    visible: (usize, usize),
    trellis: &'a AcTrellis<'a>,
}

impl<'a> Owner<'a> {
    pub(in crate::vardct) fn new(
        trellis: &'a AcTrellis<'a>,
        (x, y): (usize, usize),
        quant: u8,
        visible: (usize, usize),
    ) -> Self {
        let raw = trellis.ac_strategy.raw_strategy(x, y);
        let strategy = trellis.ac_strategy.strategy_code(x, y);
        let w = trellis.ac_strategy.covered_blocks_x(x, y);
        let h = trellis.ac_strategy.covered_blocks_y(x, y);
        let threshold = trellis.block_ctx_map.qf_thresholds[0];
        let visible_w = (w * BLOCK_DIM).min(visible.0 - x * BLOCK_DIM);
        let visible_h = (h * BLOCK_DIM).min(visible.1 - y * BLOCK_DIM);
        let fraction = (visible_w * visible_h) as f32 / (w * h * DCT_BLOCK_SIZE) as f32;
        let (tx, ty) = (x / TILE_DIM_IN_BLOCKS, y / TILE_DIM_IN_BLOCKS);
        let mut lambda = rdoq::rate_lambda(quant, threshold, fraction);
        if let Some(sal) = trellis.block_salience {
            lambda /= sal.site_merit_weight(x, y, w, h).max(0.25);
        }
        Self {
            rect: GroupRect { x, y, w, h },
            raw,
            strategy,
            cx: w.max(h),
            cy: w.min(h),
            lambda,
            cfl: [
                ytox_ratio(trellis.cfl_map.ytox_at(tx, ty)),
                1.0,
                ytob_ratio(trellis.cfl_map.ytob_at(tx, ty)),
            ],
            distance: trellis.params.distance,
            quant,
            visible: (visible_w, visible_h),
            trellis,
        }
    }

    pub(in crate::vardct) fn size(&self) -> usize {
        self.cx * self.cy * DCT_BLOCK_SIZE
    }

    #[cfg(feature = "adaptive-rdo-polish")]
    pub(in crate::vardct) fn raw(&self) -> u8 {
        self.raw
    }

    #[cfg(feature = "adaptive-rdo-polish")]
    pub(in crate::vardct) fn dequantization(&self, channel: usize) -> (&[f32], f32) {
        let custom = self.trellis.params.custom_dequant.as_deref();
        (
            quant_weights_for(custom, self.raw as usize, channel),
            self.q_scaled(channel),
        )
    }

    #[cfg(feature = "adaptive-rdo-polish")]
    pub(in crate::vardct) fn scaled_inverse_weight(&self, channel: usize, index: usize) -> f32 {
        let custom = self.trellis.params.custom_dequant.as_deref();
        dequant_weights_for(custom, self.raw as usize, channel)[index] * self.q_scaled(channel)
    }

    fn q_scaled(&self, channel: usize) -> f32 {
        self.trellis.params.scale * f32::from(self.quant) * self.qm(channel)
    }

    pub(in crate::vardct) fn transpose(&self) -> bool {
        self.rect.h > self.rect.w
    }

    fn clip_block(&self) -> ClipBlock<'a> {
        ClipBlock {
            origin: (self.rect.x, self.rect.y),
            raw: self.raw,
            quant: self.quant,
            params: self.trellis.params,
        }
    }

    fn prepare_clip(&self, scratch: &mut ClipScratch) -> bool {
        self.trellis.source_dct.continues_saturation()
            && scratch.prepare(
                &self.clip_block(),
                self.trellis.channels[1],
                self.trellis.padded_width,
            )
    }

    fn load_channel(
        &self,
        channel: usize,
        plane: &mut [f32],
        cache: Option<&FrameDctCache>,
        clip: Option<&mut ClipScratch>,
    ) {
        if let Some(clip) = clip.filter(|_| channel != 0) {
            clip.apply(
                &self.clip_block(),
                self.trellis.channels[channel],
                self.trellis.padded_width,
                plane,
            );
        } else if let Some(cache) = cache {
            cache.copy_block(channel, self.rect.x, self.rect.y, plane);
        } else {
            self.trellis.source_dct.apply(
                self.trellis.channels[channel],
                self.trellis.padded_width,
                self.rect.x,
                self.rect.y,
                self.raw,
                plane,
            );
        }
    }

    fn qm(&self, channel: usize) -> f32 {
        match channel {
            0 => super::super::tuning_policy::qm_scale_mul(self.trellis.params.x_qm_scale),
            2 => super::super::tuning_policy::qm_scale_mul(self.trellis.params.b_qm_scale),
            _ => 1.0,
        }
    }

    pub(in crate::vardct) fn channel<'b>(
        &'b self,
        channel: usize,
        predicted: usize,
        source: &'b [f32],
    ) -> rdoq::Channel<'b> {
        let custom_dq = self.trellis.params.custom_dequant.as_deref();
        let scan = self
            .trellis
            .custom_orders
            .and_then(|o| get_custom_order(o, self.trellis.used_orders, self.strategy, channel))
            .unwrap_or_else(|| get_coeff_order(self.strategy));
        rdoq::Channel {
            channel,
            scan,
            source: &source[..self.size()],
            inv_qm: &dequant_weights_for(custom_dq, self.raw as usize, channel)[..self.size()],
            q_scaled: self.q_scaled(channel),
            block_context: self.trellis.block_ctx_map.block_context(
                channel,
                self.strategy,
                u32::from(self.quant),
            ),
            predicted,
        }
    }

    /// Retarget the chroma residual to the luma levels the decoder can see.
    /// Keep the original luma source for the later decoder-domain polish.
    pub(in crate::vardct) fn subtract_chroma(&self, planes: &mut [Vec<f32>; 3], luma: &[i32]) {
        let [x, _, b] = planes;
        self.subtract_luma(0, x, luma);
        self.subtract_luma(2, b, luma);
    }

    fn subtract_luma(&self, channel: usize, source: &mut [f32], luma: &[i32]) {
        let custom = self.trellis.params.custom_dequant.as_deref();
        let weights = quant_weights_for(custom, self.raw as usize, 1);
        let inv_qac = (self.trellis.params.scale * f32::from(self.quant)).recip();
        let fused_cfl = matches!(
            self.trellis.source_dct,
            crate::vardct::transform::SourceDct::Adaptive {
                fused_cfl: true,
                ..
            }
        );
        subtract_luma_inner(
            source,
            luma,
            weights,
            inv_qac,
            self.cfl[channel],
            self.cx,
            self.cy,
            fused_cfl,
        );
    }

    pub(in crate::vardct) fn slot(&self, raw: usize) -> (usize, usize, usize) {
        slot(self.cx * BLOCK_DIM, self.transpose(), raw)
    }
}

pub(in crate::vardct) fn slot(width: usize, transpose: bool, raw: usize) -> (usize, usize, usize) {
    let (x, y) = (raw % width, raw / width);
    let (dx, dy) = if transpose {
        (y / BLOCK_DIM, x / BLOCK_DIM)
    } else {
        (x / BLOCK_DIM, y / BLOCK_DIM)
    };
    (dx, dy, (y % BLOCK_DIM) * BLOCK_DIM + x % BLOCK_DIM)
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*, dispatch)]
fn subtract_luma_inner(
    source: &mut [f32],
    luma: &[i32],
    weights: &[f32],
    inv_qac: f32,
    cfl: f32,
    cx: usize,
    cy: usize,
    fused_cfl: bool,
) {
    let width = cx * BLOCK_DIM;
    let height = cy * BLOCK_DIM;
    let neg_cfl = -cfl;
    if fused_cfl {
        for v in 0..height {
            let row = v * width;
            let u_start = if v < cy { cx } else { 0 };
            for u in u_start..width {
                let i = row + u;
                let q = luma[i];
                if q == 0 && source[i].to_bits() != 0x8000_0000 {
                    continue;
                }
                let y = adjust_quant_bias(q, 1) * weights[i] * inv_qac;
                source[i] = neg_cfl.mul_add(y, source[i]);
            }
        }
    } else {
        for v in 0..height {
            let row = v * width;
            let u_start = if v < cy { cx } else { 0 };
            for u in u_start..width {
                let i = row + u;
                let q = luma[i];
                if q == 0 && source[i].to_bits() != 0x8000_0000 {
                    continue;
                }
                let y = adjust_quant_bias(q, 1) * weights[i] * inv_qac;
                source[i] -= cfl * y;
            }
        }
    }
}

/// Source transform and trellis storage reused by every owner in an AC group.
#[derive(Default)]
pub(in crate::vardct) struct Quantizer {
    search: rdoq::Scratch,
    clip: ClipScratch,
    pub source: [Vec<f32>; 3],
    pub levels: [Vec<i32>; 3],
}

impl Quantizer {
    pub(in crate::vardct) fn quantize(&mut self, owner: &Owner<'_>, predicted: [usize; 3]) {
        self.quantize_with_prices(owner, predicted, true, None);
    }

    pub(in crate::vardct) fn load_source(
        &mut self,
        owner: &Owner<'_>,
        cache: Option<&FrameDctCache>,
    ) {
        let continued = owner.prepare_clip(&mut self.clip);
        for (channel, plane) in self.source.iter_mut().enumerate() {
            plane.resize(owner.size(), 0.0);
            owner.load_channel(channel, plane, cache, continued.then_some(&mut self.clip));
        }
    }

    fn quantize_with_prices(
        &mut self,
        owner: &Owner<'_>,
        predicted: [usize; 3],
        banded: bool,
        cache: Option<&FrameDctCache>,
    ) {
        self.load_source(owner, cache);
        let covered = owner.cx * owner.cy;
        let penalty = self.penalty(owner, banded, covered);
        for c in [1, 0, 2] {
            self.quantize_channel(owner, c, predicted[c], banded, penalty);
            if c == 1 {
                owner.subtract_chroma(&mut self.source, &self.levels[1]);
            }
        }
    }

    /// A changed chroma predictor only dirties its channel. If Y is
    /// recoded, the two chroma residuals still see the same coefficients
    /// whenever the resulting Y levels agree with the incumbent.
    fn quantize_dirty_channels<'a>(
        &mut self,
        owner: &Owner<'_>,
        predicted: [usize; 3],
        mut dirty: [bool; 3],
        cache: Option<&FrameDctCache>,
        incumbent_y_at: impl Fn(usize, usize) -> &'a [i32; DCT_BLOCK_SIZE],
        incumbent_y: &mut Vec<i32>,
    ) -> [bool; 3] {
        incumbent_y.resize(owner.size(), 0);
        gather_coefficients(
            owner.cx * BLOCK_DIM,
            owner.transpose(),
            incumbent_y,
            incumbent_y_at,
        );
        let penalty = self.penalty(owner, true, owner.cx * owner.cy);
        let continued = (dirty[1] || dirty[2]) && owner.prepare_clip(&mut self.clip);
        for c in [1, 0, 2] {
            if !dirty[c] {
                continue;
            }
            let source = &mut self.source[c];
            source.resize(owner.size(), 0.0);
            owner.load_channel(c, source, cache, continued.then_some(&mut self.clip));
            if c != 1 {
                let luma = if dirty[1] {
                    self.levels[1].as_slice()
                } else {
                    incumbent_y.as_slice()
                };
                owner.subtract_luma(c, source, luma);
            }
            self.quantize_channel(owner, c, predicted[c], true, penalty);
            if c == 1 && self.levels[1] != *incumbent_y {
                dirty[0] = true;
                dirty[2] = true;
            }
        }
        dirty
    }

    fn penalty(&mut self, owner: &Owner<'_>, banded: bool, covered: usize) -> f32 {
        let rect = owner.rect;
        let trellis = owner.trellis;
        if banded {
            self.search.restore_penalty(
                trellis.channels,
                trellis.padded_width,
                rect.x * BLOCK_DIM..rect.x * BLOCK_DIM + owner.visible.0,
                rect.y * BLOCK_DIM..rect.y * BLOCK_DIM + owner.visible.1,
                covered,
            )
        } else {
            1.0
        }
    }

    fn quantize_channel(
        &mut self,
        owner: &Owner<'_>,
        channel: usize,
        predicted: usize,
        banded: bool,
        penalty: f32,
    ) {
        let input = owner.channel(channel, predicted, &self.source[channel]);
        let thresholds = ac_quant::thresholds(
            channel,
            owner.cx,
            owner.cy,
            owner.distance,
            owner.qm(channel),
        );
        let flat = &mut self.levels[channel];
        flat.resize(owner.size(), 0);
        ac_quant::quantize(
            input.source,
            input.inv_qm,
            (owner.cx, owner.cy),
            input.q_scaled,
            &thresholds,
            flat,
        );
        if banded {
            let trellis = owner.trellis;
            rdoq::optimize(
                input,
                owner.cx * owner.cy,
                owner.distance,
                owner.lambda,
                penalty,
                trellis.block_ctx_map.num_ctxs,
                |ctx, value| trellis.ans_cost.token_bits(ctx, value),
                flat,
                &mut self.search,
            );
        }
    }
}

impl AcTrellis<'_> {
    /// Recode this AC group once at its final field and transform layout.
    pub(in crate::vardct) fn quantize_extraslow(
        &self,
        rect: GroupRect,
        visible: (usize, usize),
        quant_at: impl Fn(usize, usize) -> u8,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<GroupTrellisOut> {
        self.quantize_group(rect, visible, quant_at, stop, true)
    }

    #[cfg(feature = "adaptive-rdo-polish")]
    pub(in crate::vardct) fn quantize_extraslow_plain(
        &self,
        rect: GroupRect,
        visible: (usize, usize),
        quant_at: impl Fn(usize, usize) -> u8,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<GroupTrellisOut> {
        self.quantize_group(rect, visible, quant_at, stop, false)
    }

    fn quantize_group(
        &self,
        rect: GroupRect,
        visible: (usize, usize),
        quant_at: impl Fn(usize, usize) -> u8,
        stop: Option<&dyn enough::Stop>,
        banded: bool,
    ) -> Result<GroupTrellisOut> {
        let GroupRect { x, y, w, h } = rect;
        let mut out = GroupTrellisOut {
            rect,
            quant_ac: core::array::from_fn(|_| vec![[0; DCT_BLOCK_SIZE]; w * h]),
            nzeros: core::array::from_fn(|_| vec![0; w * h]),
            raw_nzeros: core::array::from_fn(|_| vec![0; w * h]),
        };
        let mut scratch = Quantizer::default();
        let mut counts = vec![0; 16 * w + 16];
        for by in y..y + h {
            check_stop(stop)?;
            for bx in x..x + w {
                if !self.ac_strategy.is_first(bx, by) {
                    continue;
                }
                let owner = Owner::new(self, (bx, by), quant_at(bx, by), visible);
                let (lx, ly) = (bx - x, by - y);
                let predicted = core::array::from_fn(|c| {
                    let plane = &out.nzeros[c];
                    let top = ly.checked_sub(1).map(|top| &plane[top * w..(top + 1) * w]);
                    predict_from_top_and_left(top, &plane[ly * w..(ly + 1) * w], lx, 32) as usize
                });
                scratch.quantize_with_prices(&owner, predicted, banded, None);
                store_owner(&scratch, &owner, &mut out, &mut counts);
            }
        }
        Ok(out)
    }
}

#[cfg(all(test, feature = "__internal_recon_hook"))]
mod tests {
    use super::*;
    use crate::vardct::ac_context::BlockCtxMap;

    #[cfg(feature = "adaptive-rdo-polish")]
    #[test]
    fn retained_layout_dc_matches_writer_for_clipped_blocks_and_128_rectangles() {
        use crate::vardct::ac_strategy::{
            RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT64X128, RAW_STRATEGY_DCT128X64,
            RAW_STRATEGY_DCT128X128,
        };
        use crate::vardct::adaptive_rdo::llf::SourceDcQuantizer;
        use crate::vardct::encoder::VarDctEncoder;
        use crate::vardct::transform::GroupTransformResult;

        let mut encoder = VarDctEncoder::new(4.0);
        encoder.adaptive_rdo = true;
        encoder.profile.dct_pass_order_libjxl = false;
        let mut params = DistanceParams::compute(4.0);
        crate::vardct::adaptive_rdo::install(4.0, &mut params).unwrap();
        let quantizer = SourceDcQuantizer::new(&params);
        let cfl = CflMap::zeros(2, 2);
        let planes: [Vec<f32>; 3] = core::array::from_fn(|c| {
            (0..128 * 128)
                .map(|i| {
                    if c == 1 && i % 128 % 16 < 4 {
                        f32::from_bits(0x3f58_6625)
                    } else {
                        ((i * (c + 3)) % 113) as f32 * (1.0 / 256.0)
                    }
                })
                .collect()
        });
        let channels = planes.each_ref().map(Vec::as_slice);
        for raw in [
            RAW_STRATEGY_DCT16X16,
            RAW_STRATEGY_DCT64X128,
            RAW_STRATEGY_DCT128X64,
            RAW_STRATEGY_DCT128X128,
        ] {
            let mut layout = AcStrategyMap::new_dct8(16, 16);
            layout.set(0, 0, raw);
            let w = layout.covered_blocks_x(0, 0);
            let h = layout.covered_blocks_y(0, 0);
            let mut expected = GroupTransformResult::new(0, 0, w, h);
            encoder.transform_blocks_into_with_rdoq(
                channels[0],
                channels[1],
                channels[2],
                128,
                16,
                &params,
                &[7; 256],
                &cfl,
                &layout,
                0,
                h,
                0,
                w,
                None,
                &mut expected,
                None,
                None,
            );
            let block = ClipBlock {
                origin: (0, 0),
                raw,
                quant: 7,
                params: &params,
            };
            let mut clip = ClipScratch::default();
            let continued = encoder.source_dct().continues_saturation()
                && clip.prepare(&block, channels[1], 128);
            assert_eq!(continued, raw == RAW_STRATEGY_DCT16X16);
            let coeffs: [Vec<f32>; 3] = core::array::from_fn(|c| {
                let mut output = vec![0.0; w * h * DCT_BLOCK_SIZE];
                if continued && c != 0 {
                    clip.apply(&block, channels[c], 128, &mut output);
                } else {
                    encoder
                        .source_dct()
                        .apply(channels[c], 128, 0, 0, raw, &mut output);
                }
                output
            });
            let mut cells = Vec::new();
            record_layout_dc(
                block.origin,
                raw,
                coeffs.each_ref().map(Vec::as_slice),
                &mut cells,
            )
            .unwrap();
            assert_eq!(cells.len(), w * h);
            for (i, cell) in cells.iter().enumerate() {
                let levels = quantizer.quantize(cell.source);
                for c in 0..3 {
                    assert_eq!(cell.source[c].to_bits(), expected.float_dc[c][i].to_bits());
                    assert_eq!(levels[c], expected.quant_dc[c][i]);
                }
            }
        }
    }

    #[test]
    fn causal_delta_matches_a_dense_group_recode_and_retains_unaffected_owners() {
        let planes: [[f32; 1024]; 3] = core::array::from_fn(|c| {
            core::array::from_fn(|i| {
                let (x, y) = (i % 32, i / 32);
                (x * (c + 2) + y * (c + 3) + (x * y) % 17) as f32 / 512.0
            })
        });
        let channels = planes.each_ref().map(<[f32; 1024]>::as_slice);
        let layout = AcStrategyMap::new_dct8(4, 4);
        let cfl = CflMap::zeros(1, 1);
        let params = DistanceParams::compute(2.0);
        let initial = [7u8; 16];
        let coding = BlockCtxMap::extraslow_price_contexts(&initial);
        let prices = AnsCostTable::from_test_small_costs(vec![[1.0; SMALL_VAL_LUT]]);
        let knobs = crate::vardct::tuning_policy::ssim2_knobs_for_effort(13);
        let trellis = AcTrellis {
            channels,
            padded_width: 32,
            blocks: (4, 4),
            params: &params,
            cfl_map: &cfl,
            ac_strategy: &layout,
            block_ctx_map: &coding,
            custom_orders: None,
            used_orders: 0,
            ans_cost: &prices,
            knobs: &knobs,
            quant_field_float: None,
            block_d_prime: &[],
            mean_d_prime: None,
            global_lambda: 0.0,
            block_sens: None,
            source_dct: crate::vardct::transform::SourceDct::ADAPTIVE,
            initial_nzeros: [32; 3],
            initial_luma_bands: None,
            block_salience: None,
        };
        let group = GroupRect {
            x: 0,
            y: 0,
            w: 4,
            h: 4,
        };
        let edit = GroupRect {
            x: 2,
            y: 2,
            w: 1,
            h: 1,
        };
        let mut frame = TransformOutput::new(4, 4, None).unwrap();
        trellis
            .quantize_extraslow(group, (32, 32), |_, _| 7, None)
            .unwrap()
            .swap_into(&mut frame);
        let cache = FrameDctCache::prepare(
            channels,
            32,
            (4, 4),
            &layout,
            trellis.source_dct,
            None,
            None,
        )
        .unwrap();
        let quant = |x, y| if (x, y) == (2, 2) { 11 } else { 7 };
        let dense = trellis
            .quantize_extraslow(group, (32, 32), quant, None)
            .unwrap();
        let causal = trellis
            .quantize_extraslow_delta(
                group,
                edit,
                (32, 32),
                &frame,
                &initial,
                None,
                quant,
                Some(&cache),
                None,
            )
            .unwrap();
        assert!((1..16).contains(&causal.recoded_owners));
        let causal_dense = causal.to_dense_with_frame(&frame);
        assert_eq!(causal_dense.quant_ac, dense.quant_ac);
        assert_eq!(causal_dense.nzeros, dense.nzeros);
        assert_eq!(causal_dense.raw_nzeros, dense.raw_nzeros);
        // Changing only the B predictor uses its own source transform and
        // leaves the incumbent luma and X in place.
        let owner = Owner::new(&trellis, (0, 0), 7, (32, 32));
        let group_levels = GroupTrellisOut::copy_from_frame(group, &frame);
        let mut scratch = Quantizer::default();
        let changed = scratch.quantize_dirty_channels(
            &owner,
            [32, 32, 3],
            [false, false, true],
            Some(&cache),
            |dx, dy| &group_levels.quant_ac[1][dy * group_levels.rect.w + dx],
            &mut Vec::new(),
        );
        assert_eq!(changed, [false, false, true]);
        let mut dense_scratch = Quantizer::default();
        dense_scratch.quantize_with_prices(&owner, [32, 32, 3], true, Some(&cache));
        assert_eq!(scratch.levels[2], dense_scratch.levels[2]);

        let dirty = causal.dirty;
        causal
            .restrict_with_frame(dirty, &frame)
            .swap_into(&mut frame);
        assert_eq!(
            GroupTrellisOut::copy_from_frame(group, &frame).quant_ac,
            dense.quant_ac
        );
        #[cfg(feature = "adaptive-rdo-polish")]
        for channel in [
            super::super::chroma::Channel::X,
            super::super::chroma::Channel::B,
        ] {
            let mut revised = params.clone();
            *channel.scale_mut(&mut revised) += 1;
            let trial = AcTrellis {
                params: &revised,
                ..trellis
            };
            let all = trial
                .quantize_extraslow(group, (32, 32), quant, None)
                .unwrap();
            let one = trial
                .repriced_chroma_group(group, (32, 32), quant, channel, &frame, None)
                .unwrap();
            let c = channel.index();
            assert_eq!(one.ac, all.quant_ac[c]);
            assert_eq!(one.nz, all.nzeros[c]);
            assert_eq!(one.raw_nz, all.raw_nzeros[c]);
        }
        let mut merged = AcStrategyMap::new_dct8(4, 4);
        merged.set(0, 0, crate::vardct::ac_strategy::RAW_STRATEGY_DCT16X16);
        let merged_rect = GroupRect {
            x: 0,
            y: 0,
            w: 2,
            h: 2,
        };
        let merged_trellis = AcTrellis {
            ac_strategy: &merged,
            ..trellis
        };
        let dense = merged_trellis
            .quantize_extraslow(group, (32, 32), quant, None)
            .unwrap();
        let mut initial = initial;
        initial[2 * 4 + 2] = 11;
        let causal = merged_trellis
            .quantize_extraslow_delta(
                group,
                merged_rect,
                (32, 32),
                &frame,
                &initial,
                Some(&layout),
                quant,
                Some(&cache),
                None,
            )
            .unwrap();
        assert!((1..16).contains(&causal.recoded_owners));
        let causal_dense = causal.to_dense_with_frame(&frame);
        assert_eq!(causal_dense.quant_ac, dense.quant_ac);
        assert_eq!(causal_dense.nzeros, dense.nzeros);
        assert_eq!(causal_dense.raw_nzeros, dense.raw_nzeros);
    }
}

#[cfg(feature = "adaptive-rdo-polish")]
impl AcTrellis<'_> {
    /// Reprice a single chroma plane with fixed luma, frozen contexts, and
    /// the same causal nonzero prediction used by the whole-group pass.
    pub(in crate::vardct) fn repriced_chroma_group(
        &self,
        rect: GroupRect,
        visible: (usize, usize),
        quant_at: impl Fn(usize, usize) -> u8,
        channel: super::chroma::Channel,
        frame: &TransformOutput,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<super::chroma::GroupLevels> {
        let GroupRect { x, y, w, h } = rect;
        let mut out = super::chroma::GroupLevels {
            rect,
            channel,
            ac: vec![[0; DCT_BLOCK_SIZE]; w * h],
            nz: vec![0; w * h],
            raw_nz: vec![0; w * h],
        };
        let c = channel.index();
        let mut scratch = Quantizer::default();
        let mut luma = Vec::new();
        let mut counts = vec![0; 16 * w + 16];
        for by in y..y + h {
            check_stop(stop)?;
            for bx in x..x + w {
                if !self.ac_strategy.is_first(bx, by) {
                    continue;
                }
                let owner = Owner::new(self, (bx, by), quant_at(bx, by), visible);
                let (lx, ly) = (bx - x, by - y);
                let top = ly.checked_sub(1).map(|r| &out.nz[r * w..][..w]);
                let predicted =
                    predict_from_top_and_left(top, &out.nz[ly * w..][..w], lx, 32) as usize;
                scratch.source[c].resize(owner.size(), 0.0);
                let continued = c == 2 && owner.prepare_clip(&mut scratch.clip);
                owner.load_channel(
                    c,
                    &mut scratch.source[c],
                    None,
                    continued.then_some(&mut scratch.clip),
                );
                luma.resize(owner.size(), 0);
                gather_coefficients(
                    owner.cx * BLOCK_DIM,
                    owner.transpose(),
                    &mut luma,
                    |dx, dy| &frame.quant_ac[1][by + dy][bx + dx],
                );
                owner.subtract_luma(c, &mut scratch.source[c], &luma);
                let penalty = scratch.penalty(&owner, true, owner.cx * owner.cy);
                scratch.quantize_channel(&owner, c, predicted, true, penalty);
                scatter_and_count_nz(
                    &scratch.levels[c],
                    owner.rect.w,
                    owner.rect.h,
                    owner.cx,
                    owner.cy,
                    owner.cx * BLOCK_DIM,
                    owner.cy * BLOCK_DIM,
                    owner.transpose(),
                    lx,
                    ly,
                    w,
                    &mut out.ac,
                    &mut out.nz,
                    &mut out.raw_nz,
                    &mut counts,
                );
            }
        }
        Ok(out)
    }
}

fn store_owner(
    scratch: &Quantizer,
    owner: &Owner<'_>,
    out: &mut GroupTrellisOut,
    counts: &mut [u8],
) {
    for (channel, flat) in scratch.levels.iter().enumerate() {
        store_channel(flat, channel, owner, out, counts);
    }
}

fn store_channel(
    flat: &[i32],
    channel: usize,
    owner: &Owner<'_>,
    out: &mut GroupTrellisOut,
    counts: &mut [u8],
) {
    let (lx, ly) = (owner.rect.x - out.rect.x, owner.rect.y - out.rect.y);
    scatter_and_count_nz(
        flat,
        owner.rect.w,
        owner.rect.h,
        owner.cx,
        owner.cy,
        owner.cx * BLOCK_DIM,
        owner.cy * BLOCK_DIM,
        owner.transpose(),
        lx,
        ly,
        out.rect.w,
        &mut out.quant_ac[channel],
        &mut out.nzeros[channel],
        &mut out.raw_nzeros[channel],
        counts,
    );
}

/// Row-lazy group delta produced by [`AcTrellis::quantize_extraslow_delta`].
///
/// Only block rows actually touched by a recoded owner materialize their
/// `quant_ac` row buffer; untouched rows fall back to `frame.quant_ac`, avoiding
/// copying 768 KiB of coefficients on every small candidate move.
pub(in crate::vardct) struct RequantizedGroup {
    pub(in crate::vardct) rect: GroupRect,
    row_ac: [Vec<Option<Vec<[i32; DCT_BLOCK_SIZE]>>>; 3],
    pub(in crate::vardct) nzeros: [Vec<u8>; 3],
    pub(in crate::vardct) raw_nzeros: [Vec<u16>; 3],
    pub(in crate::vardct) dirty: GroupRect,
    pub(in crate::vardct) recoded_owners: usize,
    #[cfg(feature = "adaptive-rdo-polish")]
    pub(in crate::vardct) recoded_rows: [u32; GROUP_DIM_IN_BLOCKS],
    #[cfg(feature = "adaptive-rdo-polish")]
    pub(in crate::vardct) layout_dc: Vec<LayoutDcCell>,
}

#[cfg(feature = "adaptive-rdo-polish")]
pub(in crate::vardct) struct LayoutDcCell {
    x: usize,
    y: usize,
    source: [f32; 3],
}

#[cfg(feature = "adaptive-rdo-polish")]
impl LayoutDcCell {
    pub(in crate::vardct) fn install(self, frame: &mut TransformOutput, stride: usize) {
        for c in 0..3 {
            frame.float_dc[c][self.y * stride + self.x] = self.source[c];
        }
    }
}

#[cfg(feature = "adaptive-rdo-polish")]
fn record_layout_dc(
    (bx, by): (usize, usize),
    raw: u8,
    coeffs: [&[f32]; 3],
    cells: &mut Vec<LayoutDcCell>,
) -> Result<()> {
    use crate::vardct::ac_strategy::{COVERED_X, COVERED_Y};
    use crate::vardct::adaptive_rdo::llf::cells_from_llf;

    let (w, h) = (COVERED_X[raw as usize], COVERED_Y[raw as usize]);
    let mut source = [[0.0; 256]; 3];
    for (plane, coeffs) in source.iter_mut().zip(coeffs) {
        cells_from_llf(raw, coeffs, false, plane);
    }
    cells.try_reserve(w * h)?;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            cells.push(LayoutDcCell {
                x: bx + x,
                y: by + y,
                source: [source[0][i], source[1][i], source[2][i]],
            });
        }
    }
    Ok(())
}

impl RequantizedGroup {
    #[cfg(feature = "adaptive-rdo-polish")]
    #[inline]
    pub(in crate::vardct) fn ac_row<'a>(
        &'a self,
        channel: usize,
        ly: usize,
        frame: &'a TransformOutput,
    ) -> &'a [[i32; DCT_BLOCK_SIZE]] {
        match self.row_ac[channel][ly].as_deref() {
            Some(row) => row,
            None => {
                &frame.quant_ac[channel][self.rect.y + ly][self.rect.x..self.rect.x + self.rect.w]
            }
        }
    }

    #[cfg(feature = "adaptive-rdo-polish")]
    #[inline]
    pub(in crate::vardct) fn quant_ac_at<'a>(
        &'a self,
        channel: usize,
        bx: usize,
        by: usize,
        frame: &'a TransformOutput,
    ) -> &'a [i32; DCT_BLOCK_SIZE] {
        let ly = by - self.rect.y;
        let lx = bx - self.rect.x;
        match self.row_ac[channel][ly].as_deref() {
            Some(row) => &row[lx],
            None => &frame.quant_ac[channel][by][bx],
        }
    }

    pub(in crate::vardct) fn to_dense_with_frame(
        &self,
        frame: &TransformOutput,
    ) -> GroupTrellisOut {
        let GroupRect { x, y, w, h } = self.rect;
        let quant_ac = core::array::from_fn(|c| {
            let mut plane = Vec::with_capacity(w * h);
            for ly in 0..h {
                match self.row_ac[c][ly].as_deref() {
                    Some(row) => plane.extend_from_slice(row),
                    None => plane.extend_from_slice(&frame.quant_ac[c][y + ly][x..x + w]),
                }
            }
            plane
        });
        GroupTrellisOut {
            rect: self.rect,
            quant_ac,
            nzeros: self.nzeros.clone(),
            raw_nzeros: self.raw_nzeros.clone(),
        }
    }

    pub(in crate::vardct) fn restrict_with_frame(
        self,
        rect: GroupRect,
        frame: &TransformOutput,
    ) -> GroupTrellisOut {
        fn restrict_plane<T: Copy>(plane: &mut Vec<T>, inside: GroupRect, outside: GroupRect) {
            for row in 0..inside.h {
                let start = (inside.y - outside.y + row) * outside.w + inside.x - outside.x;
                plane.copy_within(start..start + inside.w, row * inside.w);
            }
            plane.truncate(inside.w * inside.h);
        }
        let outside = self.rect;
        let dx = rect.x - outside.x;
        let dy0 = rect.y - outside.y;
        let quant_ac = core::array::from_fn(|c| {
            let mut plane = Vec::with_capacity(rect.w * rect.h);
            for row in 0..rect.h {
                let ly = dy0 + row;
                match self.row_ac[c][ly].as_deref() {
                    Some(src) => plane.extend_from_slice(&src[dx..dx + rect.w]),
                    None => {
                        plane.extend_from_slice(
                            &frame.quant_ac[c][rect.y + row][rect.x..rect.x + rect.w],
                        );
                    }
                }
            }
            plane
        });
        let mut nzeros = self.nzeros;
        for plane in &mut nzeros {
            restrict_plane(plane, rect, outside);
        }
        let mut raw_nzeros = self.raw_nzeros;
        for plane in &mut raw_nzeros {
            restrict_plane(plane, rect, outside);
        }
        GroupTrellisOut {
            rect,
            quant_ac,
            nzeros,
            raw_nzeros,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn store_channel_sparse(
    flat: &[i32],
    channel: usize,
    owner: &Owner<'_>,
    group: GroupRect,
    frame: &TransformOutput,
    row_ac: &mut [Option<Vec<[i32; DCT_BLOCK_SIZE]>>],
    nzeros: &mut [u8],
    raw_nzeros: &mut [u16],
    owner_ac: &mut Vec<[i32; DCT_BLOCK_SIZE]>,
    owner_nz: &mut Vec<u8>,
    owner_raw_nz: &mut Vec<u16>,
    counts: &mut [u8],
) -> bool {
    let ow = owner.rect.w;
    let oh = owner.rect.h;
    let blocks = ow * oh;
    owner_ac.resize(blocks, [0; DCT_BLOCK_SIZE]);
    owner_nz.resize(blocks, 0);
    owner_raw_nz.resize(blocks, 0);
    scatter_and_count_nz(
        flat,
        ow,
        oh,
        owner.cx,
        owner.cy,
        owner.cx * BLOCK_DIM,
        owner.cy * BLOCK_DIM,
        owner.transpose(),
        0,
        0,
        ow,
        owner_ac,
        owner_nz,
        owner_raw_nz,
        counts,
    );
    let lx = owner.rect.x - group.x;
    let ly = owner.rect.y - group.y;
    let mut nz_changed = false;
    for dy in 0..oh {
        let r = ly + dy;
        let row_dst = row_ac[r].get_or_insert_with(|| {
            frame.quant_ac[channel][group.y + r][group.x..group.x + group.w].to_vec()
        });
        row_dst[lx..lx + ow].copy_from_slice(&owner_ac[dy * ow..(dy + 1) * ow]);
        let dst_off = r * group.w + lx;
        let nz_src = &owner_nz[dy * ow..(dy + 1) * ow];
        let nz_dst = &mut nzeros[dst_off..dst_off + ow];
        if nz_dst != nz_src {
            nz_dst.copy_from_slice(nz_src);
            nz_changed = true;
        }
        raw_nzeros[dst_off..dst_off + ow].copy_from_slice(&owner_raw_nz[dy * ow..(dy + 1) * ow]);
    }
    nz_changed
}

impl AcTrellis<'_> {
    /// Reprice a group at the same table, scan, transform and color state as
    /// its incumbent. A changed field or causal predictor dirties an owner.
    /// Quoting an owner that has neither change would reproduce its levels.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::vardct) fn quantize_extraslow_delta(
        &self,
        group: GroupRect,
        edited: GroupRect,
        visible: (usize, usize),
        frame: &TransformOutput,
        original_quant: &[u8],
        original_layout: Option<&AcStrategyMap>,
        quant_at: impl Fn(usize, usize) -> u8,
        cache: Option<&FrameDctCache>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<RequantizedGroup> {
        let GroupRect { x, y, w, h } = group;
        let mut nzeros: [Vec<u8>; 3] = core::array::from_fn(|c| {
            let mut out = Vec::with_capacity(w * h);
            for by in y..y + h {
                out.extend_from_slice(&frame.nzeros[c][by][x..x + w]);
            }
            out
        });
        let mut raw_nzeros: [Vec<u16>; 3] = core::array::from_fn(|c| {
            let mut out = Vec::with_capacity(w * h);
            for by in y..y + h {
                out.extend_from_slice(&frame.raw_nzeros[c][by][x..x + w]);
            }
            out
        });
        let mut row_ac: [Vec<Option<Vec<[i32; DCT_BLOCK_SIZE]>>>; 3] =
            core::array::from_fn(|_| vec![None; h]);
        let mut dirty = edited;
        let mut recoded_owners = 0;
        #[cfg(feature = "adaptive-rdo-polish")]
        let mut recoded_rows = [0; GROUP_DIM_IN_BLOCKS];
        #[cfg(feature = "adaptive-rdo-polish")]
        let mut layout_dc = Vec::new();
        let mut scratch = Quantizer::default();
        let mut incumbent_y = Vec::new();
        let mut owner_ac = Vec::new();
        let mut owner_nz = Vec::new();
        let mut owner_raw_nz = Vec::new();
        let mut counts = vec![0; 16 * w + 16];
        // Causal nzeros propagation only moves down and right; rows strictly
        // above `edited.y` cannot differ in layout, field, or predicted count.
        let start_ly = edited.y.saturating_sub(y).min(h);
        let edited_end_ly = (edited.y + edited.h).saturating_sub(y).min(h);
        let mut dirty_nzeros_until_ly = edited_end_ly;
        for ly in start_ly..h {
            if ly >= edited_end_ly && ly > dirty_nzeros_until_ly {
                break;
            }
            check_stop(stop)?;
            for lx in 0..w {
                let (bx, by) = (x + lx, y + ly);
                if !self.ac_strategy.is_first(bx, by) {
                    continue;
                }
                let quant = quant_at(bx, by);
                let predicted = core::array::from_fn(|c| {
                    let plane = &nzeros[c];
                    let top = ly.checked_sub(1).map(|top| &plane[top * w..(top + 1) * w]);
                    predict_from_top_and_left(top, &plane[ly * w..(ly + 1) * w], lx, 32) as usize
                });
                let layout_changed = original_layout.is_some_and(|prior| {
                    !prior.is_first(bx, by)
                        || prior.raw_strategy(bx, by) != self.ac_strategy.raw_strategy(bx, by)
                });
                let field_changed = quant != original_quant[by * self.blocks.0 + bx];
                let dirty_channels = if layout_changed || field_changed {
                    [true; 3]
                } else {
                    core::array::from_fn(|c| {
                        let rows = &frame.nzeros[c];
                        let top = (ly != 0).then(|| &rows[by - 1][x..x + w]);
                        predict_from_top_and_left(top, &rows[by][x..x + w], lx, 32) as usize
                            != predicted[c]
                    })
                };
                if dirty_channels == [false; 3] {
                    continue;
                }
                let owner = Owner::new(self, (bx, by), quant, visible);
                let mut any_nz_changed = false;
                if dirty_channels == [true; 3] {
                    scratch.quantize_with_prices(
                        &owner,
                        predicted,
                        true,
                        cache.filter(|_| !layout_changed),
                    );
                    // AC CfL leaves LLF slots intact. Retain these cells
                    // beside their candidate levels for a later layout commit.
                    #[cfg(feature = "adaptive-rdo-polish")]
                    if original_layout.is_some() && (layout_changed || field_changed) {
                        record_layout_dc(
                            (bx, by),
                            owner.raw,
                            scratch.source.each_ref().map(Vec::as_slice),
                            &mut layout_dc,
                        )?;
                    }
                    for channel in 0..3 {
                        any_nz_changed |= store_channel_sparse(
                            &scratch.levels[channel],
                            channel,
                            &owner,
                            group,
                            frame,
                            &mut row_ac[channel],
                            &mut nzeros[channel],
                            &mut raw_nzeros[channel],
                            &mut owner_ac,
                            &mut owner_nz,
                            &mut owner_raw_nz,
                            &mut counts,
                        );
                    }
                } else {
                    let changed = scratch.quantize_dirty_channels(
                        &owner,
                        predicted,
                        dirty_channels,
                        cache,
                        |dx, dy| &frame.quant_ac[1][by + dy][bx + dx],
                        &mut incumbent_y,
                    );
                    for (channel, dirty) in changed.into_iter().enumerate() {
                        if dirty {
                            any_nz_changed |= store_channel_sparse(
                                &scratch.levels[channel],
                                channel,
                                &owner,
                                group,
                                frame,
                                &mut row_ac[channel],
                                &mut nzeros[channel],
                                &mut raw_nzeros[channel],
                                &mut owner_ac,
                                &mut owner_nz,
                                &mut owner_raw_nz,
                                &mut counts,
                            );
                        }
                    }
                }
                if layout_changed {
                    // Raw counts belong to owners. A larger transform can
                    // cover cells that used to carry their own raw counts.
                    for channel in &mut raw_nzeros {
                        for dy in 0..owner.rect.h {
                            let start = (ly + dy) * w + lx;
                            let skip_owner = usize::from(dy == 0);
                            channel[start + skip_owner..start + owner.rect.w].fill(0);
                        }
                    }
                }
                if any_nz_changed {
                    dirty_nzeros_until_ly = dirty_nzeros_until_ly.max(ly + owner.rect.h);
                }
                let right = (dirty.x + dirty.w).max(bx + owner.rect.w);
                let bottom = (dirty.y + dirty.h).max(by + owner.rect.h);
                dirty.x = dirty.x.min(bx);
                dirty.y = dirty.y.min(by);
                dirty.w = right - dirty.x;
                dirty.h = bottom - dirty.y;
                recoded_owners += 1;
                #[cfg(feature = "adaptive-rdo-polish")]
                {
                    recoded_rows[ly] |= 1 << lx;
                }
            }
        }
        Ok(RequantizedGroup {
            rect: group,
            row_ac,
            nzeros,
            raw_nzeros,
            dirty,
            recoded_owners,
            #[cfg(feature = "adaptive-rdo-polish")]
            recoded_rows,
            #[cfg(feature = "adaptive-rdo-polish")]
            layout_dc,
        })
    }
}
