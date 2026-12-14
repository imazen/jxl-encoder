// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Principled multi-scale binomial-Gaussian Edge-Preserving Filter (EPF) selector.
//!
//! Evaluates candidate ISO/IEC 18181-1 §11.2 EPF iteration counts (`0..=3`) and
//! binary16-quantized sigma multipliers across 4 dyadic octaves (`1x, 2x, 4x, 8x`)
//! directly from strided XYB luma rows at full resolution (zero full-frame copies,
//! 5-row L2-resident sliding ring buffer for separable `[1, 4, 6, 4, 1]/16` Gaussian
//! moments).
//!
//! At each octave the scorer combines:
//! - Smooth 5x5 binomial-Gaussian SSIM dissimilarity (`1 - l * cs`)
//! - Pixel-level asymmetric high-pass detail-loss penalty `(|s - mu_s| - |c - mu_c|)_+^2`
//!   (guards micro-texture sharpness against MSE over-smoothing bias)
//! - Unsaturated high-pass artifact-gain penalty `(|c - mu_c| - |s - mu_s|)_+^2`
//!   (targets 8x8 blocking and ringing on smooth backgrounds)
//! - Combined mean + L4 spatial pooling, refined via bounded 1D log-space parabolic search.

use crate::budget::MemoryBudget;
use crate::error::{Error, Result, check_stop};
use crate::vardct::{
    ac_strategy::AcStrategyMap,
    chroma_from_luma::CflMap,
    encoder::VarDctEncoder,
    epf::{EpfSigmaParams, apply_epf_with_sigma},
    frame::DistanceParams,
    reconstruct::reconstruct_xyb,
    transform::TransformOutput,
};
use alloc::vec::Vec;

const MIN_STRENGTH: f32 = 0.0625;
const MAX_STRENGTH: f32 = 4.0;
const WIDE_PASS0_MULT: f32 = 4.0;

/// SSIM stability constants scaled to XYB luma (`Y in [0, 0.85]`).
const SSIM_C1: f32 = 1.0e-4;
const SSIM_C2: f32 = 4.0e-4;

/// Four dyadic octave weights (`1x, 2x, 4x, 8x`).
const OCTAVE_WEIGHTS: [f64; 4] = [0.35, 0.30, 0.22, 0.13];

#[derive(Clone, Copy, Debug, PartialEq)]
struct EpfSetting {
    iters: u32,
    quant_mul: Option<f32>,
    pass0_scale: Option<f32>,
    sharpness: u8,
}

impl EpfSetting {
    fn scaled(iters: u32, strength: f32, pass0_mult: Option<f32>) -> Self {
        let defs = EpfSigmaParams::default();
        Self {
            iters,
            quant_mul: Some(defs.quant_mul * strength),
            pass0_scale: pass0_mult.map(|m| defs.pass0_sigma_scale * m),
            sharpness: 7,
        }
    }

    /// Round all sigma fields through IEEE-754 binary16 so evaluation matches wire decoding.
    fn wire_sigma(self) -> Result<Option<EpfSigmaParams>> {
        if self.iters == 0 || (self.quant_mul.is_none() && self.pass0_scale.is_none()) {
            return Ok(None);
        }
        let defs = EpfSigmaParams::default();
        let f16_round = |v: f32| super::nearest_half(v).map(crate::f16::f16_bits_to_f32);
        Ok(Some(EpfSigmaParams {
            quant_mul: f16_round(self.quant_mul.unwrap_or(defs.quant_mul))?,
            pass0_sigma_scale: f16_round(self.pass0_scale.unwrap_or(defs.pass0_sigma_scale))?,
            pass2_sigma_scale: f16_round(defs.pass2_sigma_scale)?,
            border_sad_mul: f16_round(defs.border_sad_mul)?,
        }))
    }
}

/// Reusable L2-resident SoA 5-row sliding ring buffer (`[s, c, s^2, c^2, s*c]`)
/// plus precomputed source pyramid octaves (`2x, 4x, 8x`) and candidate ping-pong buffers.
#[derive(Default)]
struct PyramidScratch {
    ring: [Vec<f32>; 5],
    src_pyr: [Vec<f32>; 3],
    src_dims: [(usize, usize); 3],
    src_octaves: usize,
    cnd_pyr: [Vec<f32>; 2],
}

impl PyramidScratch {
    /// Precompute downsampled source pyramid octaves (`2x, 4x, 8x`) once per frame.
    fn prepare_source(&mut self, source_y: &[f32], stride: usize, w: usize, h: usize) {
        self.src_octaves = 0;
        let mut cur_w = w;
        let mut cur_h = h;
        for level in 0..3 {
            let nw = cur_w / 2;
            let nh = cur_h / 2;
            if nw < 4 || nh < 4 {
                break;
            }
            if level == 0 {
                downsample_2x2(source_y, stride, cur_w, cur_h, &mut self.src_pyr[0]);
            } else {
                let (prev, next) = self.src_pyr.split_at_mut(level);
                downsample_2x2(&prev[level - 1], cur_w, cur_w, cur_h, &mut next[0]);
            }
            self.src_dims[level] = (nw, nh);
            self.src_octaves = level + 1;
            cur_w = nw;
            cur_h = nh;
        }
    }

    /// Horizontally filter one row of `(src, cnd)` with 5-tap binomial `[1, 4, 6, 4, 1] / 16`
    /// into SoA ring slot `slot` (clamped boundary).
    fn blur_row_h(ring: &mut [Vec<f32>; 5], slot: usize, w: usize, s_row: &[f32], c_row: &[f32]) {
        let base = slot * w;
        let [rs, rc, rss, rcc, rsc] = ring;
        let ds = &mut rs[base..base + w];
        let dc = &mut rc[base..base + w];
        let dss = &mut rss[base..base + w];
        let dcc = &mut rcc[base..base + w];
        let dsc = &mut rsc[base..base + w];

        let border = |x: usize| -> [f32; 5] {
            let xs = [
                x.saturating_sub(2),
                x.saturating_sub(1),
                x,
                (x + 1).min(w - 1),
                (x + 2).min(w - 1),
            ];
            let weights = [0.0625f32, 0.25, 0.375, 0.25, 0.0625];
            let mut acc = [0.0f32; 5];
            for (xi, wt) in xs.into_iter().zip(weights) {
                let s = s_row[xi];
                let c = c_row[xi];
                acc[0] += wt * s;
                acc[1] += wt * c;
                acc[2] += wt * (s * s);
                acc[3] += wt * (c * c);
                acc[4] += wt * (s * c);
            }
            acc
        };

        for x in 0..2.min(w) {
            let v = border(x);
            ds[x] = v[0];
            dc[x] = v[1];
            dss[x] = v[2];
            dcc[x] = v[3];
            dsc[x] = v[4];
        }

        if w > 4 {
            let [s0, s1, s2, s3, s4] = [
                &s_row[0..w - 4],
                &s_row[1..w - 3],
                &s_row[2..w - 2],
                &s_row[3..w - 1],
                &s_row[4..w],
            ];
            let [c0, c1, c2, c3, c4] = [
                &c_row[0..w - 4],
                &c_row[1..w - 3],
                &c_row[2..w - 2],
                &c_row[3..w - 1],
                &c_row[4..w],
            ];
            let blur5 = |v0: f32, v1: f32, v2: f32, v3: f32, v4: f32| -> f32 {
                (v0 + 4.0 * v1 + 6.0 * v2 + 4.0 * v3 + v4) * 0.0625
            };
            for i in 0..(w - 4) {
                let (a0, a1, a2, a3, a4) = (s0[i], s1[i], s2[i], s3[i], s4[i]);
                let (b0, b1, b2, b3, b4) = (c0[i], c1[i], c2[i], c3[i], c4[i]);
                let out = i + 2;
                ds[out] = blur5(a0, a1, a2, a3, a4);
                dc[out] = blur5(b0, b1, b2, b3, b4);
                dss[out] = blur5(a0 * a0, a1 * a1, a2 * a2, a3 * a3, a4 * a4);
                dcc[out] = blur5(b0 * b0, b1 * b1, b2 * b2, b3 * b3, b4 * b4);
                dsc[out] = blur5(a0 * b0, a1 * b1, a2 * b2, a3 * b3, a4 * b4);
            }
        }

        let right_start = w.saturating_sub(2).max(2);
        for x in right_start..w {
            let v = border(x);
            ds[x] = v[0];
            dc[x] = v[1];
            dss[x] = v[2];
            dcc[x] = v[3];
            dsc[x] = v[4];
        }
    }

    /// Evaluate one octave directly from strided `(src, cnd)` with a 5-row SoA sliding ring buffer.
    fn eval_octave_with_ring(
        ring: &mut [Vec<f32>; 5],
        src: &[f32],
        cnd: &[f32],
        stride: usize,
        w: usize,
        h: usize,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f64> {
        let needed = 5 * w;
        for ch in ring.iter_mut() {
            if ch.len() < needed {
                ch.resize(needed, 0.0);
            }
        }

        Self::blur_row_h(ring, 0, w, &src[..w], &cnd[..w]);
        let mut loaded_up_to = 0usize;
        let fill_row = |ring: &mut [Vec<f32>; 5], y: usize| {
            let off = y * stride;
            Self::blur_row_h(ring, y % 5, w, &src[off..off + w], &cnd[off..off + w]);
        };
        for y in 1..3.min(h) {
            fill_row(ring, y);
            loaded_up_to = y;
        }

        let mut sum_ssim1 = 0.0f64;
        let mut sum_ssim4 = 0.0f64;
        let mut sum_blur1 = 0.0f64;
        let mut sum_blur4 = 0.0f64;
        let mut sum_ring1 = 0.0f64;
        let mut sum_ring4 = 0.0f64;

        for y in 0..h {
            if y & 31 == 0 {
                check_stop(stop)?;
            }
            let target_load = (y + 2).min(h - 1);
            while loaded_up_to < target_load {
                loaded_up_to += 1;
                fill_row(ring, loaded_up_to);
            }

            let bases = [
                (y.saturating_sub(2) % 5) * w,
                (y.saturating_sub(1) % 5) * w,
                (y % 5) * w,
                ((y + 1).min(h - 1) % 5) * w,
                ((y + 2).min(h - 1) % 5) * w,
            ];
            #[inline(always)]
            fn slice5(ch: &[f32], bases: [usize; 5], w: usize) -> [&[f32]; 5] {
                bases.map(|b| &ch[b..b + w])
            }
            let off = y * stride;
            let s_row = &src[off..off + w];
            let c_row = &cnd[off..off + w];

            let taps = [
                slice5(&ring[0], bases, w),
                slice5(&ring[1], bases, w),
                slice5(&ring[2], bases, w),
                slice5(&ring[3], bases, w),
                slice5(&ring[4], bases, w),
            ];
            let vert5 = |rows: [&[f32]; 5], x: usize| -> f32 {
                (rows[0][x] + 4.0 * rows[1][x] + 6.0 * rows[2][x] + 4.0 * rows[3][x] + rows[4][x])
                    * 0.0625
            };

            let mut row_ssim1 = 0.0f32;
            let mut row_ssim4 = 0.0f32;
            let mut row_blur1 = 0.0f32;
            let mut row_blur4 = 0.0f32;
            let mut row_ring1 = 0.0f32;
            let mut row_ring4 = 0.0f32;

            for x in 0..w {
                let mu_s = vert5(taps[0], x);
                let mu_c = vert5(taps[1], x);
                let m_ss = vert5(taps[2], x);
                let m_cc = vert5(taps[3], x);
                let m_sc = vert5(taps[4], x);

                let d_mu = mu_s - mu_c;
                let lum_err = (d_mu * d_mu) / (mu_s * mu_s + mu_c * mu_c + SSIM_C1);
                let var_s = (m_ss - mu_s * mu_s).max(0.0);
                let var_c = (m_cc - mu_c * mu_c).max(0.0);
                let cov = m_sc - mu_s * mu_c;
                let cs_err = (var_s + var_c - 2.0 * cov).max(0.0) / (var_s + var_c + SSIM_C2);
                let ssim_err = (lum_err + cs_err - lum_err * cs_err).max(0.0);

                // Pixel-level high-pass detail amplitude relative to smooth 5x5 local mean.
                // Pooled in L1/L4 (`O(e)`) alongside `sqrt(ssim_score)` (`O(e)`) so all
                // three terms stay dimensionally homogeneous across `d in [0.5, 12.0]`.
                let hp_s = (s_row[x] - mu_s).abs();
                let hp_c = (c_row[x] - mu_c).abs();
                let blur_d = (hp_s - hp_c).max(0.0);
                let ring_d = (hp_c - hp_s).max(0.0);

                let s2 = ssim_err * ssim_err;
                row_ssim1 += ssim_err;
                row_ssim4 += s2 * s2;

                let b2e = blur_d * blur_d;
                row_blur1 += blur_d;
                row_blur4 += b2e * b2e;

                let g2e = ring_d * ring_d;
                row_ring1 += ring_d;
                row_ring4 += g2e * g2e;
            }

            sum_ssim1 += f64::from(row_ssim1);
            sum_ssim4 += f64::from(row_ssim4);
            sum_blur1 += f64::from(row_blur1);
            sum_blur4 += f64::from(row_blur4);
            sum_ring1 += f64::from(row_ring1);
            sum_ring4 += f64::from(row_ring4);
        }

        let inv_n = 1.0 / (w * h).max(1) as f64;
        let pool =
            |s1: f64, s4: f64| -> f64 { 0.60 * (s1 * inv_n) + 0.40 * (s4 * inv_n).sqrt().sqrt() };
        let ssim_amp = pool(sum_ssim1, sum_ssim4).sqrt();
        let blur_score = pool(sum_blur1, sum_blur4);
        let ring_score = pool(sum_ring1, sum_ring4);

        Ok(ssim_amp + 18.0 * blur_score + 3.5 * ring_score)
    }

    /// Evaluate 4-octave binomial-Gaussian perceptual loss from strided XYB luma planes.
    /// Caller must call [`Self::prepare_source`] once before scoring candidates for a frame.
    fn compare_4scale(
        &mut self,
        source_y: &[f32],
        cand_y: &[f32],
        stride: usize,
        w: usize,
        h: usize,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<f32> {
        // Octave 0: read directly from strided planes (zero full-resolution copy).
        let mut total = OCTAVE_WEIGHTS[0]
            * Self::eval_octave_with_ring(&mut self.ring, source_y, cand_y, stride, w, h, stop)?;
        let mut weight_sum = OCTAVE_WEIGHTS[0];

        let mut cur_w = w;
        let mut cur_h = h;
        let mut buf_idx = 0usize;

        for level in 0..self.src_octaves {
            let oct_w = OCTAVE_WEIGHTS[level + 1];
            let next_idx = buf_idx ^ 1;
            if level == 0 {
                downsample_2x2(cand_y, stride, cur_w, cur_h, &mut self.cnd_pyr[next_idx]);
            } else {
                let (c_in, c_out) = split_pair(&mut self.cnd_pyr, buf_idx);
                downsample_2x2(c_in, cur_w, cur_w, cur_h, c_out);
            }
            let (nw, nh) = self.src_dims[level];
            cur_w = nw;
            cur_h = nh;
            buf_idx = next_idx;

            let score = Self::eval_octave_with_ring(
                &mut self.ring,
                &self.src_pyr[level],
                &self.cnd_pyr[buf_idx],
                cur_w,
                cur_w,
                cur_h,
                stop,
            )?;
            total += oct_w * score;
            weight_sum += oct_w;
        }

        Ok((total / weight_sum) as f32)
    }
}

#[inline]
fn split_pair(pair: &mut [Vec<f32>; 2], src_idx: usize) -> (&[f32], &mut Vec<f32>) {
    let [a, b] = pair;
    if src_idx == 0 { (a, b) } else { (b, a) }
}

fn downsample_2x2(src: &[f32], stride: usize, w: usize, h: usize, dst: &mut Vec<f32>) {
    let nw = w / 2;
    let nh = h / 2;
    dst.clear();
    dst.reserve(nw * nh);
    for y in 0..nh {
        let r0 = &src[(2 * y) * stride..(2 * y) * stride + w];
        let r1 = &src[(2 * y + 1) * stride..(2 * y + 1) * stride + w];
        for x in 0..nw {
            let x2 = 2 * x;
            dst.push(0.25 * (r0[x2] + r0[x2 + 1] + r1[x2] + r1[x2 + 1]));
        }
    }
}

/// Evaluate baseline, EPF-off, candidate iteration regimes, and 1D log-strength refinement.
fn search_epf_params(
    distance: f32,
    baseline: EpfSetting,
    mut eval: impl FnMut(EpfSetting) -> Result<f32>,
) -> Result<EpfSetting> {
    let mut cache: Vec<(EpfSetting, f32)> = Vec::with_capacity(10);
    let mut probe = |setting: EpfSetting| -> Result<f32> {
        if let Some(&(_, cached)) = cache.iter().find(|&&(s, _)| s == setting) {
            return Ok(cached);
        }
        let raw = eval(setting)?;
        let loss = if raw.is_finite() { raw } else { f32::INFINITY };
        cache.push((setting, loss));
        Ok(loss)
    };

    // Anchor on the incumbent baseline and EPF-off (iters = 0).
    let _ = probe(baseline)?;
    let _ = probe(EpfSetting {
        iters: 0,
        quant_mul: None,
        pass0_scale: None,
        ..baseline
    })?;

    // Distance-scaled strength probe across EPF filter depths `1..=3`.
    let anchor = (2.0 / distance).clamp(MIN_STRENGTH, MAX_STRENGTH);
    let modes: [(u32, Option<f32>); 4] = [
        (1, None),
        (2, None),
        (3, Some(1.0)),
        (3, Some(WIDE_PASS0_MULT)),
    ];

    let mut best_mode = (EpfSetting::scaled(1, anchor, None), f32::INFINITY);
    for &(iters, pass0_mult) in &modes {
        let cand = EpfSetting::scaled(iters, anchor, pass0_mult);
        let loss = probe(cand)?;
        if loss.total_cmp(&best_mode.1).is_lt() {
            best_mode = (cand, loss);
        }
    }

    // 1D bounded log-space parabolic refinement on `strength` around `anchor`.
    let (win_setting, mid_loss) = best_mode;
    let win_pass0_mult = win_setting
        .pass0_scale
        .map(|s| s / EpfSigmaParams::default().pass0_sigma_scale);
    let lo = (anchor * 0.5).max(MIN_STRENGTH);
    let hi = (anchor * 2.0).min(MAX_STRENGTH);
    let lo_loss = probe(EpfSetting::scaled(win_setting.iters, lo, win_pass0_mult))?;
    let hi_loss = probe(EpfSetting::scaled(win_setting.iters, hi, win_pass0_mult))?;

    if lo < anchor && anchor < hi {
        let (x0, x1, x2) = (lo.log2(), anchor.log2(), hi.log2());
        let slope_lo = (mid_loss - lo_loss) / (x1 - x0);
        let slope_hi = (hi_loss - mid_loss) / (x2 - x1);
        let curvature = (slope_hi - slope_lo) / (x2 - x0);
        if curvature > 1e-12 {
            let linear = slope_lo - curvature * (x0 + x1);
            let vertex_log = (-linear / (2.0 * curvature)).clamp(x0, x2);
            let refined = 2.0f32.powf(vertex_log);
            let _ = probe(EpfSetting::scaled(
                win_setting.iters,
                refined,
                win_pass0_mult,
            ))?;
        }
    }

    Ok(cache
        .iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("at least baseline evaluated")
        .0)
}

pub(in crate::vardct) struct Frame<'a> {
    pub visible: (usize, usize),
    pub blocks: (usize, usize),
    pub source_y: &'a [f32],
    pub layout: &'a AcStrategyMap,
    pub cfl: &'a CflMap,
    pub quant: &'a [u8],
    pub transform: &'a TransformOutput,
}

impl Frame<'_> {
    fn fit(
        &self,
        encoder: &VarDctEncoder,
        params: &DistanceParams,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<EpfSetting> {
        let (w, h) = self.visible;
        let (bx, by) = self.blocks;
        let (stride, padded_height) = (8 * bx, 8 * by);
        let budget = encoder.budget.as_ref();
        let _guard =
            MemoryBudget::reserve_opt(budget, (stride as u64 * padded_height as u64) * 32)?;

        let base = reconstruct_xyb(
            &self.transform.quant_dc,
            &self.transform.quant_ac,
            params,
            self.quant,
            self.cfl,
            self.layout,
            bx,
            by,
            params.dc_adaptive_smoothing(encoder.resolved_improvements.dc_adaptive_smoothing),
            encoder.profile.quant_weights_libjxl,
            encoder.profile.dct_pass_order_libjxl,
        );
        let mut pyr = PyramidScratch::default();
        pyr.prepare_source(self.source_y, stride, w, h);
        let pre_loss = pyr.compare_4scale(self.source_y, &base[1], stride, w, h, stop)?;

        let baseline = EpfSetting {
            iters: params.epf_iters,
            quant_mul: params.epf_sigma.map(|s| s.quant_mul),
            pass0_scale: params.epf_sigma.map(|s| s.pass0_sigma_scale),
            sharpness: default_sharpness(params.distance),
        };

        let mut scratch_planes = base.clone();
        let mut sharpness = alloc::vec![baseline.sharpness; bx * by];

        search_epf_params(params.distance, baseline, |cand| {
            check_stop(stop)?;
            if cand.iters == 0 {
                return Ok(pre_loss);
            }
            scratch_planes.clone_from(&base);
            sharpness.fill(cand.sharpness);
            apply_epf_with_sigma(
                &mut scratch_planes,
                self.quant,
                &sharpness,
                params.scale,
                cand.iters,
                bx,
                by,
                stride,
                padded_height,
                self.layout,
                self.visible,
                budget,
                cand.wire_sigma()?,
            )?;
            pyr.compare_4scale(self.source_y, &scratch_planes[1], stride, w, h, stop)
        })
    }

    pub(in crate::vardct) fn apply(
        &self,
        encoder: &VarDctEncoder,
        params: &mut DistanceParams,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Option<Vec<u8>>> {
        let (w, h) = self.visible;
        if w < 4 || h < 4 || !(0.5..=24.0).contains(&params.distance) {
            return Ok(None);
        }
        let chosen = match self.fit(encoder, params, stop) {
            Ok(setting) => setting,
            Err(Error::AllocationLimit { .. }) => return Ok(None),
            Err(err) => return Err(err),
        };
        params.epf_sigma = chosen.wire_sigma()?;
        params.epf_iters = chosen.iters;
        if crate::vardct::regional_pipeline::trace_enabled() {
            eprintln!("adaptive_epf_fit selected={chosen:?}");
        }
        Ok(Some(alloc::vec![
            chosen.sharpness;
            self.blocks.0 * self.blocks.1
        ]))
    }
}

fn default_sharpness(distance: f32) -> u8 {
    let t = super::low_quality_position(distance);
    if t >= 0.75 {
        1
    } else if t >= 0.5 {
        2
    } else if t >= 0.25 {
        3
    } else if distance < 1.4 {
        7
    } else if distance < 1.75 {
        6
    } else if distance < 3.5 {
        5
    } else {
        4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trial_uses_the_extra_slow_header_rounding() {
        let low = crate::f16::f16_bits_to_f32(0x375c);
        let high = crate::f16::f16_bits_to_f32(0x375d);
        let setting = EpfSetting {
            quant_mul: Some(low + (high - low) * 0.75),
            ..EpfSetting::scaled(3, 1.0, Some(1.0))
        };
        let sigma = setting.wire_sigma().unwrap().unwrap();
        assert_eq!(sigma.quant_mul.to_bits(), high.to_bits());
        assert_eq!(
            crate::f16::f32_to_f16_bits(sigma.quant_mul).unwrap(),
            0x375d
        );
    }

    #[test]
    fn fit_keeps_baseline_on_identical_proxy_scores() {
        let baseline = EpfSetting::scaled(2, 0.25, None);
        assert_eq!(
            search_epf_params(4.0, baseline, |_| Ok(1.0)).unwrap(),
            baseline
        );
    }

    #[test]
    fn binomial_pyramid_prefers_unchanged_and_penalizes_blur_and_blocking() {
        let (w, h, stride) = (32, 32, 40);
        let mut src = alloc::vec![0.25f32; stride * h];
        for y in 0..h {
            for x in 0..w {
                src[y * stride + x] = 0.25 + 0.08 * if (x + y) & 1 == 0 { 1.0 } else { -1.0 };
            }
        }
        let mut pyr = PyramidScratch::default();
        pyr.prepare_source(&src, stride, w, h);
        let id_loss = pyr.compare_4scale(&src, &src, stride, w, h, None).unwrap();
        assert!(id_loss < 1e-6, "expected ~0 identity loss, got {id_loss}");

        let blurred = alloc::vec![0.25f32; stride * h];
        let blur_loss = pyr
            .compare_4scale(&src, &blurred, stride, w, h, None)
            .unwrap();
        assert!(
            blur_loss > 0.2,
            "expected strong blur penalty, got {blur_loss}"
        );

        let mut blocky = alloc::vec![0.30f32; stride * h];
        let smooth = blocky.clone();
        for y in 0..h {
            for x in 0..w {
                blocky[y * stride + x] = 0.30 + 0.05 * ((x / 8 + y / 8) % 2) as f32;
            }
        }
        pyr.prepare_source(&smooth, stride, w, h);
        let block_loss = pyr
            .compare_4scale(&smooth, &blocky, stride, w, h, None)
            .unwrap();
        assert!(
            block_loss > 0.05,
            "expected blocking penalty, got {block_loss}"
        );
    }
}
