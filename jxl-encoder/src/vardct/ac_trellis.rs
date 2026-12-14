// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Two-pass exact-ANS-histogram frequency-weighted AC Trellis RDOQ for
//! [`crate::api::LossyTuning::Ssim2`].
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`, `no_std + alloc`, zero external
//! dependencies).
//!
//! - **Pass 1:** Tokenizes the initial quantized AC blocks with the active
//!   [`BlockCtxMap`] and custom coefficient orders and trains a real JXL ANS
//!   entropy code (`OwnedAnsEntropyCode`), extracting exact fractional bit costs
//!   `12.0 - log2(freq) + extra_bits` per `(context, packed_val)`.
//! - **Pass 2:** In parallel across independent 32×32-block AC groups, runs
//!   exact-ANS-priced, SSIMULACRA2-spectrally-weighted trellis quantization per
//!   transform block (Y first, roundtripping post-trellis Y through exact
//!   `AdjustQuantBias` before CfL subtraction on X and B so encoder/decoder CfL
//!   stays 100% exact).
//!
//! Unlike generic MSE shrinkage RDOQ, SSIMULACRA2 has strongly asymmetric
//! channel/frequency sensitivities:
//! - `Y` `s2/s3` (`f <= 0.22`) carries huge L1 SSIM weight (`225.2 + 176.4`) and
//!   zero `artifact` weight at `s0..s2` → protected with contrast-preserving
//!   shrinkage weighting.
//! - `Y` `s0` Nyquist (`f > 0.40`) has zero L1 weight → priced aggressively.
//! - `X` `s2/s3` (`f <= 0.25`) is protected against ringing, while `s0` HF X
//!   (`f > 0.35`, weight `< 0.001`) is pruned aggressively.
//! - `B` `s3/s4` low-freq (`f <= 0.14`, DCT16/32/64 low-AC) is heavily protected
//!   (`w = 95 + 171 + 23`), while `s0/s1/s2` HF B (`f > 0.25`, weight `< 0.002`)
//!   is zeroed aggressively for large free bit savings.

#![allow(clippy::needless_range_loop)]
use alloc::vec;
use alloc::vec::Vec;
use std::sync::OnceLock;

use super::ac_context::{NON_ZERO_BUCKETS, ZERO_DENSITY_CONTEXT_COUNT, zero_density_context};
use super::ac_group::{
    ac_strategy_info, collect_ac_coefficients_into, get_coeff_order, num_nonzero_8x8_except_dc,
    num_nonzero_except_llf, predict_from_top_and_left,
};
use super::ac_strategy::{
    AcStrategyMap, RAW_STRATEGY_AFV0, RAW_STRATEGY_AFV1, RAW_STRATEGY_AFV2, RAW_STRATEGY_AFV3,
    RAW_STRATEGY_DCT2X2, RAW_STRATEGY_DCT4X4, RAW_STRATEGY_DCT4X8, RAW_STRATEGY_DCT8,
    RAW_STRATEGY_DCT8X4, RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT32X32, RAW_STRATEGY_DCT64X64,
    RAW_STRATEGY_IDENTITY, apply_idct_for_strategy,
};
use super::chroma_from_luma::{CflMap, ytob_ratio, ytox_ratio};
use super::coeff_order::{
    compute_custom_orders_with_tuning, count_zero_coefficients, get_custom_order,
};
use super::common::{
    BLOCK_DIM, DCT_BLOCK_SIZE, GROUP_DIM_IN_BLOCKS, TILE_DIM_IN_BLOCKS, div_ceil, pack_signed,
};
use super::encoder::VarDctEncoder;
use super::frame::DistanceParams;
use super::quant::quant_weights_for;
use super::quantize::adjust_quant_bias;
use super::ssim2_rdo::Ssim2BlockSens;
use super::transform::{FrameDctCache, TransformOutput};
use super::tuning_policy::Ssim2TuneKnobs;
use crate::entropy_coding::ans::ANS_LOG_TAB_SIZE;
use crate::entropy_coding::encode::{
    AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy,
};
use crate::entropy_coding::encode_ans::OwnedAnsEntropyCode;
use crate::entropy_coding::hybrid_uint::HybridUintConfig;
use crate::entropy_coding::token::Token;
use crate::error::Result;

const SMALL_VAL_LUT: usize = 64;

/// Exact fractional-bit lookup table derived from a trained JXL ANS code.
pub(super) struct AnsCostTable {
    context_map: Vec<u8>,
    uint_configs: Vec<HybridUintConfig>,
    sym_bits: Vec<Vec<f32>>,
    small_cost: Vec<[f32; SMALL_VAL_LUT]>,
}

/// Symbol counts and hybrid integer payload under one frozen AC context map.
#[cfg(feature = "adaptive-rdo")]
#[derive(Clone)]
pub(super) struct AdaptiveAcRate {
    histograms: Vec<[u32; 128]>,
    extra_bits: u64,
}

#[cfg(feature = "adaptive-rdo")]
impl AdaptiveAcRate {
    pub(super) fn merge(&mut self, other: &Self) {
        debug_assert_eq!(self.histograms.len(), other.histograms.len());
        for (total, group) in self.histograms.iter_mut().zip(&other.histograms) {
            for (total, count) in total.iter_mut().zip(group) {
                *total += count;
            }
        }
        self.extra_bits += other.extra_bits;
    }

    pub(super) fn bits(&self) -> f32 {
        use crate::entropy_coding::extraslow_prices::f_log2;

        let mut bits = self.extra_bits as f64;
        for hist in &self.histograms {
            let total = hist.iter().sum::<u32>();
            if total == 0 {
                continue;
            }
            let log_total = f_log2(f64::from(total));
            for &n in hist {
                if n > 0 {
                    bits += f64::from(n) * (log_total - f_log2(f64::from(n)));
                }
            }
        }
        bits as f32
    }
}

#[inline]
fn fast_log2_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = (((bits >> 23) & 0xff) as i32 - 127) as f32;
    let mant = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let t = (mant - 1.0) / (mant + 1.0);
    let t2 = t * t;
    let poly = 1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0)));
    exp + 2.885_39 * t * poly
}

impl AnsCostTable {
    #[cfg(feature = "adaptive-rdo")]
    pub(super) fn from_frozen_prices(
        prices: crate::entropy_coding::extraslow_prices::FrozenPrices,
    ) -> Self {
        let config = HybridUintConfig::default_config();
        let small_cost = prices
            .symbols
            .iter()
            .map(|bits| {
                core::array::from_fn(|u| {
                    let (token, _, extra) = config.encode(u as u32);
                    bits[token as usize] + extra as f32
                })
            })
            .collect();
        Self {
            context_map: prices.context_map,
            uint_configs: vec![config; prices.symbols.len()],
            sym_bits: prices.symbols,
            small_cost,
        }
    }

    #[cfg(all(test, any(feature = "adaptive-rdo", feature = "__internal_recon_hook")))]
    pub(super) fn from_test_small_costs(small_cost: Vec<[f32; SMALL_VAL_LUT]>) -> Self {
        let num_hists = small_cost.len().max(1);
        let context_map: Vec<u8> = (0..num_hists).map(|i| (i % 255) as u8).collect();
        let uint_configs = vec![HybridUintConfig::default_config(); num_hists];
        let sym_bits = small_cost.iter().map(|r| r.to_vec()).collect();
        Self {
            context_map,
            uint_configs,
            sym_bits,
            small_cost,
        }
    }

    pub(super) fn from_ans(code: &OwnedAnsEntropyCode) -> Self {
        let num_hists = code.histograms.len().max(1);
        let default_cfg = HybridUintConfig::default_config();
        let mut uint_configs = Vec::with_capacity(num_hists);
        let mut sym_bits = Vec::with_capacity(num_hists);
        let mut small_cost = Vec::with_capacity(num_hists);

        for h in 0..num_hists {
            let cfg = code.uint_configs.get(h).copied().unwrap_or(default_cfg);
            uint_configs.push(cfg);

            let counts = code
                .histograms
                .get(h)
                .map(|hist| hist.counts.as_slice())
                .unwrap_or(&[]);
            let mut sb = vec![ANS_LOG_TAB_SIZE as f32 + 2.0; counts.len().max(1)];
            for (sym, &cnt) in counts.iter().enumerate() {
                if cnt > 0 {
                    sb[sym] = (ANS_LOG_TAB_SIZE as f32 - fast_log2_f32(cnt as f32)).max(0.01);
                }
            }

            let mut lut = [0.0f32; SMALL_VAL_LUT];
            for (u, slot) in lut.iter_mut().enumerate() {
                let (tok, _, extra) = cfg.encode(u as u32);
                let base = sb
                    .get(tok as usize)
                    .copied()
                    .unwrap_or(ANS_LOG_TAB_SIZE as f32 + 2.0);
                *slot = base + extra as f32;
            }

            sym_bits.push(sb);
            small_cost.push(lut);
        }

        Self {
            context_map: code.context_map.clone(),
            uint_configs,
            sym_bits,
            small_cost,
        }
    }

    #[cfg(feature = "adaptive-rdo")]
    pub(super) fn empty_adaptive_rate(&self) -> AdaptiveAcRate {
        AdaptiveAcRate {
            histograms: vec![[0; 128]; self.uint_configs.len()],
            extra_bits: 0,
        }
    }

    #[cfg(feature = "adaptive-rdo")]
    pub(super) fn adaptive_rate<'a>(
        &self,
        tokens: impl IntoIterator<Item = &'a Token>,
    ) -> AdaptiveAcRate {
        let mut rate = self.empty_adaptive_rate();
        self.add_adaptive_tokens(&mut rate, tokens);
        rate
    }

    #[cfg(feature = "adaptive-rdo")]
    pub(super) fn add_adaptive_tokens<'a>(
        &self,
        rate: &mut AdaptiveAcRate,
        tokens: impl IntoIterator<Item = &'a Token>,
    ) {
        for token in tokens {
            let cluster = self.context_map[token.context() as usize] as usize;
            let (symbol, _, extra) = self.uint_configs[cluster].encode(token.value);
            rate.histograms[cluster][(symbol as usize).min(127)] += 1;
            rate.extra_bits += u64::from(extra);
        }
    }

    /// Adaptive symbol entropy with the frozen clustering and integer codes.
    #[cfg(feature = "adaptive-rdo-polish")]
    pub(super) fn adaptive_bits<'a>(&self, tokens: impl IntoIterator<Item = &'a Token>) -> f32 {
        self.adaptive_rate(tokens).bits()
    }

    #[inline(always)]
    pub(super) fn token_bits(&self, ctx: usize, u_val: u32) -> f32 {
        let h = self.context_map.get(ctx).copied().unwrap_or(0) as usize;
        let h = h.min(self.small_cost.len() - 1);
        if (u_val as usize) < SMALL_VAL_LUT {
            return self.small_cost[h][u_val as usize];
        }
        let (tok, _, extra) = self.uint_configs[h].encode(u_val);
        let base = self.sym_bits[h]
            .get(tok as usize)
            .copied()
            .unwrap_or(ANS_LOG_TAB_SIZE as f32 + 2.0);
        base + extra as f32
    }
}

#[inline(always)]
pub(super) fn nz_context(non_zeros: usize, block_ctx: usize, num_ctxs: usize) -> usize {
    let nz_bucket = if non_zeros < 8 {
        non_zeros
    } else if non_zeros >= 64 {
        36
    } else {
        4 + non_zeros / 2
    };
    nz_bucket * num_ctxs + block_ctx
}

#[inline(always)]
pub(super) fn zd_offset(block_ctx: usize, num_ctxs: usize) -> usize {
    num_ctxs * NON_ZERO_BUCKETS + ZERO_DENSITY_CONTEXT_COUNT * block_ctx
}

/// Smoothstep interpolation `0..1` for `x` in `[e0, e1]`.
#[inline(always)]
fn smooth_ramp(x: f32, e0: f32, e1: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// SSIMULACRA2 spectral distortion weight for `(channel, fx, fy)` in a
/// `(block_width x block_height)` DCT block.
///
/// Normalized radial frequency `f = sqrt((fx/bw)^2 + (fy/bh)^2)`:
/// - `f <= 0.125`: scales `s3/s4` (8x/16x)
/// - `f <= 0.25`:  scale  `s2` (4x)
/// - `f <= 0.50`:  scale  `s1` (2x)
/// - `f >  0.50`:  scale  `s0` (1x Nyquist corner)
#[inline(always)]
fn ssim2_freq_weight(
    channel: usize,
    pos: usize,
    block_width: usize,
    block_height: usize,
    knobs: &Ssim2TuneKnobs,
) -> f32 {
    let fy = pos / block_width;
    let fx = pos % block_width;
    let ux = fx as f32 / block_width as f32;
    let uy = fy as f32 / block_height as f32;
    let f = (ux * ux + uy * uy).sqrt();
    match channel {
        1 => {
            // Y: protect s2/s3 (f <= 0.22), taper toward s0 Nyquist (f >= 0.55)
            let t = smooth_ramp(f, 0.22, 0.62);
            let mut w = 1.0 + t * (knobs.trellis_y_hf_w - 1.0);
            if knobs.trellis_y_nyq_w != 1.0 {
                // Dedicated r=6..7 HF-tail taper leaving r=1..5 100% untouched!
                let t_nyq = smooth_ramp(f, 0.70, 1.15);
                w *= 1.0 + t_nyq * (knobs.trellis_y_nyq_w - 1.0);
            }
            w
        }
        0 => {
            // X: protect s2/s3 (f <= 0.22), aggressively prune s0 HF (f >= 0.45)
            let t = smooth_ramp(f, 0.22, 0.50);
            knobs.trellis_x_w + t * (knobs.trellis_x_hf_w - knobs.trellis_x_w)
        }
        _ => {
            // B: protect s3/s4 low-AC (f <= 0.14), drop s0/s1/s2 HF (f >= 0.30)
            let t = smooth_ramp(f, 0.12, 0.32);
            knobs.trellis_b_lf_w + t * (knobs.trellis_b_hf_w - knobs.trellis_b_lf_w)
        }
    }
}

#[inline(always)]
fn coeff_distortion(val: f32, q: i32, channel: usize, w_freq: f32, y_shrink_pen: f32) -> f32 {
    let deq = adjust_quant_bias(q, channel);
    let err = val - deq;
    let mut d = w_freq * err * err;
    if channel == 1 && y_shrink_pen != 1.0 && deq.abs() < val.abs() {
        d *= y_shrink_pen;
    }
    d
}

/// Precomputed phase-locked multi-scale (`s = 0..5`) box-downsampled + `sigma = 1.5`
/// Gaussian LP/HP basis energies for every JXL VarDCT transform strategy.
///
/// Computed once via actual `apply_idct_for_strategy` impulses so Parseval scaling
/// and sub-block phase alignment match the wire decoder bit-for-bit.
pub(super) struct DctSsim2Basis {
    /// Separable 1D basis energies for `W in [8, 16, 32, 64, 128]` (index `0..5`),
    /// `scale in 0..5`, `f in 0..W`.
    pub(super) e_tot_1d: [[[f32; 128]; 5]; 5],
    pub(super) e_lp_1d: [[[f32; 128]; 5]; 5],
    /// Non-separable 1×1 strategies (`DCT4X8, DCT8X4, DCT4X4, AFV0..3, DCT2X2, IDENTITY`):
    /// exact 2D `e_lp` and `e_hp` at `scale in 0..5`, `pos in 0..64`.
    pub(super) small_lp: [[[f32; 64]; 5]; 9],
    pub(super) small_hp: [[[f32; 64]; 5]; 9],
}

const SMALL_BASIS_STRATS: [u8; 9] = [
    RAW_STRATEGY_DCT4X8,
    RAW_STRATEGY_DCT8X4,
    RAW_STRATEGY_DCT4X4,
    RAW_STRATEGY_AFV0,
    RAW_STRATEGY_AFV1,
    RAW_STRATEGY_AFV2,
    RAW_STRATEGY_AFV3,
    RAW_STRATEGY_DCT2X2,
    RAW_STRATEGY_IDENTITY,
];

#[inline(always)]
pub(super) fn dim_to_idx(dim: usize) -> usize {
    match dim {
        8 => 0,
        16 => 1,
        32 => 2,
        64 => 3,
        _ => 4,
    }
}

#[inline(always)]
pub(super) fn small_strat_idx(raw_strategy: u8) -> Option<usize> {
    match raw_strategy {
        RAW_STRATEGY_DCT4X8 => Some(0),
        RAW_STRATEGY_DCT8X4 => Some(1),
        RAW_STRATEGY_DCT4X4 => Some(2),
        RAW_STRATEGY_AFV0 => Some(3),
        RAW_STRATEGY_AFV1 => Some(4),
        RAW_STRATEGY_AFV2 => Some(5),
        RAW_STRATEGY_AFV3 => Some(6),
        RAW_STRATEGY_DCT2X2 => Some(7),
        RAW_STRATEGY_IDENTITY => Some(8),
        _ => None,
    }
}

pub(super) fn dct_ssim2_basis() -> &'static DctSsim2Basis {
    static BASIS: OnceLock<DctSsim2Basis> = OnceLock::new();
    BASIS.get_or_init(|| {
        // Exact normalized 1D Gaussian kernel (sigma = 1.5, radius = 5).
        let mut g = [0.0f32; 11];
        let mut g_sum = 0.0f32;
        for k in -5i32..=5 {
            let v = (-(k * k) as f32 / (2.0 * 1.5 * 1.5)).exp();
            g[(k + 5) as usize] = v;
            g_sum += v;
        }
        for v in &mut g {
            *v /= g_sum;
        }
        let g_sq_sum: f32 = g.iter().map(|&v| v * v).sum();

        let mut e_tot_1d = [[[0.0f32; 128]; 5]; 5];
        let mut e_lp_1d = [[[0.0f32; 128]; 5]; 5];

        let dims = [
            (8usize, Some(RAW_STRATEGY_DCT8)),
            (16usize, Some(RAW_STRATEGY_DCT16X16)),
            (32usize, Some(RAW_STRATEGY_DCT32X32)),
            (64usize, Some(RAW_STRATEGY_DCT64X64)),
            (128usize, None),
        ];
        for (di, &(w, strat_opt)) in dims.iter().enumerate() {
            let mut imp = if strat_opt.is_some() {
                vec![0.0f32; w * w]
            } else {
                Vec::new()
            };
            let mut out = if strat_opt.is_some() {
                vec![0.0f32; w * w]
            } else {
                Vec::new()
            };
            let mut b = [0.0f32; 128];
            let mut down = [0.0f32; 128];
            for f in 0..w {
                if let Some(strat) = strat_opt {
                    imp[f] = 1.0;
                    apply_idct_for_strategy(strat, &imp, &mut out, false);
                    imp[f] = 0.0;
                    // Square JXL DCT stores (row_freq=0, col_freq=f) at imp[f], so out[y * w + 0]
                    // varies along y with the exact 1D basis function while x is constant 1.0.
                    for y in 0..w {
                        b[y] = out[y * w];
                    }
                } else {
                    b[..128].fill(0.0);
                    b[f] = 1.0;
                    super::dct::idct1d_128(&mut b[..128]);
                }
                for s in 0..5 {
                    let step = 1usize << s;
                    if step <= w {
                        let m = w / step;
                        let inv_step = 1.0 / step as f32;
                        let mut tot = 0.0f32;
                        for j in 0..m {
                            let mut acc = 0.0f32;
                            let base = j * step;
                            for t in 0..step {
                                acc += b[base + t];
                            }
                            let v = acc * inv_step;
                            down[j] = v;
                            tot += v * v;
                        }
                        let e_tot = tot / m as f32;
                        // Exact zero-halo 1D Gaussian LP energy summed over all affected taps / m.
                        let mut lp = 0.0f32;
                        for x in -5i32..(m as i32 + 5) {
                            let mut acc = 0.0f32;
                            for k in -5i32..=5 {
                                let idx = x + k;
                                if idx >= 0 && (idx as usize) < m {
                                    acc += g[(k + 5) as usize] * down[idx as usize];
                                }
                            }
                            lp += acc * acc;
                        }
                        let e_lp = (lp / m as f32).min(e_tot);
                        e_tot_1d[di][s][f] = e_tot;
                        e_lp_1d[di][s][f] = e_lp;
                    } else {
                        // Box exceeds block width (only s=4, 16px on W=8): half-box weight.
                        let mut acc = 0.0f32;
                        for &v in &b[..w] {
                            acc += v;
                        }
                        let mean = acc / w as f32;
                        let frac = w as f32 / step as f32;
                        let e_tot = frac * mean * mean;
                        let e_lp = e_tot * g_sq_sum;
                        e_tot_1d[di][s][f] = e_tot;
                        e_lp_1d[di][s][f] = e_lp;
                    }
                }
            }
        }

        // Exact 2D multi-scale energies for the 9 small 1×1 strategies (scales 0..5).
        let mut small_lp = [[[0.0f32; 64]; 5]; 9];
        let mut small_hp = [[[0.0f32; 64]; 5]; 9];
        let mut imp8 = [0.0f32; 64];
        let mut px8 = [0.0f32; 64];
        let mut htmp = [0.0f32; 18 * 8]; // max m=8, halo 5+8+5=18
        let g_sq_2d = g_sq_sum * g_sq_sum;
        for (si, &strat) in SMALL_BASIS_STRATS.iter().enumerate() {
            for pos in 0..64 {
                imp8[pos] = 1.0;
                apply_idct_for_strategy(strat, &imp8, &mut px8, false);
                imp8[pos] = 0.0;
                for s in 0..3 {
                    let step = 1usize << s;
                    let m = 8 / step;
                    let inv_area = 1.0 / (step * step) as f32;
                    let mut d = [0.0f32; 64];
                    let mut tot = 0.0f32;
                    for my in 0..m {
                        for mx in 0..m {
                            let mut acc = 0.0f32;
                            for dy in 0..step {
                                let row = (my * step + dy) * 8 + mx * step;
                                for dx in 0..step {
                                    acc += px8[row + dx];
                                }
                            }
                            let v = acc * inv_area;
                            d[my * m + mx] = v;
                            tot += v * v;
                        }
                    }
                    let e_tot = tot / (m * m) as f32;
                    let ext = m + 10;
                    // Horizontal 1D Gaussian into htmp[my * ext + hx]
                    for my in 0..m {
                        for hx in 0..ext {
                            let x = hx as i32 - 5;
                            let mut acc = 0.0f32;
                            for k in -5i32..=5 {
                                let ix = x + k;
                                if ix >= 0 && (ix as usize) < m {
                                    acc += g[(k + 5) as usize] * d[my * m + ix as usize];
                                }
                            }
                            htmp[my * ext + hx] = acc;
                        }
                    }
                    // Vertical 1D Gaussian over all ext x ext affected pixels
                    let mut lp = 0.0f32;
                    for hy in 0..ext {
                        let y = hy as i32 - 5;
                        for hx in 0..ext {
                            let mut acc = 0.0f32;
                            for k in -5i32..=5 {
                                let iy = y + k;
                                if iy >= 0 && (iy as usize) < m {
                                    acc += g[(k + 5) as usize] * htmp[iy as usize * ext + hx];
                                }
                            }
                            lp += acc * acc;
                        }
                    }
                    let e_lp = (lp / (m * m) as f32).min(e_tot);
                    small_lp[si][s][pos] = e_lp;
                    small_hp[si][s][pos] = (e_tot - e_lp).max(0.0);
                }
                // s = 3 (8x8 box -> 1 pixel) and s = 4 (16x16 box -> quarter-box area_4 * 0.25 * mean^2)
                let mean: f32 = px8.iter().sum::<f32>() * (1.0 / 64.0);
                let e_tot_3 = mean * mean;
                let e_lp_3 = e_tot_3 * g_sq_2d;
                small_lp[si][3][pos] = e_lp_3;
                small_hp[si][3][pos] = (e_tot_3 - e_lp_3).max(0.0);
                let e_tot_4 = 0.25 * e_tot_3;
                let e_lp_4 = e_tot_4 * g_sq_2d;
                small_lp[si][4][pos] = e_lp_4;
                small_hp[si][4][pos] = (e_tot_4 - e_lp_4).max(0.0);
            }
        }

        DctSsim2Basis {
            e_tot_1d,
            e_lp_1d,
            small_lp,
            small_hp,
        }
    })
}

/// Reusable scratch buffers for `trellis_optimize_channel` and Viterbi DP.
struct TrellisBlockScratch {
    vals: Vec<f32>,
    w_freq: Vec<f32>,
    d_zero: Vec<f32>,
    q_scan: Vec<i32>,
    nz_pos: Vec<usize>,
    tok_bits: Vec<f32>,
    zero_bits: Vec<f32>,
    // Parseval multi-scale SSIM & Exact-SSIM2 Viterbi per-coeff arrays
    c_orig: Vec<f32>,
    step_xyb: Vec<f32>,
    p_low: Vec<f32>,
    p_hi: Vec<f32>,
    w_quad: Vec<f32>,
    w_det: Vec<f32>,
    w_art: Vec<f32>,
    suffix_d0: Vec<f32>,
    nz_est: Vec<usize>,
    bp_q: Vec<[i32; 2]>,
    bp_eob: Vec<[bool; 2]>,
    q_trial: Vec<i32>,
    q_best: Vec<i32>,
    counted: Option<super::ac_count_trellis::CountTrellis>,
    has_seed: bool,
    preserve_llf: bool,
}

impl TrellisBlockScratch {
    fn new() -> Self {
        Self {
            vals: Vec::with_capacity(1024),
            w_freq: Vec::with_capacity(1024),
            d_zero: Vec::with_capacity(1024),
            q_scan: Vec::with_capacity(1024),
            nz_pos: Vec::with_capacity(256),
            tok_bits: Vec::with_capacity(1024),
            zero_bits: Vec::with_capacity(1024),
            c_orig: Vec::with_capacity(1024),
            step_xyb: Vec::with_capacity(1024),
            p_low: Vec::with_capacity(1024),
            p_hi: Vec::with_capacity(1024),
            w_quad: Vec::with_capacity(1024),
            w_det: Vec::with_capacity(1024),
            w_art: Vec::with_capacity(1024),
            suffix_d0: Vec::with_capacity(1025),
            nz_est: Vec::with_capacity(1024),
            bp_q: Vec::with_capacity(1024),
            bp_eob: Vec::with_capacity(1024),
            q_trial: Vec::with_capacity(1024),
            q_best: Vec::with_capacity(1024),
            counted: None,
            has_seed: false,
            preserve_llf: false,
        }
    }
}

/// Exact 2-State Backward Viterbi DP AC Trellis RDOQ with simultaneous EOB termination.
///
/// Supports BOTH:
/// - **Exact-SSIM2 mode** (`sens == Some(...)`): true phase-locked multi-scale SSIMULACRA2
///   quadratic distortion (`w_mean * E_lp + w_var * E_hp`) + Y `detail_lost` shrinkage
///   penalty + X/B `artifact` overshoot penalty, in exact `[wsum]` units against
///   `lambda = global_lambda * trellis_ssim2_lambda_mul` `[wsum / bit]`.
/// - **Quant-space mode** (`sens == None`): flat/frequency-weighted `(val - deq)^2`
///   against `lambda = blk_lambda`.
#[allow(clippy::too_many_arguments)]
fn trellis_optimize_channel_viterbi(
    dct_coeffs: &[f32],
    weights: &[f32],
    qac_qm: f32,
    channel: usize,
    raw_strategy: u8,
    block_width: usize,
    block_height: usize,
    bx: usize,
    by: usize,
    covered_x: usize,
    covered_y: usize,
    xsize_blocks: usize,
    order: &[u32],
    block_ctx: usize,
    num_ctxs: usize,
    pred_nzeros: i32,
    ans_cost: &AnsCostTable,
    blk_lambda: f32,
    global_lambda: f64,
    sens: Option<&Ssim2BlockSens>,
    knobs: &Ssim2TuneKnobs,
    flat: &mut [i32],
    sc: &mut TrellisBlockScratch,
) -> u16 {
    let (cx_o, cy_o, covered_blocks, log2_cb, _) = ac_strategy_info(raw_strategy);
    let size = (cx_o * cy_o * DCT_BLOCK_SIZE).min(order.len());
    for v in flat[..size].iter_mut() {
        *v = 0;
    }
    if size <= covered_blocks {
        return 0;
    }

    let n_ac = size - covered_blocks;
    sc.vals.resize(n_ac, 0.0);
    sc.c_orig.resize(n_ac, 0.0);
    sc.step_xyb.resize(n_ac, 0.0);
    sc.w_quad.resize(n_ac, 0.0);
    sc.w_det.resize(n_ac, 0.0);
    sc.w_art.resize(n_ac, 0.0);
    sc.d_zero.resize(n_ac, 0.0);
    sc.q_scan.resize(n_ac, 0);

    let inv_qac = 1.0 / qac_qm.max(1e-12);
    let use_ssim2 = sens.is_some() && global_lambda > 0.0;
    // `global_lambda` from ssim2_rdo carries Euler's alpha_ssim=2.0 factor, so true
    // ∂J/∂R in [wsum / bit] is `0.5 * global_lambda`.
    let lambda = if use_ssim2 {
        0.5 * (global_lambda as f32) * knobs.trellis_ssim2_lambda_mul
    } else {
        blk_lambda
    };
    if lambda <= 0.0 {
        return 0;
    }

    // Aggregate per-block SSIM2 sensitivities across this transform's covered 8×8 blocks.
    let mut bm = [0.0f32; 5];
    let mut bv = [0.0f32; 5];
    let mut ba = [0.0f32; 5];
    let mut bd = [0.0f32; 2];
    if let Some(s_map) = sens {
        for sy in 0..covered_y {
            let row = (by + sy) * xsize_blocks;
            for sx in 0..covered_x {
                let bidx = row + bx + sx;
                for s in 0..5 {
                    if !s_map.w_mean[s][channel].is_empty() {
                        bm[s] += s_map.w_mean[s][channel][bidx];
                        bv[s] += s_map.w_var[s][channel][bidx];
                        ba[s] += s_map.w_art[s][channel][bidx];
                    }
                    // Y error also shifts pos_b = (B - Y) + 0.55 at s=3,4 when B is active.
                    if channel == 1 && s >= 3 && !s_map.w_mean[s][2].is_empty() {
                        bm[s] += 0.5 * s_map.w_mean[s][2][bidx];
                        bv[s] += 0.5 * s_map.w_var[s][2][bidx];
                    }
                }
                if channel == 1 {
                    bd[0] += s_map.w_det_y[0][bidx];
                    bd[1] += s_map.w_det_y[1][bidx];
                }
            }
        }
    }

    let basis = if use_ssim2 {
        Some(dct_ssim2_basis())
    } else {
        None
    };
    let small_si = small_strat_idx(raw_strategy);
    let w_di = dim_to_idx(block_width);
    let h_di = dim_to_idx(block_height);
    let ch_g2 = if channel == 0 { 196.0f32 } else { 1.0f32 };
    let det_w_mul = if channel == 1 {
        knobs.trellis_ssim2_det_w
    } else {
        0.0
    };
    let art_w_mul = knobs.trellis_ssim2_art_w;

    let init_dz = if channel == 1 {
        knobs.trellis_init_dz_y
    } else {
        0.52f32
    };

    let mut last_cand_rel: Option<usize> = None;
    for rel in 0..n_ac {
        let pos = order[covered_blocks + rel] as usize;
        let step = weights[pos] * inv_qac;
        let c0 = dct_coeffs[pos];
        let val = c0 / step.max(1e-12);
        sc.vals[rel] = val;

        if use_ssim2 {
            let b = basis.unwrap();
            let mut wq = 0.0f32;
            let mut wd = 0.0f32;
            let mut wa = 0.0f32;
            if let Some(si) = small_si {
                for s in 0..3 {
                    let e_lp = b.small_lp[si][s][pos];
                    let e_hp = b.small_hp[si][s][pos];
                    wq += bm[s] * e_lp + bv[s] * e_hp;
                    wa += ba[s] * e_hp;
                    if s < 2 && det_w_mul > 0.0 {
                        wd += bd[s] * e_hp;
                    }
                }
            } else {
                let fy = pos / block_width;
                let fx = pos % block_width;
                for s in 0..5 {
                    let e_tot = b.e_tot_1d[w_di][s][fx] * b.e_tot_1d[h_di][s][fy];
                    if e_tot <= 0.0 {
                        continue;
                    }
                    let e_lp = b.e_lp_1d[w_di][s][fx] * b.e_lp_1d[h_di][s][fy];
                    let e_hp = (e_tot - e_lp).max(0.0);
                    wq += bm[s] * e_lp + bv[s] * e_hp;
                    wa += ba[s] * e_hp;
                    if s < 2 && det_w_mul > 0.0 {
                        wd += bd[s] * e_hp;
                    }
                }
            }
            wq = (wq * ch_g2).max(1e-12);
            wd *= det_w_mul;
            wa *= art_w_mul * ch_g2;
            sc.c_orig[rel] = c0;
            sc.step_xyb[rel] = step;
            sc.w_quad[rel] = wq;
            sc.w_det[rel] = wd;
            sc.w_art[rel] = wa;
            sc.d_zero[rel] = (wq + wd) * c0 * c0;
        } else {
            let wf = ssim2_freq_weight(channel, pos, block_width, block_height, knobs);
            sc.c_orig[rel] = val;
            sc.step_xyb[rel] = 1.0;
            sc.w_quad[rel] = wf;
            sc.w_det[rel] = 0.0;
            sc.w_art[rel] = 0.0;
            sc.d_zero[rel] = wf * val * val;
        }

        let aval = val.abs();
        if aval >= 0.25 {
            last_cand_rel = Some(rel);
        }
        sc.q_scan[rel] = if aval >= init_dz {
            let mag = (aval + 0.5).floor() as i32;
            if val >= 0.0 { mag.max(1) } else { -mag.max(1) }
        } else {
            0
        };
    }

    let Some(end_rel) = last_cand_rel else {
        return 0;
    };
    let dp_len = end_rel + 1;

    // Precompute suffix zero-distortion sums for O(1) EOB evaluation.
    sc.suffix_d0.resize(dp_len + 1, 0.0);
    sc.suffix_d0[dp_len] = 0.0;
    for rel in (0..dp_len).rev() {
        sc.suffix_d0[rel] = sc.suffix_d0[rel + 1] + sc.d_zero[rel];
    }

    let nzero_ctx = nz_context(pred_nzeros.max(0) as usize, block_ctx, num_ctxs);
    let histo_offset = zd_offset(block_ctx, num_ctxs);

    // Inline exact distortion helper for `(rel, q)`.
    #[inline(always)]
    fn coeff_d(
        rel: usize,
        q: i32,
        channel: usize,
        c_orig: &[f32],
        step_xyb: &[f32],
        w_quad: &[f32],
        w_det: &[f32],
        w_art: &[f32],
    ) -> f32 {
        let c0 = c_orig[rel];
        let dq = if q != 0 {
            adjust_quant_bias(q, channel) * step_xyb[rel]
        } else {
            0.0
        };
        let err = c0 - dq;
        let mut d = w_quad[rel] * err * err;
        let wd = w_det[rel];
        if wd > 0.0 {
            let ac0 = c0.abs();
            let adq = dq.abs();
            if adq < ac0 {
                d += wd * ac0 * (ac0 - adq);
            }
        }
        let wa = w_art[rel];
        if wa > 0.0 {
            let ac0 = c0.abs();
            let adq = dq.abs();
            if adq > ac0 {
                d += wa * adq * (adq - ac0);
            }
        }
        d
    }

    // Exact total RD cost evaluator for any candidate sequence `qs[0..dp_len]`.
    let eval_exact_rd = |qs: &[i32],
                         c_orig: &[f32],
                         step_xyb: &[f32],
                         w_quad: &[f32],
                         w_det: &[f32],
                         w_art: &[f32],
                         d_zero: &[f32]|
     -> (f32, usize, usize) {
        let mut m = 0usize;
        let mut last_r = 0usize;
        for (rel, &q) in qs.iter().enumerate() {
            if q != 0 {
                m += 1;
                last_r = rel;
            }
        }
        if m == 0 {
            let d_tot: f32 = d_zero[..dp_len].iter().sum();
            let r_tot = ans_cost.token_bits(nzero_ctx, 0);
            return (d_tot + lambda * r_tot, 0, 0);
        }
        let mut d_tot = 0.0f32;
        let mut r_tot = ans_cost.token_bits(nzero_ctx, m as u32);
        let mut nz_left = m;
        let mut prev = if nz_left > size / 16 { 0 } else { 1 };
        for rel in 0..=last_r {
            let k = covered_blocks + rel;
            let ctx =
                histo_offset + zero_density_context(nz_left, k, covered_blocks, log2_cb, prev);
            let q = qs[rel];
            if q != 0 {
                d_tot += coeff_d(rel, q, channel, c_orig, step_xyb, w_quad, w_det, w_art);
                r_tot += ans_cost.token_bits(ctx, pack_signed(q));
                prev = 1;
                nz_left -= 1;
            } else {
                d_tot += d_zero[rel];
                r_tot += ans_cost.token_bits(ctx, 0);
                prev = 0;
            }
        }
        for rel in (last_r + 1)..dp_len {
            d_tot += d_zero[rel];
        }
        (d_tot + lambda * r_tot, m, last_r)
    };

    sc.nz_est.resize(dp_len, 1);
    sc.bp_q.resize(dp_len, [0, 0]);
    sc.bp_eob.resize(dp_len, [false, false]);
    sc.q_trial.resize(dp_len, 0);
    sc.q_best.resize(dp_len, 0);

    // Seed `q_best` with all-zero vs initial deadzone quantization.
    let all_zero_j = sc.suffix_d0[0] + lambda * ans_cost.token_bits(nzero_ctx, 0);
    let (init_j, _, _) = eval_exact_rd(
        &sc.q_scan[..dp_len],
        &sc.c_orig,
        &sc.step_xyb,
        &sc.w_quad,
        &sc.w_det,
        &sc.w_art,
        &sc.d_zero,
    );
    let mut best_j = all_zero_j;
    sc.q_best.fill(0);
    if init_j < best_j {
        best_j = init_j;
        sc.q_best.copy_from_slice(&sc.q_scan[..dp_len]);
    }

    // 3 fixed-point iterations of Exact 2-State Backward Viterbi DP over (rel, prev ∈ {0, 1})
    // with simultaneous exact `nz_left = 1` EOB termination.
    for _dp_iter in 0..3 {
        let mut rem = 0usize;
        for rel in (0..dp_len).rev() {
            if sc.q_scan[rel] != 0 {
                rem += 1;
            }
            sc.nz_est[rel] = rem.max(1);
        }
        let total_nz_est = rem.max(1);
        let hdr_slope = (ans_cost.token_bits(nzero_ctx, total_nz_est as u32)
            - ans_cost.token_bits(nzero_ctx, (total_nz_est - 1) as u32))
        .clamp(-2.0, 4.0);

        let mut dp_next = [f32::INFINITY; 2];

        for rel in (0..dp_len).rev() {
            let k = covered_blocks + rel;
            let nz_cur = sc.nz_est[rel];
            let val = sc.vals[rel];
            let aval = val.abs();
            let d0 = sc.d_zero[rel];
            let suf_d0 = sc.suffix_d0[rel + 1];

            // Build candidate nonzero levels once per scan position.
            let mut cands = [0i32; 4];
            let mut cand_d = [0.0f32; 4];
            let mut cand_u = [0u32; 4];
            let n_cands = if aval >= 0.25 {
                let sign = if val >= 0.0 { 1 } else { -1 };
                let a_fl = aval.floor() as i32;
                let n = if a_fl == 0 {
                    cands[0] = sign;
                    if use_ssim2 && channel == 1 && aval > 0.65 {
                        cands[1] = sign * 2;
                        2
                    } else {
                        1
                    }
                } else {
                    cands[0] = sign * a_fl;
                    cands[1] = sign * (a_fl + 1);
                    let mut n = 2;
                    if a_fl >= 2 {
                        cands[n] = sign * (a_fl - 1);
                        n += 1;
                    }
                    if use_ssim2 && channel == 1 && a_fl <= 8 {
                        cands[n] = sign * (a_fl + 2);
                        n += 1;
                    }
                    n
                };
                for ci in 0..n {
                    cand_d[ci] = coeff_d(
                        rel,
                        cands[ci],
                        channel,
                        &sc.c_orig,
                        &sc.step_xyb,
                        &sc.w_quad,
                        &sc.w_det,
                        &sc.w_art,
                    );
                    cand_u[ci] = pack_signed(cands[ci]);
                }
                n
            } else {
                0
            };

            let mut dp_cur = [f32::INFINITY; 2];
            for prev in 0..2usize {
                let ctx_cont =
                    histo_offset + zero_density_context(nz_cur, k, covered_blocks, log2_cb, prev);
                let mut best_cost = f32::INFINITY;
                let mut best_q = 0i32;
                let mut best_eob = false;

                // Option 1: emit 0 and continue alive (if suffix is reachable).
                if dp_next[0].is_finite() {
                    let j0 = d0 + lambda * ans_cost.token_bits(ctx_cont, 0) + dp_next[0];
                    if j0 < best_cost {
                        best_cost = j0;
                        best_q = 0;
                        best_eob = false;
                    }
                }

                if n_cands > 0 {
                    let ctx_eob =
                        histo_offset + zero_density_context(1, k, covered_blocks, log2_cb, prev);
                    let cont_ok = dp_next[1].is_finite();
                    for ci in 0..n_cands {
                        let dc = cand_d[ci];
                        let u = cand_u[ci];
                        // Option 2: emit nonzero and continue alive.
                        if cont_ok {
                            let jc = dc
                                + lambda * (ans_cost.token_bits(ctx_cont, u) + hdr_slope)
                                + dp_next[1];
                            if jc < best_cost {
                                best_cost = jc;
                                best_q = cands[ci];
                                best_eob = false;
                            }
                        }
                        // Option 3: emit nonzero as exact EOB (nz_left == 1!).
                        let je =
                            dc + lambda * (ans_cost.token_bits(ctx_eob, u) + hdr_slope) + suf_d0;
                        if je < best_cost {
                            best_cost = je;
                            best_q = cands[ci];
                            best_eob = true;
                        }
                    }
                }

                dp_cur[prev] = best_cost;
                sc.bp_q[rel][prev] = best_q;
                sc.bp_eob[rel][prev] = best_eob;
            }
            dp_next = dp_cur;
        }

        // Backtrack from BOTH initial `prev0` states (0 and 1) and evaluate exact RD cost!
        let mut changed = false;
        let mut iter_best_j = f32::INFINITY;
        let mut iter_best_prev = 0usize;
        for prev0 in 0..2usize {
            if !dp_next[prev0].is_finite() {
                continue;
            }
            sc.q_trial.fill(0);
            let mut p = prev0;
            for rel in 0..dp_len {
                let q = sc.bp_q[rel][p];
                let eob = sc.bp_eob[rel][p];
                sc.q_trial[rel] = q;
                if eob {
                    break;
                }
                p = if q != 0 { 1 } else { 0 };
            }
            let (j_exact, _, _) = eval_exact_rd(
                &sc.q_trial,
                &sc.c_orig,
                &sc.step_xyb,
                &sc.w_quad,
                &sc.w_det,
                &sc.w_art,
                &sc.d_zero,
            );
            if j_exact < iter_best_j {
                iter_best_j = j_exact;
                iter_best_prev = prev0;
            }
            if j_exact < best_j {
                best_j = j_exact;
                sc.q_best.copy_from_slice(&sc.q_trial);
            }
        }

        // Advance fixed-point trajectory `q_scan` to the best traced path of this iter.
        if iter_best_j.is_finite() {
            let mut p = iter_best_prev;
            for rel in 0..dp_len {
                let q = sc.bp_q[rel][p];
                let eob = sc.bp_eob[rel][p];
                if sc.q_scan[rel] != q {
                    changed = true;
                }
                sc.q_scan[rel] = q;
                if eob {
                    for z in (rel + 1)..dp_len {
                        if sc.q_scan[z] != 0 {
                            changed = true;
                            sc.q_scan[z] = 0;
                        }
                    }
                    break;
                }
                p = if q != 0 { 1 } else { 0 };
            }
        }
        if !changed {
            break;
        }
    }

    // Final exact-header backward EOB polish on `q_best`.
    let (_, mut total_nz, mut last_nz_rel) = eval_exact_rd(
        &sc.q_best,
        &sc.c_orig,
        &sc.step_xyb,
        &sc.w_quad,
        &sc.w_det,
        &sc.w_art,
        &sc.d_zero,
    );
    if total_nz > 0 {
        let eob_end = last_nz_rel + 1;
        sc.nz_pos.clear();
        sc.tok_bits.resize(eob_end, 0.0);
        sc.zero_bits.resize(eob_end, 0.0);
        let mut nz_left = total_nz;
        let mut prev = if nz_left > size / 16 { 0 } else { 1 };
        for rel in 0..eob_end {
            let k = covered_blocks + rel;
            let ctx =
                histo_offset + zero_density_context(nz_left, k, covered_blocks, log2_cb, prev);
            let q = sc.q_best[rel];
            if q != 0 {
                sc.tok_bits[rel] = ans_cost.token_bits(ctx, pack_signed(q));
                sc.nz_pos.push(rel);
                prev = 1;
                nz_left -= 1;
            } else {
                sc.zero_bits[rel] = ans_cost.token_bits(ctx, 0);
                prev = 0;
            }
        }
        let m = sc.nz_pos.len();
        let base_hdr = ans_cost.token_bits(nzero_ctx, m as u32);
        let mut cum_dd = 0.0f32;
        let mut cum_bits = 0.0f32;
        let mut best_gain = 0.0f32;
        let mut best_keep = m;
        for j in (0..m).rev() {
            let rel_j = sc.nz_pos[j];
            let d_keep = coeff_d(
                rel_j,
                sc.q_best[rel_j],
                channel,
                &sc.c_orig,
                &sc.step_xyb,
                &sc.w_quad,
                &sc.w_det,
                &sc.w_art,
            );
            cum_dd += sc.d_zero[rel_j] - d_keep;
            cum_bits += sc.tok_bits[rel_j];
            let prev_end = if j == 0 { 0 } else { sc.nz_pos[j - 1] + 1 };
            for z_rel in prev_end..rel_j {
                cum_bits += sc.zero_bits[z_rel];
            }
            let new_hdr = ans_cost.token_bits(nzero_ctx, j as u32);
            let gain = lambda * (cum_bits + (base_hdr - new_hdr)) - cum_dd;
            if gain > best_gain {
                best_gain = gain;
                best_keep = j;
            }
        }
        if best_keep < m {
            for &rel_drop in &sc.nz_pos[best_keep..m] {
                sc.q_best[rel_drop] = 0;
            }
            total_nz = best_keep;
            last_nz_rel = if best_keep > 0 {
                sc.nz_pos[best_keep - 1]
            } else {
                0
            };
        }
    }

    // Weapon 19A: Exact closed-form SSIM variance-preserving contrast restoration on Y.
    // Exact SSIM minimizer over amplitude α of (v1 + α²v2 - 2α·cov)/(v1 + α²v2 + C2) is:
    //   α* = (-C2 + sqrt(C2² + 4·cov²·(v1 + C2) / v2)) / (2·cov)
    // Automatically preserves flat blocks (v1 << C2 => α* ≈ 1) while restoring lost
    // contrast/variance in quantized textured blocks (v1 >> C2 => α* -> sqrt(v1/v2)).
    let psy_cb_scale = if knobs.psy_var_max_cb == 0 {
        1.0 / (covered_blocks as f64).sqrt()
    } else if covered_blocks <= knobs.psy_var_max_cb {
        1.0
    } else {
        0.0
    };
    if channel == 1
        && total_nz > 0
        && !use_ssim2
        && knobs.psy_var_strength > 0.0
        && psy_cb_scale > 0.0
    {
        let basis = dct_ssim2_basis();
        let mut v1 = 0.0f64;
        let mut v2 = 0.0f64;
        let mut cov = 0.0f64;
        for rel in 0..n_ac {
            let pos = order[covered_blocks + rel] as usize;
            let mut e0 = if let Some(si) = small_si {
                (basis.small_lp[si][0][pos] + basis.small_hp[si][0][pos]) as f64
            } else {
                let fy = pos / block_width;
                let fx = pos % block_width;
                (basis.e_tot_1d[w_di][0][fx] * basis.e_tot_1d[h_di][0][fy]) as f64
            };
            if knobs.psy_var_s2_w > 0.0 {
                let e2 = if let Some(si) = small_si {
                    (basis.small_lp[si][2][pos] + basis.small_hp[si][2][pos]) as f64
                } else {
                    let fy = pos / block_width;
                    let fx = pos % block_width;
                    (basis.e_tot_1d[w_di][2][fx] * basis.e_tot_1d[h_di][2][fy]) as f64
                };
                e0 += knobs.psy_var_s2_w as f64 * e2;
            }
            if e0 <= 0.0 {
                continue;
            }
            let c0 = dct_coeffs[pos] as f64;
            let q = if rel <= last_nz_rel {
                sc.q_best[rel]
            } else {
                0
            };
            let dq = if q != 0 {
                (adjust_quant_bias(q, 1) * weights[pos] * inv_qac) as f64
            } else {
                0.0
            };
            v1 += e0 * c0 * c0;
            v2 += e0 * dq * dq;
            cov += e0 * c0 * dq;
        }
        if v1 > 1e-9 && v2 > 1e-9 && cov > 1e-9 && v2 < v1 {
            let c2 = super::ssim2_rdo::K_C2 as f64;
            let disc = (c2 * c2 + 4.0 * cov * cov * (v1 + c2) / v2).sqrt();
            let alpha_star = ((-c2 + disc) / (2.0 * cov)).max(1.0);
            let alpha = (1.0 + knobs.psy_var_strength as f64 * psy_cb_scale * (alpha_star - 1.0))
                .clamp(1.0, knobs.psy_var_max_boost as f64) as f32;
            if alpha > 1.01 {
                if knobs.psy_var_mode == 0 {
                    // Mode 0: Nonzero-only exact-ANS contrast restoration (zero new nonzeros,
                    // zero EOB/context shift; upgrades |q| -> |q|+1 when contrast beats ANS bits).
                    let mut nz_left = total_nz;
                    let mut prev = if nz_left > size / 16 { 0 } else { 1 };
                    for rel in 0..=last_nz_rel {
                        let k = covered_blocks + rel;
                        let q = sc.q_best[rel];
                        if q != 0 {
                            let skip_lf = if knobs.psy_var_skip_lf {
                                let pos = order[k] as usize;
                                let fy = pos / block_width;
                                let fx = pos % block_width;
                                (fx + fy) <= 2 * covered_x.max(covered_y)
                            } else {
                                false
                            };
                            if !skip_lf {
                                let ctx = histo_offset
                                    + zero_density_context(
                                        nz_left,
                                        k,
                                        covered_blocks,
                                        log2_cb,
                                        prev,
                                    );
                                let q_up = if q > 0 { q + 1 } else { q - 1 };
                                let target = sc.vals[rel] * alpha;
                                let wf = sc.w_quad[rel];
                                let d_cur = wf * (target - adjust_quant_bias(q, 1)).powi(2);
                                let d_up = wf * (target - adjust_quant_bias(q_up, 1)).powi(2);
                                if d_up < d_cur {
                                    let dr = ans_cost.token_bits(ctx, pack_signed(q_up))
                                        - ans_cost.token_bits(ctx, pack_signed(q));
                                    if d_up + lambda * dr < d_cur {
                                        sc.q_best[rel] = q_up;
                                    }
                                }
                            }
                            prev = 1;
                            nz_left -= 1;
                        } else {
                            prev = 0;
                        }
                    }
                } else {
                    // Mode 1: Exact-ANS contrast-boosted coordinate upgrade on surviving nonzeros
                    // + allow waking sub-threshold `|alpha * val| >= 0.72` positions inside EOB!
                    let mut nz_left = total_nz;
                    let mut prev = if nz_left > size / 16 { 0 } else { 1 };
                    for rel in 0..=last_nz_rel {
                        let k = covered_blocks + rel;
                        let q = sc.q_best[rel];
                        let ctx = histo_offset
                            + zero_density_context(nz_left, k, covered_blocks, log2_cb, prev);
                        let target = sc.vals[rel] * alpha;
                        let wf = sc.w_quad[rel];
                        if q != 0 {
                            let q_up = if q > 0 { q + 1 } else { q - 1 };
                            let d_cur = wf * (target - adjust_quant_bias(q, 1)).powi(2);
                            let d_up = wf * (target - adjust_quant_bias(q_up, 1)).powi(2);
                            if d_up < d_cur {
                                let dr = ans_cost.token_bits(ctx, pack_signed(q_up))
                                    - ans_cost.token_bits(ctx, pack_signed(q));
                                if d_up + lambda * dr < d_cur {
                                    sc.q_best[rel] = q_up;
                                }
                            }
                            prev = 1;
                            nz_left -= 1;
                        } else {
                            if target.abs() >= 0.72 {
                                let q_new = if target >= 0.0 { 1 } else { -1 };
                                let d_zero = wf * target * target;
                                let d_new = wf * (target - adjust_quant_bias(q_new, 1)).powi(2);
                                let dr = ans_cost.token_bits(ctx, pack_signed(q_new))
                                    - ans_cost.token_bits(ctx, 0)
                                    + (ans_cost.token_bits(nzero_ctx, (total_nz + 1) as u32)
                                        - ans_cost.token_bits(nzero_ctx, total_nz as u32));
                                if d_new + lambda * dr < d_zero {
                                    sc.q_best[rel] = q_new;
                                    total_nz += 1;
                                    prev = 1;
                                    continue;
                                }
                            }
                            prev = 0;
                        }
                    }
                }
            }
        }
    }

    if total_nz > 0 {
        for rel in 0..=last_nz_rel {
            let q = sc.q_best[rel];
            if q != 0 {
                let pos = order[covered_blocks + rel] as usize;
                flat[pos] = q;
            }
        }
    }
    total_nz as u16
}

/// Unified-lambda Multi-Scale Parseval SSIM + Contrast-Compensating Exact-ANS AC Trellis.
///
/// Minimizes exact block-level multi-scale SSIMULACRA2 distortion + exact fractional ANS bit cost:
/// `area_frac * [W_L * D_L/(E1_L+E2_L+C2) + W_H * D_H/(E1_H+E2_H+C2) + W_det * max(0, sqrt(E1_H+C2)-sqrt(E2_H+C2))] + lambda_wsum_per_bit * R_ANS`
/// in O(1) per candidate coefficient level using Parseval's identity on JXL's orthonormal-scaled DCT.
#[allow(clippy::too_many_arguments)]
fn trellis_optimize_channel_parseval_ssim(
    dct_coeffs: &[f32],
    weights: &[f32],
    qac_qm: f32,
    channel: usize,
    raw_strategy: u8,
    block_width: usize,
    block_height: usize,
    order: &[u32],
    block_ctx: usize,
    num_ctxs: usize,
    pred_nzeros: i32,
    ans_cost: &AnsCostTable,
    lambda_wsum_per_bit: f32,
    area_frac: f32,
    knobs: &Ssim2TuneKnobs,
    flat: &mut [i32],
    sc: &mut TrellisBlockScratch,
) -> u16 {
    const K_C2: f32 = 0.0009;
    let (cx_o, cy_o, covered_blocks, log2_cb, _) = ac_strategy_info(raw_strategy);
    let size = (cx_o * cy_o * DCT_BLOCK_SIZE).min(order.len());
    for v in flat[..size].iter_mut() {
        *v = 0;
    }
    if size <= covered_blocks {
        return 0;
    }

    let n_ac = size - covered_blocks;
    sc.vals.resize(n_ac, 0.0);
    sc.q_scan.resize(n_ac, 0);
    sc.c_orig.resize(n_ac, 0.0);
    sc.step_xyb.resize(n_ac, 0.0);
    sc.p_low.resize(n_ac, 0.0);
    sc.p_hi.resize(n_ac, 0.0);

    // Channel scale into positive-XYB (`X` is *14.0 -> variance *196.0) and SSIM2 band weights.
    let (sc_ch, w_l, w_h, w_det): (f32, f32, f32, f32) = match channel {
        1 => (1.0, 280.0, 15.0, 18.0 * knobs.trellis_parseval_det_w),
        0 => (14.0, 26.0, 1.5, 0.0),
        _ => (1.0, 36.0, 0.05, 0.0),
    };
    let inv_qac = 1.0 / qac_qm.max(1e-12);
    let inv_bw = 0.5 / block_width as f32;
    let inv_bh = 0.5 / block_height as f32;

    let mut total_nz = 0usize;
    let mut last_nz_rel = 0usize;
    let mut e1_l = 0.0f32;
    let mut e1_h = 0.0f32;
    let mut e2_l = 0.0f32;
    let mut e2_h = 0.0f32;
    let mut d_l = 0.0f32;
    let mut d_h = 0.0f32;

    for rel in 0..n_ac {
        let pos = order[covered_blocks + rel] as usize;
        let step = weights[pos] * inv_qac;
        let c0 = dct_coeffs[pos];
        let val = c0 / step.max(1e-12);
        let fy_i = pos / block_width;
        let fx_i = pos % block_width;
        let fx = fx_i as f32 * inv_bw;
        let fy = fy_i as f32 * inv_bh;
        let f2 = fx * fx + fy * fy;

        // Exact analytic scale passbands: s0 (1x), s1 (2x), s2 (4x), s3 (8x).
        let h0 = 1.0 - (-44.413 * f2).exp();
        let b1 = (1.0 - 4.0 * fx * fx).max(0.0) * (1.0 - 4.0 * fy * fy).max(0.0);
        let h1 = b1 * (1.0 - (-177.65 * f2).exp());
        let b2 = (1.0 - 16.0 * fx * fx).max(0.0) * (1.0 - 16.0 * fy * fy).max(0.0);
        let h2 = b2 * (1.0 - (-710.61 * f2).exp());
        let b3 = (1.0 - 64.0 * fx * fx).max(0.0) * (1.0 - 64.0 * fy * fy).max(0.0);
        let h3 = b3 * (1.0 - (-2842.4 * f2).exp());

        let (pl, ph) = match channel {
            1 => ((h2 + 0.8 * h3).min(1.0), (0.65 * h0 + 0.35 * h1).min(1.0)),
            0 => ((h2 + h3).min(1.0), h1),
            _ => (h3, h2),
        };
        let cs = c0 * sc_ch;
        let ss = step * sc_ch;

        sc.vals[rel] = val;
        sc.c_orig[rel] = cs;
        sc.step_xyb[rel] = ss;
        sc.p_low[rel] = pl;
        sc.p_hi[rel] = ph;

        e1_l += pl * cs * cs;
        e1_h += ph * cs * cs;

        let aval = val.abs();
        let q = if aval >= 0.42 {
            let mag = (aval + 0.5).floor() as i32;
            if val >= 0.0 { mag.max(1) } else { -mag.max(1) }
        } else {
            0
        };
        sc.q_scan[rel] = q;
        let c_hat = if q != 0 {
            total_nz += 1;
            last_nz_rel = rel;
            adjust_quant_bias(q, channel) * ss
        } else {
            0.0
        };
        let err = cs - c_hat;
        e2_l += pl * c_hat * c_hat;
        e2_h += ph * c_hat * c_hat;
        d_l += pl * err * err;
        d_h += ph * err * err;
    }

    if total_nz == 0 {
        return 0;
    }

    let nzero_ctx = nz_context(pred_nzeros.max(0) as usize, block_ctx, num_ctxs);
    let histo_offset = zd_offset(block_ctx, num_ctxs);
    let inv_area_scale = area_frac;
    let s1_h = (e1_h + K_C2).sqrt();

    let eval_dist = |dl: f32, e2l: f32, dh: f32, e2h: f32| -> f32 {
        let mut j = 0.0f32;
        if w_l > 0.0 {
            j += w_l * dl / (e1_l + e2l.max(0.0) + K_C2);
        }
        if w_h > 0.0 {
            j += w_h * dh / (e1_h + e2h.max(0.0) + K_C2);
        }
        if w_det > 0.0 {
            let s2_h = (e2h.max(0.0) + K_C2).sqrt();
            if s1_h > s2_h {
                j += w_det * (s1_h - s2_h);
            }
        }
        inv_area_scale * j
    };

    // Exact backward EOB helper using true Parseval SSIM + exact ANS bits.
    let run_eob = |q_scan: &mut [i32],
                   total_nz: &mut usize,
                   last_nz_rel: &mut usize,
                   e2_l: &mut f32,
                   e2_h: &mut f32,
                   d_l: &mut f32,
                   d_h: &mut f32,
                   nz_pos: &mut Vec<usize>,
                   tok_bits: &mut Vec<f32>,
                   zero_bits: &mut Vec<f32>,
                   c_orig: &[f32],
                   step_xyb: &[f32],
                   p_low: &[f32],
                   p_hi: &[f32]| {
        if *total_nz == 0 {
            return;
        }
        let end_rel = *last_nz_rel + 1;
        nz_pos.clear();
        tok_bits.resize(end_rel, 0.0);
        zero_bits.resize(end_rel, 0.0);

        let mut nz_left = *total_nz;
        let mut prev = if nz_left > size / 16 { 0 } else { 1 };
        for rel in 0..end_rel {
            let k = covered_blocks + rel;
            let ctx =
                histo_offset + zero_density_context(nz_left, k, covered_blocks, log2_cb, prev);
            let q = q_scan[rel];
            if q != 0 {
                tok_bits[rel] = ans_cost.token_bits(ctx, pack_signed(q));
                nz_pos.push(rel);
                prev = 1;
                nz_left -= 1;
            } else {
                zero_bits[rel] = ans_cost.token_bits(ctx, 0);
                prev = 0;
            }
        }
        let m = nz_pos.len();
        if m == 0 {
            *total_nz = 0;
            return;
        }
        let base_hdr = ans_cost.token_bits(nzero_ctx, m as u32);
        let base_dist = eval_dist(*d_l, *e2_l, *d_h, *e2_h);

        let mut cur_e2_l = *e2_l;
        let mut cur_e2_h = *e2_h;
        let mut cur_d_l = *d_l;
        let mut cur_d_h = *d_h;
        let mut cum_saved_bits = 0.0f32;
        let mut best_gain = 0.0f32;
        let mut best_keep = m;
        let mut best_state = (*e2_l, *e2_h, *d_l, *d_h);

        for j in (0..m).rev() {
            let rel_j = nz_pos[j];
            let cs = c_orig[rel_j];
            let ch = adjust_quant_bias(q_scan[rel_j], channel) * step_xyb[rel_j];
            let pl = p_low[rel_j];
            let ph = p_hi[rel_j];
            let old_err2 = (cs - ch) * (cs - ch);
            let zero_err2 = cs * cs;
            cur_e2_l -= pl * ch * ch;
            cur_e2_h -= ph * ch * ch;
            cur_d_l += pl * (zero_err2 - old_err2);
            cur_d_h += ph * (zero_err2 - old_err2);

            cum_saved_bits += tok_bits[rel_j];
            let prev_end = if j == 0 { 0 } else { nz_pos[j - 1] + 1 };
            for z_rel in prev_end..rel_j {
                cum_saved_bits += zero_bits[z_rel];
            }
            let new_hdr = ans_cost.token_bits(nzero_ctx, j as u32);
            let saved_bits = cum_saved_bits + (base_hdr - new_hdr);
            let new_dist = eval_dist(cur_d_l, cur_e2_l, cur_d_h, cur_e2_h);
            let gain = lambda_wsum_per_bit * saved_bits - (new_dist - base_dist);
            if gain > best_gain {
                best_gain = gain;
                best_keep = j;
                best_state = (cur_e2_l, cur_e2_h, cur_d_l, cur_d_h);
            }
        }

        if best_keep < m {
            for &rel_drop in &nz_pos[best_keep..m] {
                q_scan[rel_drop] = 0;
            }
            *total_nz = best_keep;
            *last_nz_rel = if best_keep > 0 {
                nz_pos[best_keep - 1]
            } else {
                0
            };
            *e2_l = best_state.0.max(0.0);
            *e2_h = best_state.1.max(0.0);
            *d_l = best_state.2.max(0.0);
            *d_h = best_state.3.max(0.0);
        }
    };

    for _sweep in 0..2 {
        run_eob(
            &mut sc.q_scan,
            &mut total_nz,
            &mut last_nz_rel,
            &mut e2_l,
            &mut e2_h,
            &mut d_l,
            &mut d_h,
            &mut sc.nz_pos,
            &mut sc.tok_bits,
            &mut sc.zero_bits,
            &sc.c_orig,
            &sc.step_xyb,
            &sc.p_low,
            &sc.p_hi,
        );
        if total_nz == 0 {
            return 0;
        }

        let mut nz_left = total_nz;
        let mut prev = if nz_left > size / 16 { 0 } else { 1 };
        let end_rel = last_nz_rel;
        for rel in 0..=end_rel {
            if nz_left == 0 {
                break;
            }
            let k = covered_blocks + rel;
            let ctx =
                histo_offset + zero_density_context(nz_left, k, covered_blocks, log2_cb, prev);
            let val = sc.vals[rel];
            let aval = val.abs();
            let q_cur = sc.q_scan[rel];
            if aval < 0.28 && q_cur == 0 {
                prev = 0;
                continue;
            }

            let cs = sc.c_orig[rel];
            let ss = sc.step_xyb[rel];
            let pl = sc.p_low[rel];
            let ph = sc.p_hi[rel];
            let ch_cur = if q_cur != 0 {
                adjust_quant_bias(q_cur, channel) * ss
            } else {
                0.0
            };
            let err_cur2 = (cs - ch_cur) * (cs - ch_cur);
            // Remove current coeff's contribution so any candidate q is evaluated in O(1).
            let base_e2_l = (e2_l - pl * ch_cur * ch_cur).max(0.0);
            let base_e2_h = (e2_h - ph * ch_cur * ch_cur).max(0.0);
            let base_d_l = (d_l - pl * err_cur2).max(0.0);
            let base_d_h = (d_h - ph * err_cur2).max(0.0);

            let sign = if val >= 0.0 { 1 } else { -1 };
            let a_fl = aval.floor() as i32;
            let mut cands = [0i32; 4];
            let n_cands = if a_fl == 0 {
                cands[0] = sign;
                if channel == 1 && aval > 0.72 {
                    cands[1] = sign * 2;
                    2
                } else {
                    1
                }
            } else {
                cands[0] = sign * a_fl;
                cands[1] = sign * (a_fl + 1);
                let mut n = 2;
                if a_fl >= 2 {
                    cands[n] = sign * (a_fl - 1);
                    n += 1;
                }
                if channel == 1 && a_fl <= 8 {
                    cands[n] = sign * (a_fl + 2);
                    n += 1;
                }
                n
            };

            let mut best_q_nz = cands[0];
            let mut best_j_nz = f32::INFINITY;
            let mut best_dist_nz = 0.0f32;
            let mut best_r_nz = 0.0f32;
            let mut best_ch_nz = 0.0f32;

            for &qc in &cands[..n_cands] {
                let ch_c = adjust_quant_bias(qc, channel) * ss;
                let ec2 = (cs - ch_c) * (cs - ch_c);
                let dist_c = eval_dist(
                    base_d_l + pl * ec2,
                    base_e2_l + pl * ch_c * ch_c,
                    base_d_h + ph * ec2,
                    base_e2_h + ph * ch_c * ch_c,
                );
                let r_c = ans_cost.token_bits(ctx, pack_signed(qc));
                let j_c = dist_c + lambda_wsum_per_bit * r_c;
                if j_c < best_j_nz {
                    best_j_nz = j_c;
                    best_q_nz = qc;
                    best_dist_nz = dist_c;
                    best_r_nz = r_c;
                    best_ch_nz = ch_c;
                }
            }

            let dist_zero = eval_dist(
                base_d_l + pl * cs * cs,
                base_e2_l,
                base_d_h + ph * cs * cs,
                base_e2_h,
            );

            if q_cur != 0 {
                if rel < end_rel {
                    let r_zero_self = ans_cost.token_bits(ctx, 0);
                    let r_hdr_delta = ans_cost.token_bits(nzero_ctx, (total_nz - 1) as u32)
                        - ans_cost.token_bits(nzero_ctx, total_nz as u32);
                    let r_next_delta = if nz_left > 1 {
                        let next_u = pack_signed(sc.q_scan[rel + 1]);
                        let ctx_p1 = histo_offset
                            + zero_density_context(nz_left - 1, k + 1, covered_blocks, log2_cb, 1);
                        let ctx_p0 = histo_offset
                            + zero_density_context(nz_left - 1, k + 1, covered_blocks, log2_cb, 0);
                        ans_cost.token_bits(ctx_p0, next_u) - ans_cost.token_bits(ctx_p1, next_u)
                    } else {
                        0.0
                    };
                    let delta_d = dist_zero - best_dist_nz;
                    let delta_r = (r_zero_self - best_r_nz) + r_hdr_delta + r_next_delta;
                    if delta_d + lambda_wsum_per_bit * delta_r < 0.0 {
                        sc.q_scan[rel] = 0;
                        e2_l = base_e2_l;
                        e2_h = base_e2_h;
                        d_l = base_d_l + pl * cs * cs;
                        d_h = base_d_h + ph * cs * cs;
                        total_nz -= 1;
                        nz_left -= 1;
                        prev = 0;
                        continue;
                    }
                }
                sc.q_scan[rel] = best_q_nz;
                let ec2 = (cs - best_ch_nz) * (cs - best_ch_nz);
                e2_l = base_e2_l + pl * best_ch_nz * best_ch_nz;
                e2_h = base_e2_h + ph * best_ch_nz * best_ch_nz;
                d_l = base_d_l + pl * ec2;
                d_h = base_d_h + ph * ec2;
                nz_left -= 1;
                prev = 1;
            } else {
                if aval >= 0.35 && rel < end_rel {
                    let r_zero_self = ans_cost.token_bits(ctx, 0);
                    let r_hdr_delta = ans_cost.token_bits(nzero_ctx, (total_nz + 1) as u32)
                        - ans_cost.token_bits(nzero_ctx, total_nz as u32);
                    let next_u = pack_signed(sc.q_scan[rel + 1]);
                    let ctx_p0 = histo_offset
                        + zero_density_context(nz_left, k + 1, covered_blocks, log2_cb, 0);
                    let ctx_p1 = histo_offset
                        + zero_density_context(nz_left, k + 1, covered_blocks, log2_cb, 1);
                    let r_next_delta =
                        ans_cost.token_bits(ctx_p1, next_u) - ans_cost.token_bits(ctx_p0, next_u);
                    let delta_d = best_dist_nz - dist_zero;
                    let delta_r = (best_r_nz - r_zero_self) + r_hdr_delta + r_next_delta;
                    if delta_d + lambda_wsum_per_bit * delta_r < 0.0 {
                        sc.q_scan[rel] = best_q_nz;
                        let ec2 = (cs - best_ch_nz) * (cs - best_ch_nz);
                        e2_l = base_e2_l + pl * best_ch_nz * best_ch_nz;
                        e2_h = base_e2_h + ph * best_ch_nz * best_ch_nz;
                        d_l = base_d_l + pl * ec2;
                        d_h = base_d_h + ph * ec2;
                        total_nz += 1;
                        prev = 1;
                        continue;
                    }
                }
                prev = 0;
            }
        }
    }

    run_eob(
        &mut sc.q_scan,
        &mut total_nz,
        &mut last_nz_rel,
        &mut e2_l,
        &mut e2_h,
        &mut d_l,
        &mut d_h,
        &mut sc.nz_pos,
        &mut sc.tok_bits,
        &mut sc.zero_bits,
        &sc.c_orig,
        &sc.step_xyb,
        &sc.p_low,
        &sc.p_hi,
    );

    if total_nz > 0 {
        for rel in 0..=last_nz_rel {
            let q = sc.q_scan[rel];
            if q != 0 {
                let pos = order[covered_blocks + rel] as usize;
                flat[pos] = q;
            }
        }
    }
    total_nz as u16
}

/// Exact-ANS-priced SSIM2-weighted trellis quantization for one channel of one
/// transform block. Writes optimal quantized AC levels into `flat[..size]`
/// (leaving LLF positions untouched) and returns the exact AC `nzeros` count.
#[allow(clippy::too_many_arguments)]
fn trellis_optimize_channel(
    dct_coeffs: &[f32],
    weights: &[f32],
    qac_qm: f32,
    channel: usize,
    raw_strategy: u8,
    block_width: usize,
    block_height: usize,
    order: &[u32],
    block_ctx: usize,
    num_ctxs: usize,
    pred_nzeros: i32,
    ans_cost: &AnsCostTable,
    lambda: f32,
    knobs: &Ssim2TuneKnobs,
    flat: &mut [i32],
    sc: &mut TrellisBlockScratch,
) -> u16 {
    let (cx_o, cy_o, covered_blocks, log2_cb, _) = ac_strategy_info(raw_strategy);
    let size = (cx_o * cy_o * DCT_BLOCK_SIZE).min(order.len());
    let y_shrink_pen = knobs.trellis_y_shrink_pen;

    // The optional input levels use this same flat transform raster.
    if !sc.has_seed {
        flat[..size].fill(0);
    }
    if size <= covered_blocks {
        return 0;
    }

    let n_ac = size - covered_blocks;
    sc.vals.clear();
    sc.w_freq.clear();
    sc.d_zero.clear();
    sc.q_scan.clear();
    sc.vals.resize(n_ac, 0.0);
    sc.w_freq.resize(n_ac, 0.0);
    sc.d_zero.resize(n_ac, 0.0);
    sc.q_scan.resize(n_ac, 0);

    let init_dz = if channel == 1 {
        knobs.trellis_init_dz_y
    } else {
        0.52f32
    };

    let mut total_nz = 0usize;
    let mut last_nz_rel = 0usize;
    for rel in 0..n_ac {
        let pos = order[covered_blocks + rel] as usize;
        let val = dct_coeffs[pos] * (qac_qm / weights[pos]);
        let wf = ssim2_freq_weight(channel, pos, block_width, block_height, knobs);
        sc.vals[rel] = val;
        sc.w_freq[rel] = wf;
        sc.d_zero[rel] = coeff_distortion(val, 0, channel, wf, y_shrink_pen);

        let aval = val.abs();
        let q = if sc.has_seed {
            flat[pos]
        } else if aval >= init_dz {
            let mag = (aval + 0.5).floor() as i32;
            if val >= 0.0 { mag.max(1) } else { -mag.max(1) }
        } else {
            0
        };
        if q != 0 {
            sc.q_scan[rel] = q;
            total_nz += 1;
            last_nz_rel = rel;
        }
    }
    if sc.has_seed {
        if sc.preserve_llf {
            for &pos in &order[covered_blocks..size] {
                flat[pos as usize] = 0;
            }
        } else {
            flat[..size].fill(0);
        }
    }

    let nzero_ctx = nz_context(pred_nzeros.max(0) as usize, block_ctx, num_ctxs);
    let histo_offset = zd_offset(block_ctx, num_ctxs);

    if let Some(counted) = sc.counted.as_mut() {
        let active = if sc.has_seed {
            // The accepted group owns the end of block and all levels beyond
            // the bounded search prefix.
            (total_nz != 0).then_some(last_nz_rel)
        } else {
            sc.vals
                .iter()
                .zip(&sc.q_scan)
                .rposition(|(&v, &q)| q != 0 || v.abs() >= 0.25)
        };
        let Some(last_active) = active else {
            return 0;
        };
        let seed = &mut sc.q_scan[..=last_active];
        counted.solve(
            seed,
            |rel| {
                let val = sc.vals[rel];
                if val.abs() < 0.25 && seed[rel] == 0 {
                    return [(0, 0.0); 3];
                }
                let magnitudes = match val.abs().floor() as i32 {
                    0 => [1, 0, 0],
                    1 => [1, 2, 0],
                    n => [n, n.saturating_add(1), n - 1],
                };
                let sign = if val < 0.0 { -1 } else { 1 };
                let mut levels = magnitudes.map(|mag| sign * mag);
                let original = seed[rel];
                if original != 0 && !levels.contains(&original) {
                    // Re-roundtripped Y can shift the chroma residual across
                    // brackets. Keep the input level as a legal choice.
                    let replace = levels
                        .iter()
                        .position(|&q| q == 0)
                        .unwrap_or(levels.len() - 1);
                    levels[replace] = original;
                }
                levels.map(|q| {
                    let d = coeff_distortion(val, q, channel, sc.w_freq[rel], y_shrink_pen);
                    (q, d - sc.d_zero[rel])
                })
            },
            |rel, count| {
                histo_offset
                    + zero_density_context(count, covered_blocks + rel, covered_blocks, log2_cb, 0)
            },
            |ctx, symbol| {
                [
                    ans_cost.token_bits(ctx, symbol),
                    ans_cost.token_bits(ctx + 1, symbol),
                ]
            },
            lambda,
        );
        let count = counted.apply(seed, size / 16, |count| {
            lambda * ans_cost.token_bits(nzero_ctx, count as u32)
        });
        for (&q, &pos) in seed.iter().zip(&order[covered_blocks..size]) {
            flat[pos as usize] = q;
        }
        return count as u16;
    }
    if total_nz == 0 {
        return 0;
    }

    // Helper closure: exact backward EOB truncation using real ANS bit costs.
    let run_eob = |q_scan: &mut [i32],
                   total_nz: &mut usize,
                   last_nz_rel: &mut usize,
                   nz_pos: &mut Vec<usize>,
                   tok_bits: &mut Vec<f32>,
                   zero_bits: &mut Vec<f32>,
                   vals: &[f32],
                   w_freq: &[f32],
                   d_zero: &[f32]| {
        if *total_nz == 0 {
            return;
        }
        let end_rel = *last_nz_rel + 1;
        nz_pos.clear();
        tok_bits.resize(end_rel, 0.0);
        zero_bits.resize(end_rel, 0.0);

        let mut nz_left = *total_nz;
        let mut prev = if nz_left > size / 16 { 0 } else { 1 };
        for rel in 0..end_rel {
            let k = covered_blocks + rel;
            let ctx =
                histo_offset + zero_density_context(nz_left, k, covered_blocks, log2_cb, prev);
            let q = q_scan[rel];
            if q != 0 {
                tok_bits[rel] = ans_cost.token_bits(ctx, pack_signed(q));
                nz_pos.push(rel);
                prev = 1;
                nz_left -= 1;
            } else {
                zero_bits[rel] = ans_cost.token_bits(ctx, 0);
                prev = 0;
            }
        }

        let m = nz_pos.len();
        if m == 0 {
            *total_nz = 0;
            return;
        }
        let base_hdr = ans_cost.token_bits(nzero_ctx, m as u32);
        let mut cum_delta_d = 0.0f32;
        let mut cum_saved_tok_bits = 0.0f32;
        let mut best_gain = 0.0f32;
        let mut best_keep = m;

        for j in (0..m).rev() {
            let rel_j = nz_pos[j];
            let d_keep = coeff_distortion(
                vals[rel_j],
                q_scan[rel_j],
                channel,
                w_freq[rel_j],
                y_shrink_pen,
            );
            cum_delta_d += d_zero[rel_j] - d_keep;
            cum_saved_tok_bits += tok_bits[rel_j];
            let prev_end = if j == 0 { 0 } else { nz_pos[j - 1] + 1 };
            for z_rel in prev_end..rel_j {
                cum_saved_tok_bits += zero_bits[z_rel];
            }
            let new_hdr = ans_cost.token_bits(nzero_ctx, j as u32);
            let total_saved_bits = cum_saved_tok_bits + (base_hdr - new_hdr);
            let gain = lambda * total_saved_bits - cum_delta_d;
            if gain > best_gain {
                best_gain = gain;
                best_keep = j;
            }
        }

        if best_keep < m {
            for &rel_drop in &nz_pos[best_keep..m] {
                q_scan[rel_drop] = 0;
            }
            *total_nz = best_keep;
            *last_nz_rel = if best_keep > 0 {
                nz_pos[best_keep - 1]
            } else {
                0
            };
        }
    };

    // 2 fast coordinated exact-ANS sweeps (EOB + per-coeff level & interior zeroing).
    for sweep in 0..2 {
        run_eob(
            &mut sc.q_scan,
            &mut total_nz,
            &mut last_nz_rel,
            &mut sc.nz_pos,
            &mut sc.tok_bits,
            &mut sc.zero_bits,
            &sc.vals,
            &sc.w_freq,
            &sc.d_zero,
        );
        if total_nz == 0 {
            return 0;
        }

        // Optional Y-channel contrast compensation on sweep 1: when EOB/zeroing dropped
        // AC energy below original (sigma2 < sigma1), gently lift target `val` for surviving
        // nonzero coeffs toward c / SSIM_block to preserve SSIM & cut Y_s0_L4_det!
        let contrast_mul = if sweep == 1 && channel == 1 && knobs.trellis_contrast_boost > 0.0 {
            let mut e1 = 0.0f32;
            let mut e2 = 0.0f32;
            let inv_qac = 1.0 / qac_qm.max(1e-12);
            for rel in 0..n_ac {
                let pos = order[covered_blocks + rel] as usize;
                let c0 = dct_coeffs[pos];
                e1 += c0 * c0;
                let q = sc.q_scan[rel];
                if q != 0 {
                    let ch = adjust_quant_bias(q, channel) * weights[pos] * inv_qac;
                    e2 += ch * ch;
                }
            }
            if e1 > 1e-6 && e2 > 1e-8 && e2 < e1 {
                (1.0 + knobs.trellis_contrast_boost * ((e1 / e2).sqrt() - 1.0)).clamp(1.0, 1.32)
            } else {
                1.0
            }
        } else {
            1.0
        };

        // Forward pass with live exact (nz_left, prev) tracking:
        // 1) Exact nonzero magnitude optimization (q_lo / q_hi / q_lo-1)
        // 2) Exact interior zero/wake flip pricing (self + nzeros hdr + next-token prev)
        let mut nz_left = total_nz;
        let mut prev = if nz_left > size / 16 { 0 } else { 1 };
        let end_rel = last_nz_rel;
        for rel in 0..=end_rel {
            if nz_left == 0 {
                break;
            }
            let k = covered_blocks + rel;
            let ctx =
                histo_offset + zero_density_context(nz_left, k, covered_blocks, log2_cb, prev);
            let val = sc.vals[rel] * contrast_mul;
            let aval = val.abs();
            let wf = sc.w_freq[rel];
            let q_cur = sc.q_scan[rel];

            if aval < 0.25 {
                // Always stays 0.
                prev = 0;
                continue;
            }

            let sign = if val >= 0.0 { 1 } else { -1 };
            let a_fl = aval.floor() as i32;
            let mut cands = [0i32; 3];
            let n_cands = if a_fl == 0 {
                cands[0] = sign;
                1
            } else {
                cands[0] = sign * a_fl;
                cands[1] = sign * (a_fl + 1);
                if a_fl >= 2 {
                    cands[2] = sign * (a_fl - 1);
                    3
                } else {
                    2
                }
            };

            // Pick best nonzero candidate at this exact context.
            let mut best_q_nz = cands[0];
            let mut best_j_nz = f32::INFINITY;
            let mut best_d_nz = 0.0f32;
            let mut best_r_nz = 0.0f32;
            for &qc in &cands[..n_cands] {
                let dq = coeff_distortion(val, qc, channel, wf, y_shrink_pen);
                let rq = ans_cost.token_bits(ctx, pack_signed(qc));
                let jq = dq + lambda * rq;
                if jq < best_j_nz {
                    best_j_nz = jq;
                    best_q_nz = qc;
                    best_d_nz = dq;
                    best_r_nz = rq;
                }
            }

            if q_cur != 0 {
                if rel < end_rel {
                    // Compare best nonzero vs interior zero (including nzeros hdr + next prev flip).
                    let r_zero_self = ans_cost.token_bits(ctx, 0);
                    let r_hdr_delta = ans_cost.token_bits(nzero_ctx, (total_nz - 1) as u32)
                        - ans_cost.token_bits(nzero_ctx, total_nz as u32);
                    let r_next_delta = if nz_left > 1 {
                        let next_u = pack_signed(sc.q_scan[rel + 1]);
                        let ctx_p1 = histo_offset
                            + zero_density_context(nz_left - 1, k + 1, covered_blocks, log2_cb, 1);
                        let ctx_p0 = histo_offset
                            + zero_density_context(nz_left - 1, k + 1, covered_blocks, log2_cb, 0);
                        ans_cost.token_bits(ctx_p0, next_u) - ans_cost.token_bits(ctx_p1, next_u)
                    } else {
                        0.0
                    };
                    let delta_d = sc.d_zero[rel] - best_d_nz;
                    let delta_r = (r_zero_self - best_r_nz) + r_hdr_delta + r_next_delta;
                    if delta_d + lambda * delta_r < 0.0 {
                        sc.q_scan[rel] = 0;
                        total_nz -= 1;
                        nz_left -= 1;
                        prev = 0;
                        continue;
                    }
                }
                sc.q_scan[rel] = best_q_nz;
                nz_left -= 1;
                prev = 1;
            } else {
                // Currently interior zero: check if waking up best_q_nz improves D + lambda*R
                // (crucial for recovering s2 Y contrast lost by deadzone!).
                if aval >= 0.35 && rel < end_rel {
                    let r_zero_self = ans_cost.token_bits(ctx, 0);
                    let r_hdr_delta = ans_cost.token_bits(nzero_ctx, (total_nz + 1) as u32)
                        - ans_cost.token_bits(nzero_ctx, total_nz as u32);
                    let next_u = pack_signed(sc.q_scan[rel + 1]);
                    let ctx_p0 = histo_offset
                        + zero_density_context(nz_left, k + 1, covered_blocks, log2_cb, 0);
                    let ctx_p1 = histo_offset
                        + zero_density_context(nz_left, k + 1, covered_blocks, log2_cb, 1);
                    let r_next_delta =
                        ans_cost.token_bits(ctx_p1, next_u) - ans_cost.token_bits(ctx_p0, next_u);
                    let delta_d = best_d_nz - sc.d_zero[rel];
                    let delta_r = (best_r_nz - r_zero_self) + r_hdr_delta + r_next_delta;
                    if delta_d + lambda * delta_r < 0.0 {
                        sc.q_scan[rel] = best_q_nz;
                        total_nz += 1;
                        prev = 1;
                        continue;
                    }
                }
                prev = 0;
            }
        }
    }

    // Final exact EOB sweep.
    run_eob(
        &mut sc.q_scan,
        &mut total_nz,
        &mut last_nz_rel,
        &mut sc.nz_pos,
        &mut sc.tok_bits,
        &mut sc.zero_bits,
        &sc.vals,
        &sc.w_freq,
        &sc.d_zero,
    );

    if total_nz > 0 {
        for rel in 0..=last_nz_rel {
            let q = sc.q_scan[rel];
            if q != 0 {
                let pos = order[covered_blocks + rel] as usize;
                flat[pos] = q;
            }
        }
    }
    total_nz as u16
}

impl VarDctEncoder {
    /// Two-pass exact-ANS-histogram frequency-weighted AC Trellis RDOQ for `LossyTuning::Ssim2`.
    ///
    /// Runs after Pass-1 `transform_and_quantize` produces initial `TransformOutput`.
    /// Leaves `quant_dc` and `float_dc` intact, updates `quant_ac`, `nzeros`, and `raw_nzeros`
    /// in-place with 100% exact post-trellis Y CfL consistency.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::vardct) fn optimize_ac_trellis_two_pass(
        &self,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &[u8],
        quant_field_float: Option<&[f32]>,
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        transform_out: &mut TransformOutput,
        block_d_prime: &[f32],
        global_lambda: f64,
        block_sens: Option<&Ssim2BlockSens>,
        knobs: &Ssim2TuneKnobs,
        initial_luma_bands: Option<&luma_band::Plan>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        if knobs.trellis_lambda <= 0.0 && !knobs.trellis_ssim2_exact {
            return Ok(());
        }
        let mut local_knobs = *knobs;
        if params.distance >= local_knobs.chroma_trim_min_d {
            local_knobs.trellis_x_hf_w = local_knobs.trellis_x_hf_w.min(0.45);
            local_knobs.trellis_b_lf_w = local_knobs.trellis_b_lf_w.min(0.75);
            local_knobs.trellis_b_hf_w = local_knobs.trellis_b_hf_w.min(0.20);
        }
        let knobs = &local_knobs;
        if (knobs.trellis_ssim2_exact && block_sens.is_some()) || knobs.psy_var_strength > 0.0 {
            // Warm up basis table once on main thread before parallel worker fan-out.
            let _ = dct_ssim2_basis();
        }
        crate::error::check_stop(stop)?;
        let xsize_groups = div_ceil(xsize_blocks, GROUP_DIM_IN_BLOCKS);
        let ysize_groups = div_ceil(ysize_blocks, GROUP_DIM_IN_BLOCKS);
        let num_groups = xsize_groups * ysize_groups;

        let block_ctx_map = if knobs.bcm_15_ctx {
            super::ac_context::BlockCtxMap::libjxl_default()
        } else {
            let bcm_dist = if knobs.bcm_no_dist_scale {
                1.0
            } else {
                params.distance
            };
            super::ac_context::compute_block_ctx_map(
                quant_field,
                ac_strategy,
                bcm_dist,
                xsize_blocks,
                ysize_blocks,
                self.resolved_improvements.block_ctx_map_15_cluster,
                self.profile.bcm_qf_zero_based,
            )
        };
        let ans_passes = knobs.trellis_ans_passes.max(1);
        for _ans_pass in 0..ans_passes {
            crate::error::check_stop(stop)?;
            let (custom_orders, used_orders) = if xsize_blocks >= 5 || ysize_blocks >= 5 {
                let zc = count_zero_coefficients(
                    &transform_out.quant_ac,
                    ac_strategy,
                    xsize_blocks,
                    ysize_blocks,
                    false,
                )?;
                let (orders, used) =
                    compute_custom_orders_with_tuning(&zc, false, false, false, true, Some(0.40));
                if used != 0 {
                    (Some(orders), used)
                } else {
                    (None, 0u32)
                }
            } else {
                (None, 0u32)
            };

            let group_tokens: Vec<Vec<Token>> = crate::parallel::parallel_map(num_groups, |g| {
                let gx = g % xsize_groups;
                let gy = g / xsize_groups;
                let start_bx = gx * GROUP_DIM_IN_BLOCKS;
                let start_by = gy * GROUP_DIM_IN_BLOCKS;
                let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
                let end_by = (start_by + GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
                let mut toks = Vec::with_capacity((end_bx - start_bx) * (end_by - start_by) * 8);
                let mut full_block = vec![0i32; 16384];

                for by in start_by..end_by {
                    for bx in start_bx..end_bx {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let covered_x = ac_strategy.covered_blocks_x(bx, by);
                        let covered_y = ac_strategy.covered_blocks_y(bx, by);
                        let covered_blocks = covered_x * covered_y;
                        let size = covered_blocks * DCT_BLOCK_SIZE;
                        let raw_strategy = ac_strategy.raw_strategy(bx, by);
                        let strategy_code = ac_strategy.strategy_code(bx, by);
                        let qf_val = quant_field[by * xsize_blocks + bx] as u32;

                        for &c in &[1usize, 0, 2] {
                            let custom_ord = custom_orders
                                .as_deref()
                                .and_then(|o| get_custom_order(o, used_orders, strategy_code, c));
                            let block_ctx = block_ctx_map.block_context(c, strategy_code, qf_val);
                            let fb: &[i32] = if covered_blocks == 1 {
                                &transform_out.quant_ac[c][by][bx]
                            } else {
                                let (cx, cy) = if covered_y > covered_x {
                                    (covered_y, covered_x)
                                } else {
                                    (covered_x, covered_y)
                                };
                                let transpose = covered_y > covered_x;
                                let stride = cx * BLOCK_DIM;
                                for coef_slot_y in 0..cy {
                                    for pos_y in 0..BLOCK_DIM {
                                        let y = coef_slot_y * BLOCK_DIM + pos_y;
                                        for coef_slot_x in 0..cx {
                                            let (pr, pc) = if transpose {
                                                (coef_slot_x, coef_slot_y)
                                            } else {
                                                (coef_slot_y, coef_slot_x)
                                            };
                                            let cell = &transform_out.quant_ac[c][by + pr][bx + pc];
                                            for pos_x in 0..BLOCK_DIM {
                                                let x = coef_slot_x * BLOCK_DIM + pos_x;
                                                full_block[y * stride + x] =
                                                    cell[pos_y * BLOCK_DIM + pos_x];
                                            }
                                        }
                                    }
                                }
                                &full_block[..size]
                            };

                            let nz = transform_out.raw_nzeros[c][by][bx];
                            let local_bx = bx - start_bx;
                            let row_top = if by > start_by {
                                Some(&transform_out.nzeros[c][by - 1][start_bx..end_bx])
                            } else {
                                None
                            };
                            let row_cur = &transform_out.nzeros[c][by][start_bx..end_bx];
                            let predicted_nz =
                                predict_from_top_and_left(row_top, row_cur, local_bx, 0);
                            collect_ac_coefficients_into(
                                &mut toks,
                                fb,
                                raw_strategy,
                                nz,
                                predicted_nz,
                                block_ctx,
                                block_ctx_map.num_ctxs,
                                custom_ord,
                            );
                        }
                    }
                }
                toks
            });

            let group_slices: Vec<&[Token]> = group_tokens.iter().map(|v| v.as_slice()).collect();
            let ans_code = build_entropy_code_ans_from_token_groups_with_strategy(
                &group_slices,
                block_ctx_map.num_ac_contexts(),
                None,
                AnsBuildOptions {
                    enhanced_clustering: self.profile.enhanced_clustering_vardct,
                    optimize_uint_configs: self.profile.optimize_uint_configs_vardct,
                    total_pixel_hint: None,
                    ans_strategy: self.profile.ans_histogram_strategy_vardct,
                    libjxl_params: false,
                },
            );
            let ans_cost = AnsCostTable::from_ans(&ans_code);
            drop(group_tokens);

            self.run_trellis_pass_with_ans_cost(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                params,
                quant_field,
                quant_field_float,
                cfl_map,
                ac_strategy,
                transform_out,
                block_d_prime,
                global_lambda,
                block_sens,
                &block_ctx_map,
                custom_orders.as_deref(),
                used_orders,
                &ans_cost,
                knobs,
                initial_luma_bands,
                0,
            );
        } // end for _ans_pass

        #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
        if let Some(bands) = initial_luma_bands
            && std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT_TRACE").as_deref()
                == Some("1".as_ref())
        {
            let checked = bands.verify(ac_strategy, &transform_out.quant_ac[1])?;
            eprintln!("layout_luma_band trellis_checked_owners={checked}");
        }
        Ok(())
    }

    /// Run a single parallel exact-ANS trellis pass using a precomputed `AnsCostTable`
    /// and `BlockCtxMap` (shared by `optimize_ac_trellis_two_pass` and `frame_opt_with_trellis`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_trellis_pass_with_ans_cost(
        &self,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        params: &DistanceParams,
        quant_field: &[u8],
        quant_field_float: Option<&[f32]>,
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        transform_out: &mut TransformOutput,
        block_d_prime: &[f32],
        global_lambda: f64,
        block_sens: Option<&Ssim2BlockSens>,
        block_ctx_map: &super::ac_context::BlockCtxMap,
        custom_orders: Option<&[Vec<Vec<u32>>]>,
        used_orders: u32,
        ans_cost: &AnsCostTable,
        knobs: &Ssim2TuneKnobs,
        initial_luma_bands: Option<&luma_band::Plan>,
        initial_nonzeros: i32,
    ) {
        if (knobs.trellis_ssim2_exact && block_sens.is_some()) || knobs.psy_var_strength > 0.0 {
            let _ = dct_ssim2_basis();
        }
        let num_blocks = xsize_blocks * ysize_blocks;
        let use_d_prime = knobs.trellis_d_prime_pow != 0.0 && block_d_prime.len() == num_blocks;
        let mean_d_prime = if use_d_prime {
            let s: f64 = block_d_prime.iter().map(|&v| v as f64).sum();
            (s / num_blocks.max(1) as f64).max(1e-12) as f32
        } else {
            1.0
        };
        let xsize_groups = div_ceil(xsize_blocks, GROUP_DIM_IN_BLOCKS);
        let ysize_groups = div_ceil(ysize_blocks, GROUP_DIM_IN_BLOCKS);
        let num_groups = xsize_groups * ysize_groups;

        let trellis = AcTrellis {
            channels: [xyb_x, xyb_y, xyb_b],
            padded_width,
            blocks: (xsize_blocks, ysize_blocks),
            params,
            cfl_map,
            ac_strategy,
            block_ctx_map,
            custom_orders,
            used_orders,
            ans_cost,
            knobs,
            quant_field_float,
            block_d_prime,
            mean_d_prime: use_d_prime.then_some(mean_d_prime),
            global_lambda,
            block_sens,
            source_dct: self.source_dct(),
            initial_nzeros: [initial_nonzeros; 3],
            initial_luma_bands,
            block_salience: self.block_salience.as_ref(),
        };
        let group_results = crate::parallel::parallel_map(num_groups, |g| {
            let rect = GroupRect::at(g, xsize_groups, trellis.blocks);
            trellis.quantize(rect, |bx, by| quant_field[by * xsize_blocks + bx], None)
        });
        for mut group in group_results {
            group.swap_into(transform_out);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct GroupRect {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) w: usize,
    pub(super) h: usize,
}

impl GroupRect {
    pub(super) fn at(group: usize, columns: usize, (width, height): (usize, usize)) -> Self {
        let x = (group % columns) * GROUP_DIM_IN_BLOCKS;
        let y = (group / columns) * GROUP_DIM_IN_BLOCKS;
        Self {
            x,
            y,
            w: (width - x).min(GROUP_DIM_IN_BLOCKS),
            h: (height - y).min(GROUP_DIM_IN_BLOCKS),
        }
    }
}

pub(super) struct GroupTrellisOut {
    pub(super) rect: GroupRect,
    pub(super) quant_ac: [Vec<[i32; DCT_BLOCK_SIZE]>; 3],
    pub(super) nzeros: [Vec<u8>; 3],
    pub(super) raw_nzeros: [Vec<u16>; 3],
}

impl GroupTrellisOut {
    #[cfg_attr(
        not(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        )),
        allow(dead_code)
    )]
    pub(super) fn copy_from_frame(rect: GroupRect, source: &TransformOutput) -> Self {
        let GroupRect { x, y, w, h } = rect;
        Self {
            rect,
            quant_ac: core::array::from_fn(|c| {
                source.quant_ac[c][y..y + h]
                    .iter()
                    .flat_map(|row| row[x..x + w].iter().copied())
                    .collect()
            }),
            nzeros: core::array::from_fn(|c| {
                source.nzeros[c][y..y + h]
                    .iter()
                    .flat_map(|row| row[x..x + w].iter().copied())
                    .collect()
            }),
            raw_nzeros: core::array::from_fn(|c| {
                source.raw_nzeros[c][y..y + h]
                    .iter()
                    .flat_map(|row| row[x..x + w].iter().copied())
                    .collect()
            }),
        }
    }

    /// Read a transform using the same block raster as the group writer.
    fn read_block(
        &self,
        channel: usize,
        (x, y): (usize, usize),
        width: usize,
        transpose_slots: bool,
        flat: &mut [i32],
    ) {
        let tiles = &self.quant_ac[channel];
        gather_coefficients(width, transpose_slots, flat, |dx, dy| {
            &tiles[(y + dy) * self.rect.w + x + dx]
        });
    }

    /// Swap the represented group with the frame. A second swap rolls back
    /// the edit with the original coefficients and both zero-count grids.
    pub(super) fn swap_into(&mut self, transform: &mut TransformOutput) {
        let GroupRect { x, y, w, h } = self.rect;
        for c in 0..3 {
            for row in 0..h {
                let local = row * w..(row + 1) * w;
                let frame = x..x + w;
                transform.quant_ac[c][y + row][frame.clone()]
                    .swap_with_slice(&mut self.quant_ac[c][local.clone()]);
                transform.nzeros[c][y + row][frame.clone()]
                    .swap_with_slice(&mut self.nzeros[c][local.clone()]);
                transform.raw_nzeros[c][y + row][frame]
                    .swap_with_slice(&mut self.raw_nzeros[c][local]);
            }
        }
    }
}

pub(super) fn gather_coefficients<'a>(
    width: usize,
    transpose_slots: bool,
    flat: &mut [i32],
    mut slot: impl FnMut(usize, usize) -> &'a [i32; DCT_BLOCK_SIZE],
) {
    for (row, line) in flat.chunks_exact_mut(width).enumerate() {
        let slot_y = row / BLOCK_DIM;
        let from = row % BLOCK_DIM * BLOCK_DIM;
        for (slot_x, dst) in line.as_chunks_mut::<BLOCK_DIM>().0.iter_mut().enumerate() {
            let (dx, dy) = if transpose_slots {
                (slot_y, slot_x)
            } else {
                (slot_x, slot_y)
            };
            dst.copy_from_slice(&slot(dx, dy)[from..from + BLOCK_DIM]);
        }
    }
}

/// The shared coefficient quantizer for one independently coded AC group.
/// Its context, order, and rate model stay fixed as a caller offers new QFs.
pub(super) struct AcTrellis<'a> {
    pub(super) channels: [&'a [f32]; 3],
    pub(super) padded_width: usize,
    pub(super) blocks: (usize, usize),
    pub(super) params: &'a DistanceParams,
    pub(super) cfl_map: &'a CflMap,
    pub(super) ac_strategy: &'a AcStrategyMap,
    pub(super) block_ctx_map: &'a super::ac_context::BlockCtxMap,
    pub(super) custom_orders: Option<&'a [Vec<Vec<u32>>]>,
    pub(super) used_orders: u32,
    pub(super) ans_cost: &'a AnsCostTable,
    pub(super) knobs: &'a Ssim2TuneKnobs,
    pub(super) quant_field_float: Option<&'a [f32]>,
    pub(super) block_d_prime: &'a [f32],
    pub(super) mean_d_prime: Option<f32>,
    pub(super) global_lambda: f64,
    pub(super) block_sens: Option<&'a Ssim2BlockSens>,
    pub(super) source_dct: crate::vardct::transform::SourceDct,
    pub(super) initial_nzeros: [i32; 3],
    pub(super) initial_luma_bands: Option<&'a luma_band::Plan>,
    #[allow(dead_code)]
    pub(super) block_salience: Option<&'a crate::api::BlockSalience>,
}

#[cfg(all(
    feature = "std",
    feature = "ssim2-loop",
    feature = "__internal_recon_hook"
))]
pub(super) mod chroma;
#[cfg(feature = "adaptive-rdo")]
pub(super) mod extraslow;
pub(super) mod luma_band;

#[derive(Clone, Copy)]
#[cfg_attr(
    not(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    )),
    allow(dead_code)
)]
pub(super) enum LumaRecode {
    Rate(f32),
    Band(usize),
}

#[derive(Clone, Copy)]
#[cfg_attr(
    not(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    )),
    allow(dead_code)
)]
pub(super) enum CoefficientSearch<'a> {
    Incumbent,
    Counted,
    Refine(&'a GroupTrellisOut),
    /// Requantize an incumbent with a luma constraint and retarget the
    /// chroma residuals against the revised luma.
    Luma {
        seed: &'a GroupTrellisOut,
        recode: LumaRecode,
    },
}

impl AcTrellis<'_> {
    pub(super) fn quantize(
        &self,
        rect: GroupRect,
        quant_at: impl Fn(usize, usize) -> u8,
        cache: Option<&FrameDctCache>,
    ) -> GroupTrellisOut {
        self.quantize_with_search(rect, quant_at, cache, CoefficientSearch::Incumbent)
    }

    pub(super) fn quantize_with_search(
        &self,
        rect: GroupRect,
        quant_at: impl Fn(usize, usize) -> u8,
        cache: Option<&FrameDctCache>,
        search: CoefficientSearch<'_>,
    ) -> GroupTrellisOut {
        self.quantize_region(rect, quant_at, cache, search, None)
    }

    /// Recode a closed region while retaining the surrounding AC group's
    /// causal nonzero counts. Other transforms keep their coefficient levels.
    #[cfg_attr(
        not(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        )),
        allow(dead_code)
    )]
    pub(super) fn quantize_patch(
        &self,
        rect: GroupRect,
        quant_at: impl Fn(usize, usize) -> u8,
        cache: &FrameDctCache,
        nzeros: &[Vec<Vec<u8>>; 3],
        search: CoefficientSearch<'_>,
    ) -> GroupTrellisOut {
        self.quantize_region(rect, quant_at, Some(cache), search, Some(nzeros))
    }

    fn quantize_region(
        &self,
        rect: GroupRect,
        quant_at: impl Fn(usize, usize) -> u8,
        cache: Option<&FrameDctCache>,
        search: CoefficientSearch<'_>,
        surrounding_nzeros: Option<&[Vec<Vec<u8>>; 3]>,
    ) -> GroupTrellisOut {
        let Self {
            channels,
            padded_width,
            blocks: (xsize_blocks, ysize_blocks),
            params,
            cfl_map,
            ac_strategy,
            block_ctx_map,
            custom_orders,
            used_orders,
            ans_cost,
            knobs,
            quant_field_float,
            block_d_prime,
            mean_d_prime,
            global_lambda,
            block_sens,
            source_dct,
            initial_nzeros,
            initial_luma_bands,
            block_salience: _,
        } = *self;
        let num_blocks = xsize_blocks * ysize_blocks;
        let x_qm_mul = super::tuning_policy::qm_scale_mul(params.x_qm_scale);
        let b_qm_mul = super::tuning_policy::qm_scale_mul(params.b_qm_scale);
        let custom_dq = params.custom_dequant.as_deref();
        let GroupRect {
            x: start_bx,
            y: start_by,
            w: gw,
            h: gh,
        } = rect;
        let (end_bx, end_by) = (start_bx + gw, start_by + gh);
        let gn = gw * gh;

        let mut out_qac: [Vec<[i32; DCT_BLOCK_SIZE]>; 3] =
            core::array::from_fn(|_| vec![[0i32; DCT_BLOCK_SIZE]; gn]);
        let mut out_nz: [Vec<u8>; 3] = core::array::from_fn(|_| vec![0u8; gn]);
        let mut out_raw_nz: [Vec<u16>; 3] = core::array::from_fn(|_| vec![0u16; gn]);

        const MAX_BLOCK_SIZE: usize = 16384;
        let mut dct_buf: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0f32; MAX_BLOCK_SIZE]);
        let mut flat_q = vec![0i32; MAX_BLOCK_SIZE];
        let mut sc = TrellisBlockScratch::new();
        let incumbent = matches!(search, CoefficientSearch::Incumbent);
        let (seed, luma_multiplier, luma_support) = match search {
            CoefficientSearch::Refine(seed) => (Some(seed), 1.0, None),
            CoefficientSearch::Luma { seed, recode } => match recode {
                LumaRecode::Rate(multiplier) => (Some(seed), multiplier, None),
                LumaRecode::Band(harmonics) => (Some(seed), 1.0, Some(harmonics)),
            },
            _ => (None, 1.0, None),
        };
        if matches!(
            search,
            CoefficientSearch::Counted | CoefficientSearch::Refine(_)
        ) {
            sc.counted = Some(super::ac_count_trellis::CountTrellis::default());
        }
        sc.has_seed = seed.is_some();
        sc.preserve_llf = matches!(search, CoefficientSearch::Luma { .. });
        let mut nz_flat_tmp = vec![0u8; 16 * gw + 16];

        let predict = |c: usize, x: usize, y: usize, nz: &[u8]| {
            let top = y.checked_sub(1).map(|y| &nz[y * gw..(y + 1) * gw]);
            let row = &nz[y * gw..(y + 1) * gw];
            if let Some(frame) = surrounding_nzeros {
                let (bx, by) = (start_bx + x, start_by + y);
                let top = top
                    .map(|r| r[x])
                    .or_else(|| (by % GROUP_DIM_IN_BLOCKS != 0).then(|| frame[c][by - 1][bx]));
                let left = x
                    .checked_sub(1)
                    .map(|x| row[x])
                    .or_else(|| (bx % GROUP_DIM_IN_BLOCKS != 0).then(|| frame[c][by][bx - 1]));
                match (top, left) {
                    (Some(n), Some(w)) => (i32::from(n) + i32::from(w) + 1) / 2,
                    (Some(n), None) | (None, Some(n)) => i32::from(n),
                    (None, None) => initial_nzeros[c],
                }
            } else {
                predict_from_top_and_left(top, row, x, initial_nzeros[c])
            }
        };

        for by in start_by..end_by {
            let ly = by - start_by;
            for bx in start_bx..end_bx {
                if !ac_strategy.is_first(bx, by) {
                    continue;
                }
                let lx = bx - start_bx;
                let raw_strategy = ac_strategy.raw_strategy(bx, by);
                let strategy_code = ac_strategy.strategy_code(bx, by);
                let covered_x = ac_strategy.covered_blocks_x(bx, by);
                let covered_y = ac_strategy.covered_blocks_y(bx, by);
                let covered_blocks = covered_x * covered_y;
                let size = covered_blocks * DCT_BLOCK_SIZE;
                let (cx, cy) = if covered_y > covered_x {
                    (covered_y, covered_x)
                } else {
                    (covered_x, covered_y)
                };
                let block_width = cx * BLOCK_DIM;
                let block_height = cy * BLOCK_DIM;
                let transpose_slots = covered_y > covered_x;

                let qf_u8 = quant_at(bx, by);
                let qac = params.scale * qf_u8 as f32;
                let inv_qac = 1.0 / qac;
                let tx = bx / TILE_DIM_IN_BLOCKS;
                let ty_cfl = by / TILE_DIM_IN_BLOCKS;
                let x_factor = ytox_ratio(cfl_map.ytox_at(tx, ty_cfl));
                let b_factor = ytob_ratio(cfl_map.ytob_at(tx, ty_cfl));
                let mut blk_lambda = if let Some(mean_d_prime) = mean_d_prime {
                    let mut d_sum = 0.0f32;
                    for sy in 0..covered_y {
                        let row = (by + sy) * xsize_blocks;
                        for sx in 0..covered_x {
                            d_sum += block_d_prime[row + bx + sx];
                        }
                    }
                    let d_avg = d_sum / covered_blocks as f32;
                    let ratio = (d_avg / mean_d_prime).clamp(0.25, 4.0);
                    knobs.trellis_lambda / ratio.powf(knobs.trellis_d_prime_pow)
                } else {
                    knobs.trellis_lambda
                };
                if knobs.trellis_qf_comp_pow > 0.0
                    && let Some(qff) = quant_field_float
                    && qff.len() == num_blocks
                {
                    let mut qf_sum = 0.0f32;
                    for sy in 0..covered_y {
                        let row = (by + sy) * xsize_blocks;
                        for sx in 0..covered_x {
                            qf_sum += qff[row + bx + sx];
                        }
                    }
                    let qf_f = (qf_sum / covered_blocks as f32).max(1e-6);
                    let qf_ratio = (qac / qf_f).clamp(0.65, 1.55);
                    blk_lambda *= qf_ratio.powf(knobs.trellis_qf_comp_pow);
                }

                // 1) Forward DCT on Y, X, B.
                for c in [1usize, 0, 2] {
                    if let Some(cache) = cache {
                        cache.copy_block(c, bx, by, &mut dct_buf[c][..size]);
                    } else {
                        source_dct.apply(
                            channels[c],
                            padded_width,
                            bx,
                            by,
                            raw_strategy,
                            &mut dct_buf[c],
                        );
                    }
                }

                // 2) Optimize Y (c = 1) with exact-ANS SSIM2 trellis.
                {
                    let c = 1usize;
                    let weights = quant_weights_for(custom_dq, raw_strategy as usize, c);
                    let order = custom_orders
                        .and_then(|o| get_custom_order(o, used_orders, strategy_code, c))
                        .unwrap_or_else(|| get_coeff_order(strategy_code));
                    let block_ctx = block_ctx_map.block_context(c, strategy_code, qf_u8 as u32);
                    let pred_nz = predict(c, lx, ly, &out_nz[c]);

                    if let Some(seed) = seed {
                        seed.read_block(
                            c,
                            (lx, ly),
                            block_width,
                            transpose_slots,
                            &mut flat_q[..size],
                        );
                    }
                    let planned_band =
                        initial_luma_bands.and_then(|plan| plan.harmonics_at(bx, by, raw_strategy));
                    if let Some(harmonics) = luma_support.or(planned_band) {
                        luma_band::limit(&mut dct_buf[c], &mut flat_q, (cx, cy), harmonics);
                    }
                    let _nz = if incumbent && (knobs.trellis_viterbi || knobs.trellis_ssim2_exact) {
                        let sens_arg = if knobs.trellis_ssim2_exact {
                            block_sens
                        } else {
                            None
                        };
                        trellis_optimize_channel_viterbi(
                            &dct_buf[c],
                            weights,
                            qac,
                            c,
                            raw_strategy,
                            block_width,
                            block_height,
                            bx,
                            by,
                            covered_x,
                            covered_y,
                            xsize_blocks,
                            order,
                            block_ctx,
                            block_ctx_map.num_ctxs,
                            pred_nz,
                            ans_cost,
                            blk_lambda,
                            global_lambda,
                            sens_arg,
                            knobs,
                            &mut flat_q[..size],
                            &mut sc,
                        )
                    } else if incumbent && knobs.trellis_parseval_ssim && global_lambda > 0.0 {
                        trellis_optimize_channel_parseval_ssim(
                            &dct_buf[c],
                            weights,
                            qac,
                            c,
                            raw_strategy,
                            block_width,
                            block_height,
                            order,
                            block_ctx,
                            block_ctx_map.num_ctxs,
                            pred_nz,
                            ans_cost,
                            (global_lambda as f32) * knobs.trellis_lambda,
                            covered_blocks as f32 / num_blocks.max(1) as f32,
                            knobs,
                            &mut flat_q[..size],
                            &mut sc,
                        )
                    } else {
                        trellis_optimize_channel(
                            &dct_buf[c],
                            weights,
                            qac,
                            c,
                            raw_strategy,
                            block_width,
                            block_height,
                            order,
                            block_ctx,
                            block_ctx_map.num_ctxs,
                            pred_nz,
                            ans_cost,
                            blk_lambda * luma_multiplier,
                            knobs,
                            &mut flat_q[..size],
                            &mut sc,
                        )
                    };

                    if let Some(harmonics) = planned_band {
                        luma_band::zero_outside(&mut flat_q, (cx, cy), harmonics);
                    }
                    scatter_and_count_nz(
                        &flat_q[..size],
                        covered_x,
                        covered_y,
                        cx,
                        cy,
                        block_width,
                        block_height,
                        transpose_slots,
                        lx,
                        ly,
                        gw,
                        &mut out_qac[c],
                        &mut out_nz[c],
                        &mut out_raw_nz[c],
                        &mut nz_flat_tmp,
                    );

                    for y in 0..block_height {
                        let is_llf_row = y < cy;
                        let row_off = y * block_width;
                        for x in 0..block_width {
                            if is_llf_row && x < cx {
                                continue;
                            }
                            let q = flat_q[row_off + x];
                            dct_buf[1][row_off + x] =
                                adjust_quant_bias(q, 1) * weights[row_off + x] * inv_qac;
                        }
                    }
                }

                // 3) CfL subtraction on X and B using post-trellis roundtripped Y.
                {
                    let (dc_x, rest) = dct_buf.split_at_mut(1);
                    let (dc_y, dc_b) = rest.split_at_mut(1);
                    for y in 0..block_height {
                        let x_start = if y < cy { cx } else { 0 };
                        let row_off = y * block_width;
                        let yr = &dc_y[0][row_off..row_off + block_width];
                        let xr = &mut dc_x[0][row_off..row_off + block_width];
                        let br = &mut dc_b[0][row_off..row_off + block_width];
                        for x in x_start..block_width {
                            xr[x] -= x_factor * yr[x];
                            br[x] -= b_factor * yr[x];
                        }
                    }
                }

                // 4) Optimize X (c = 0) and B (c = 2) with exact-ANS SSIM2 trellis.
                for &(c, qm_mul) in &[(0usize, x_qm_mul), (2usize, b_qm_mul)] {
                    let weights = quant_weights_for(custom_dq, raw_strategy as usize, c);
                    let order = custom_orders
                        .and_then(|o| get_custom_order(o, used_orders, strategy_code, c))
                        .unwrap_or_else(|| get_coeff_order(strategy_code));
                    let block_ctx = block_ctx_map.block_context(c, strategy_code, qf_u8 as u32);
                    let pred_nz = predict(c, lx, ly, &out_nz[c]);

                    if let Some(seed) = seed {
                        seed.read_block(
                            c,
                            (lx, ly),
                            block_width,
                            transpose_slots,
                            &mut flat_q[..size],
                        );
                    }
                    let _nz = if incumbent && (knobs.trellis_viterbi || knobs.trellis_ssim2_exact) {
                        let sens_arg = if knobs.trellis_ssim2_exact {
                            block_sens
                        } else {
                            None
                        };
                        trellis_optimize_channel_viterbi(
                            &dct_buf[c],
                            weights,
                            qac * qm_mul,
                            c,
                            raw_strategy,
                            block_width,
                            block_height,
                            bx,
                            by,
                            covered_x,
                            covered_y,
                            xsize_blocks,
                            order,
                            block_ctx,
                            block_ctx_map.num_ctxs,
                            pred_nz,
                            ans_cost,
                            blk_lambda,
                            global_lambda,
                            sens_arg,
                            knobs,
                            &mut flat_q[..size],
                            &mut sc,
                        )
                    } else if incumbent && knobs.trellis_parseval_ssim && global_lambda > 0.0 {
                        trellis_optimize_channel_parseval_ssim(
                            &dct_buf[c],
                            weights,
                            qac * qm_mul,
                            c,
                            raw_strategy,
                            block_width,
                            block_height,
                            order,
                            block_ctx,
                            block_ctx_map.num_ctxs,
                            pred_nz,
                            ans_cost,
                            (global_lambda as f32) * knobs.trellis_lambda,
                            covered_blocks as f32 / num_blocks.max(1) as f32,
                            knobs,
                            &mut flat_q[..size],
                            &mut sc,
                        )
                    } else {
                        trellis_optimize_channel(
                            &dct_buf[c],
                            weights,
                            qac * qm_mul,
                            c,
                            raw_strategy,
                            block_width,
                            block_height,
                            order,
                            block_ctx,
                            block_ctx_map.num_ctxs,
                            pred_nz,
                            ans_cost,
                            blk_lambda,
                            knobs,
                            &mut flat_q[..size],
                            &mut sc,
                        )
                    };

                    scatter_and_count_nz(
                        &flat_q[..size],
                        covered_x,
                        covered_y,
                        cx,
                        cy,
                        block_width,
                        block_height,
                        transpose_slots,
                        lx,
                        ly,
                        gw,
                        &mut out_qac[c],
                        &mut out_nz[c],
                        &mut out_raw_nz[c],
                        &mut nz_flat_tmp,
                    );
                }
            }
        }

        GroupTrellisOut {
            rect,
            quant_ac: out_qac,
            nzeros: out_nz,
            raw_nzeros: out_raw_nz,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scatter_and_count_nz(
    flat: &[i32],
    covered_x: usize,
    covered_y: usize,
    cx: usize,
    cy: usize,
    block_width: usize,
    block_height: usize,
    transpose_slots: bool,
    lx: usize,
    ly: usize,
    gw: usize,
    out_qac: &mut [[i32; DCT_BLOCK_SIZE]],
    out_nz: &mut [u8],
    out_raw_nz: &mut [u16],
    nz_flat_tmp: &mut [u8],
) {
    if covered_x == 1 && covered_y == 1 {
        let idx = ly * gw + lx;
        out_qac[idx].copy_from_slice(&flat[..DCT_BLOCK_SIZE]);
        let nz = num_nonzero_8x8_except_dc(&out_qac[idx], &mut out_nz[idx]);
        out_raw_nz[idx] = nz as u16;
        return;
    }

    for y in 0..block_height {
        let slot_y = y / BLOCK_DIM;
        let pos_y = y % BLOCK_DIM;
        let pos_base = pos_y * BLOCK_DIM;
        for chunk in 0..(block_width / BLOCK_DIM) {
            let x_base = chunk * BLOCK_DIM;
            let src_off = y * block_width + x_base;
            let (pr, pc) = if transpose_slots {
                (chunk, slot_y)
            } else {
                (slot_y, chunk)
            };
            out_qac[(ly + pr) * gw + (lx + pc)][pos_base..pos_base + BLOCK_DIM]
                .copy_from_slice(&flat[src_off..src_off + BLOCK_DIM]);
        }
    }

    let flat_len = (covered_y - 1) * gw + covered_x;
    let nz_slice = &mut nz_flat_tmp[..flat_len];
    let raw_nz = num_nonzero_except_llf(cx, cy, flat, gw, nz_slice, covered_x, covered_y);
    out_raw_nz[ly * gw + lx] = raw_nz;
    for dy in 0..covered_y {
        for dx in 0..covered_x {
            out_nz[(ly + dy) * gw + (lx + dx)] = nz_slice[dy * gw + dx];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "adaptive-rdo")]
    #[test]
    fn adaptive_ac_rate_merges_counts_before_pricing() {
        let prices = AnsCostTable::from_test_small_costs(vec![[0.0; SMALL_VAL_LUT]; 2]);
        let first = [Token::new(0, 0), Token::new(0, 0), Token::new(1, 16)];
        let second = [Token::new(0, 1), Token::new(0, 1), Token::new(1, 16)];
        let mut combined = prices.adaptive_rate(&first);
        combined.merge(&prices.adaptive_rate(&second));
        // Four equiprobable symbols across the two groups and two
        // hybrid-integer payloads of two bits each.
        assert_eq!(combined.bits(), 8.0);
        assert_eq!(
            combined.bits().to_bits(),
            prices
                .adaptive_rate(first.iter().chain(&second))
                .bits()
                .to_bits(),
        );
    }

    #[test]
    fn group_seed_roundtrips_transform_slots() {
        let w = 19;
        let h = 20;
        let (x, y) = (1, 2);
        for (covered_x, covered_y) in [
            (1, 1),
            (2, 1),
            (1, 2),
            (4, 2),
            (2, 4),
            (16, 16),
            (8, 16),
            (16, 8),
        ] {
            let (cx, cy) = (covered_x.max(covered_y), covered_x.min(covered_y));
            let width = cx * BLOCK_DIM;
            let height = cy * BLOCK_DIM;
            let transpose = covered_y > covered_x;
            let input: Vec<i32> = (0..width * height)
                .map(|i| i as i32 - (width * height / 2) as i32)
                .collect();
            let mut group = GroupTrellisOut {
                rect: GroupRect { x: 3, y: 7, w, h },
                quant_ac: core::array::from_fn(|_| vec![[0; DCT_BLOCK_SIZE]; w * h]),
                nzeros: core::array::from_fn(|_| vec![0; w * h]),
                raw_nzeros: core::array::from_fn(|_| vec![0; w * h]),
            };
            scatter_and_count_nz(
                &input,
                covered_x,
                covered_y,
                cx,
                cy,
                width,
                height,
                transpose,
                x,
                y,
                w,
                &mut group.quant_ac[1],
                &mut group.nzeros[1],
                &mut group.raw_nzeros[1],
                &mut vec![0; w * h],
            );
            let mut restored = vec![0; input.len()];
            group.read_block(1, (x, y), width, transpose, &mut restored);
            assert_eq!(restored, input, "{covered_x}×{covered_y}");
            #[cfg(feature = "adaptive-rdo")]
            for (i, &level) in input.iter().enumerate() {
                let (dx, dy, k) = extraslow::slot(width, transpose, i);
                assert_eq!(group.quant_ac[1][(y + dy) * w + x + dx][k], level);
            }
        }
    }

    #[test]
    fn dct_ssim2_basis_parseval_and_phase_locked() {
        let b = dct_ssim2_basis();
        // DC (f=0) has unit energy at s=0..3 for all W=8,16,32,64.
        for di in 0..4 {
            for s in 0..4 {
                assert!(
                    (b.e_tot_1d[di][s][0] - 1.0).abs() < 1e-4,
                    "di={di} s={s} dc_e={}",
                    b.e_tot_1d[di][s][0]
                );
            }
            // LP <= TOT everywhere
            for s in 0..5 {
                for f in 0..(8 << di) {
                    assert!(
                        b.e_lp_1d[di][s][f] <= b.e_tot_1d[di][s][f] + 1e-6,
                        "di={di} s={s} f={f}: lp={} > tot={}",
                        b.e_lp_1d[di][s][f],
                        b.e_tot_1d[di][s][f]
                    );
                }
            }
        }
        // Phase-locked exactness: DCT8 AC (f >= 1) has ZERO 8-pixel mean at s=3 and s=4!
        for f in 1..8 {
            assert!(
                b.e_tot_1d[0][3][f] < 1e-6 && b.e_tot_1d[0][4][f] < 1e-6,
                "DCT8 f={f} leaked into s3/s4: {}, {}",
                b.e_tot_1d[0][3][f],
                b.e_tot_1d[0][4][f]
            );
        }
        // DCT16 f=1 has strong positive 8-pixel sub-block mean at s=3!
        assert!(
            b.e_tot_1d[1][3][1] > 0.5,
            "DCT16 f=1 s3 energy too low: {}",
            b.e_tot_1d[1][3][1]
        );
        // Verify exact 2D impulse energy at s=0 matches e_tot_1d product for DCT8.
        let mut imp = [0.0f32; 64];
        let mut px = [0.0f32; 64];
        for fy in 0..8 {
            for fx in 0..8 {
                imp[fy * 8 + fx] = 1.0;
                apply_idct_for_strategy(RAW_STRATEGY_DCT8, &imp, &mut px, false);
                imp[fy * 8 + fx] = 0.0;
                let mean_sq = px.iter().map(|&v| v * v).sum::<f32>() / 64.0;
                let pred = b.e_tot_1d[0][0][fx] * b.e_tot_1d[0][0][fy];
                assert!(
                    (mean_sq - pred).abs() < 1e-4,
                    "DCT8 ({fx},{fy}) mean_sq={mean_sq} vs pred={pred}"
                );
            }
        }
    }
}
