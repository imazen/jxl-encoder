// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Per-subband quantization, deadzone shaping, closed-loop predictive
//! quantization, and Modular EPF parameter selection.

use super::LossyModularClass;
use crate::error::Result;
use crate::modular::channel::Channel;
use crate::modular::predictor::clamped_gradient;
use crate::modular::quantize::SQUEEZE_XYB_QTABLE;

/// Compute per-subband XYB quantizer and deadzone ratio `(q, dz_ratio)` for Squeeze.
///
/// Monotonic across `distance ∈ [0.05, 25.0]`, adapting deadzone & luma weighting
/// to preserve crisp 1px edges on UI/text/vector content while suppressing noisy
/// high-frequency impulses on natural photography.
///
/// Note: on `Hybrid` images, `q` stays uniform across all PassGroups (preventing
/// multiplier-box shattering of the MA-tree skeleton), while `ui_tile` switches
/// the encoder-side deadzone to `0.58`/`0.54` on UI/text tiles for sharper
/// strokes at zero extra tree/header cost.
pub(super) fn compute_squeeze_xyb_quant_and_dz(
    component: usize,
    hshift: u32,
    vshift: u32,
    distance: f32,
    is_base_channel: bool,
    class: LossyModularClass,
    ui_tile: bool,
) -> (i32, f32) {
    let d = distance.max(0.01);
    let base_quantizer = 0.25 * jxl_simd::fast_powf(d, 1.2);
    let shift = ((hshift + vshift) as usize).saturating_sub(1).min(15);

    let mut q_f = base_quantizer * 4.0 * SQUEEZE_XYB_QTABLE[component.min(2)][shift];
    let scale = match class {
        LossyModularClass::ScreenUiText => [1.34, 1.00, 1.02],
        LossyModularClass::FlatVectorArt => [1.40, 1.02, 1.04],
        // Photo and Hybrid: unified perceptual CSF balance (uniform PassGroup multiplier).
        LossyModularClass::Photo | LossyModularClass::Hybrid => [1.42, 1.04, 1.06],
    };
    q_f *= scale[component.min(2)];

    let q = (q_f as i32).max(1);

    // Subband-adaptive deadzone ratio:
    // - Base (DC) channels and ScreenUiText: exact 0.50 (preserves 1px anti-aliased glyphs).
    // - FlatVectorArt & Hybrid UI tiles: gentle HF deadzone (0.58/0.54) removes rendering/paper
    //   grain without softening crisp vector/text borders.
    // - Natural photography detail bands (shift <= 3): balanced perceptual deadzone
    //   eliminates noisy ±1 impulses while preserving micro-texture across all 6 judges.
    let dz = if is_base_channel || q <= 1 || matches!(class, LossyModularClass::ScreenUiText) {
        0.50
    } else if matches!(class, LossyModularClass::FlatVectorArt) || ui_tile {
        match shift {
            0 => {
                if component == 0 {
                    0.58
                } else {
                    0.62
                }
            }
            1 => 0.54,
            _ => 0.50,
        }
    } else {
        match shift {
            0 => {
                if component == 0 {
                    0.66
                } else {
                    0.70
                }
            }
            1 => {
                if component == 0 {
                    0.62
                } else {
                    0.66
                }
            }
            2 => 0.57,
            3 => 0.53,
            _ => 0.50,
        }
    };
    (q, dz)
}

/// Quantize a Squeeze channel in-place with SIMD deadzone quantization.
pub(super) fn quantize_channel_with_dz(ch: &mut Channel, q: i32, dz_ratio: f32) {
    if q <= 1 {
        return;
    }
    let dz_thresh = ((q as f32 * dz_ratio) as i32).max((q + 1) / 2);
    // Keep non-zero quantization steps centered for unbiased reconstruction:
    // round_add = q / 2 (so |v| >= dz_thresh rounds to nearest multiple of q).
    let round_add = q / 2;
    jxl_simd::quantize_deadzone_i32(ch.data_mut(), q, dz_thresh, round_add);
}

/// Compute extra-channel (e.g. Alpha) quantizer from `alpha_distance` and bit depth.
pub(super) fn compute_extra_quantizer(
    alpha_distance: Option<f32>,
    bit_depth: u32,
    hshift: u32,
    vshift: u32,
) -> i32 {
    let Some(ad) = alpha_distance else {
        return 1;
    };
    if ad <= 0.0 {
        return 1;
    }
    let maxval = if bit_depth >= 32 {
        65535.0
    } else {
        ((1u64 << bit_depth) - 1) as f32
    };
    let bd_scale = maxval / 255.0;
    let shift = ((hshift + vshift) as usize).saturating_sub(1).min(15);
    if hshift == 0 && vshift == 0 {
        // Non-squeezed alpha: direct pixel-domain step
        let q = (ad * 2.5 * bd_scale).round() as i32;
        q.max(1)
    } else {
        // Squeezed alpha: matches libjxl luma squeeze scale
        let q = 0.25 * ad * bd_scale * 0.35 * 1.1 * SQUEEZE_XYB_QTABLE[0][shift];
        (q as i32).max(1)
    }
}

/// Choose EPF parameters `(epf_iters, epf_sigma_for_modular)` for XYB Squeeze frames.
pub(super) fn resolve_modular_epf(
    distance: f32,
    epf_level: i32,
    class: LossyModularClass,
    is_xyb_squeeze: bool,
) -> (u32, f32) {
    if !is_xyb_squeeze {
        return (0, 1.0);
    }
    if epf_level >= 0 {
        let iters = (epf_level as u32).min(3);
        let sigma = (distance * 0.85).clamp(0.25, 16.0);
        return (iters, sigma);
    }
    // Auto EPF on XYB Squeeze photos/hybrids: smooths Haar stair-stepping for zero bits.
    if distance < 1.15
        || matches!(
            class,
            LossyModularClass::ScreenUiText | LossyModularClass::FlatVectorArt
        )
    {
        return (0, 1.0);
    }
    let iters = if matches!(class, LossyModularClass::Hybrid) {
        if distance >= 2.0 { 1 } else { 0 }
    } else if distance >= 3.5 {
        2
    } else {
        1
    };
    let sigma = if matches!(class, LossyModularClass::Hybrid) {
        (distance * 0.45).clamp(0.30, 5.0)
    } else {
        (distance * 0.62).clamp(0.35, 10.0)
    };
    (iters, sigma)
}

/// Compute closed-loop per-channel quantizers `(q_luma, q_co, q_cg)` and deadzone ratio.
pub(super) fn compute_closed_loop_quants(
    distance: f32,
    bit_depth: u32,
    class: LossyModularClass,
) -> (i32, i32, i32, f32) {
    let d = distance.max(0.01);
    let maxval = ((1u64 << bit_depth.min(24)) - 1) as f32;
    let bd_scale = maxval / 255.0;

    // Empirically calibrated mapping from butteraugli distance -> YCoCg step size.
    // Smooth and strictly monotone across d ∈ [0.05, 25.0].
    let luma_scale = match class {
        LossyModularClass::FlatVectorArt => 5.2,
        LossyModularClass::ScreenUiText => 5.6,
        _ => 6.0,
    };
    let raw_y = ((luma_scale * jxl_simd::fast_powf(d, 0.92) * bd_scale).round() as i32).max(1);
    let snap_even = |q: i32| if q <= 2 { q } else { (q + 1) & !1 };
    let q_y = snap_even(raw_y);
    let q_co = snap_even(((q_y as f32 * 1.25).round() as i32).max(q_y));
    let q_cg = snap_even(((q_y as f32 * 1.15).round() as i32).max(q_y));

    // Keep closed-loop deadzone gentle so anti-aliased strokes & gradients stay crisp at d >= 2.
    let dz = if q_y <= 1 { 0.50 } else { 0.53 };
    (q_y, q_co, q_cg, dz)
}

/// Closed-loop deadzone quantization of one channel in-place using `Predictor::Gradient`.
///
/// Guarantees that at every pixel `(x, y)`:
/// - `recon[x, y] = clamped_gradient(N_recon, W_recon, NW_recon) + k * q`
/// - `(recon[x, y] - pred) % q == 0` (exact divisibility for the decoder)
/// - overshoots beyond `[min_v, max_v]` are kept when decoder output clamping
///   yields smaller real error than stepping back by `q` (preserving solid white
///   and black endpoints), and error does not drift across raster scanlines.
pub(super) fn closed_loop_quantize_channel_gradient(
    ch: &mut Channel,
    q: i32,
    dz_ratio: f32,
    min_v: i32,
    max_v: i32,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    if q <= 1 {
        return Ok(());
    }
    let w = ch.width();
    let h = ch.height();
    if w == 0 || h == 0 {
        return Ok(());
    }
    let dz_thresh = ((q as f32 * dz_ratio) as i32).max((q + 1) / 2);
    let half = q / 2;
    let clip_endpoints = min_v == 0;
    let data = ch.data_mut();

    for y in 0..h {
        if y & 0x3F == 0 {
            crate::error::check_stop(stop)?;
        }
        let row_off = y * w;
        let prev_off = y.saturating_sub(1) * w;
        for x in 0..w {
            let orig = data[row_off + x];
            let w_px = if x > 0 {
                data[row_off + x - 1]
            } else if y > 0 {
                data[prev_off]
            } else {
                0
            };
            let n_px = if y > 0 { data[prev_off + x] } else { w_px };
            let nw_px = if x > 0 && y > 0 {
                data[prev_off + x - 1]
            } else {
                w_px
            };
            let pred = clamped_gradient(n_px, w_px, nw_px);
            // For non-negative output-clamped channels (luma/RGB/gray/alpha where
            // `min_v == 0`), preserve exact pure-black (`0`) and pure-white (`max_v`)
            // endpoints across all distances: keeping `rec >= max_v` (or `<= 0`)
            // clips to the exact endpoint on decode and lets subsequent endpoint
            // pixels code as `k = 0` with zero drift.
            let mut rec = if clip_endpoints && orig >= max_v {
                if pred >= max_v {
                    pred
                } else {
                    let k = (max_v - pred + q - 1) / q;
                    pred + k * q
                }
            } else if clip_endpoints && orig <= min_v {
                if pred <= min_v {
                    pred
                } else {
                    let k = (pred - min_v + q - 1) / q;
                    pred - k * q
                }
            } else {
                let err = orig - pred;
                let aerr = err.abs();
                let k = if aerr < dz_thresh {
                    0
                } else if err < 0 {
                    -((aerr + half) / q)
                } else {
                    (aerr + half) / q
                };
                pred + k * q
            };
            // Step back into `[min_v, max_v]` only when the in-range candidate is
            // closer to `orig` than the output-clamped endpoint (`min_v` / `max_v`).
            if rec < min_v {
                let steps = (min_v - rec + q - 1) / q;
                let cand = rec + steps * q;
                if cand <= max_v && (orig - cand).abs() < (orig - min_v).abs() {
                    rec = cand;
                }
            } else if rec > max_v {
                let steps = (rec - max_v + q - 1) / q;
                let cand = rec - steps * q;
                if cand >= min_v && (orig - cand).abs() < (max_v - orig).abs() {
                    rec = cand;
                }
            }
            data[row_off + x] = rec;
        }
    }
    Ok(())
}
