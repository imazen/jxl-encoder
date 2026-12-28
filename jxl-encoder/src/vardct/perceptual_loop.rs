// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Perceptual-metric quantization loop for iterative quality refinement.
//!
//! Iteratively refines per-block quant_field by measuring perceptual distance
//! between the original and reconstructed image. The metric is pluggable via
//! the [`super::perceptual_backend::PerceptualBackend`] trait — the default
//! backend is butteraugli (CPU `compare_linear_planar_into`), GPU backends
//! are opt-in (`gpu-butteraugli`, `cvvdp-loop`).
//!
//! Matches libjxl's FindBestQuantization (enc_adaptive_quantization.cc:929-1115):
//! - Works in float quant field domain (values ~0.3-1.5), NOT integer (1-255)
//! - Recomputes global_scale each iteration via SetQuantField (median/MAD)
//! - Returns final DistanceParams for use in CfL pass 2 and encoding
//!
//! ## File renaming history
//!
//! Was named `butteraugli_loop.rs` until cvvdp-fork Phase 4 (2026-05-24,
//! see `docs/archive/RFC_CVVDP_PHASE4_BRIEF.md`). The historical function names
//! (`run_buttloop`, `BUTTLOOP_*` constants) are preserved — they're
//! load-bearing in W44-* commit messages and in-source comments. A
//! backward-compat alias `crate::vardct::butteraugli_loop = perceptual_loop`
//! lives in `vardct/mod.rs` so the 30+ in-crate `use` sites keep working.

use core::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use super::ac_strategy::AcStrategyMap;
use super::adaptive_quant::quantize_quant_field;
use super::chroma_from_luma::CflMap;
use super::common::*;
use super::encoder::VarDctEncoder;
use super::frame::DistanceParams;
use crate::debug_rect;
use crate::error::Result;

#[cfg(feature = "butteraugli-loop")]
const K_BUTTERAUGLI_ACCEPT_FACTOR: f64 = 1.05;

/// Pick a nearby terminal `quant_dc` when discrete DC lattice phase-aliasing
/// drives over-target Butteraugli blocks.
///
/// Evaluates exact DC dequantization error in perceptual XYB units
/// (`inv_dc_quant`-scaled) over peak-error blocks (`tile_dist >= 0.80 * max`),
/// weighted by `(tile_dist / max)^4`. This is scale-invariant in `k_tile_norm`,
/// allocates zero memory, and returns `Some(cand)` only when a candidate in
/// `1..=(1 << 16)` cuts weighted squared DC error by at least 20%.
///
/// Searches minimal `±1` steps first (`+1` before `-1`), falling back to `±2`
/// only when neither `±1` clears the 20% drop (which happens when a flat
/// region's fractional phase `f * inv_dc * scale` is near an integer so
/// adjacent `quant_dc` codes stay inside the same half-integer beat zone).
#[cfg(feature = "butteraugli-loop")]
fn pick_terminal_dc_candidate(
    float_dc: &[alloc::vec::Vec<f32>; 3],
    tile_dist: &[f32],
    params: &DistanceParams,
) -> Option<i32> {
    const MAX_QUANT_DC: i32 = 1 << 16;
    const MIN_ERROR_DROP_RATIO: f64 = 0.80;

    let n = float_dc[0]
        .len()
        .min(float_dc[1].len())
        .min(float_dc[2].len())
        .min(tile_dist.len());
    if n == 0 || !params.scale.is_finite() || params.scale <= 0.0 {
        return None;
    }

    let max_td = tile_dist[..n].iter().copied().fold(0.0f32, f32::max);
    if !max_td.is_finite() || max_td <= 0.0 {
        return None;
    }
    let td_thresh = max_td * 0.80;
    let inv_max_td = 1.0 / max_td;
    let dc_mul = (1u32 << params.extra_dc_precision) as f32;
    let inv_dc = params.inv_dc_quant;
    let cfl_x = params.dc_cfl_factor(0);
    let cfl_b = params.dc_cfl_factor(2);

    let score_qdc = |cand_qdc: i32| -> f64 {
        let scale_dc = cand_qdc as f32 * params.scale;
        let inv_x = inv_dc[0] * scale_dc * dc_mul;
        let inv_y = inv_dc[1] * scale_dc * dc_mul;
        let inv_b = inv_dc[2] * scale_dc * dc_mul;
        if inv_x <= 0.0 || inv_y <= 0.0 || inv_b <= 0.0 {
            return f64::INFINITY;
        }
        let deq_x = 1.0 / inv_x;
        let deq_y = 1.0 / inv_y;
        let deq_b = 1.0 / inv_b;

        let mut sum_w_err = 0.0f64;
        for i in 0..n {
            let td = tile_dist[i];
            if td < td_thresh {
                continue;
            }
            let r = f64::from(td * inv_max_td);
            let r2 = r * r;
            let w = r2 * r2;

            let fx = float_dc[0][i];
            let fy = float_dc[1][i];
            let fb = float_dc[2][i];
            let qy = (fy * inv_y).round();
            let qx = (fx * inv_x - qy * cfl_x).round();
            let qb = (fb * inv_b - qy * cfl_b).round();
            let ex = ((qx + qy * cfl_x) * deq_x - fx) * inv_dc[0];
            let ey = (qy * deq_y - fy) * inv_dc[1];
            let eb = ((qb + qy * cfl_b) * deq_b - fb) * inv_dc[2];
            sum_w_err += w * f64::from(ex * ex + ey * ey + eb * eb);
        }
        sum_w_err
    };

    let stock_qdc = params.quant_dc;
    let stock_err = score_qdc(stock_qdc);
    if !stock_err.is_finite() || stock_err <= 0.0 {
        return None;
    }

    let try_deltas = |deltas: &[i32]| -> Option<i32> {
        let mut best_qdc = None;
        let mut best_err = stock_err * MIN_ERROR_DROP_RATIO;
        for &delta in deltas {
            let cand = stock_qdc.saturating_add(delta);
            if !(1..=MAX_QUANT_DC).contains(&cand) || cand == stock_qdc {
                continue;
            }
            let err = score_qdc(cand);
            if err < best_err {
                best_err = err;
                best_qdc = Some(cand);
            }
        }
        best_qdc
    };

    try_deltas(&[1, -1]).or_else(|| try_deltas(&[2, -2]))
}

#[cfg(all(feature = "butteraugli-loop", feature = "__internal_recon_hook"))]
#[allow(clippy::too_many_arguments)]
fn build_internal_recon(
    width: usize,
    height: usize,
    padded_width: usize,
    recon_r: &[f32],
    recon_g: &[f32],
    recon_b: &[f32],
    iter: usize,
    iters: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    ac_strategy: &AcStrategyMap,
    quant_field: &[u8],
    cfl_map: &CflMap,
    params: &DistanceParams,
) -> recon_hook::InternalRecon {
    let mut cropped_r = alloc::vec![0.0f32; width * height];
    let mut cropped_g = alloc::vec![0.0f32; width * height];
    let mut cropped_b = alloc::vec![0.0f32; width * height];
    for y in 0..height {
        let dst = y * width;
        let src = y * padded_width;
        cropped_r[dst..dst + width].copy_from_slice(&recon_r[src..src + width]);
        cropped_g[dst..dst + width].copy_from_slice(&recon_g[src..src + width]);
        cropped_b[dst..dst + width].copy_from_slice(&recon_b[src..src + width]);
    }
    let nblocks = xsize_blocks * ysize_blocks;
    let mut raw_strategy_v = alloc::vec![0u8; nblocks];
    let mut is_first_block = alloc::vec![false; nblocks];
    for by in 0..ysize_blocks {
        for bx in 0..xsize_blocks {
            let idx = by * xsize_blocks + bx;
            raw_strategy_v[idx] = ac_strategy.raw_strategy(bx, by);
            is_first_block[idx] = ac_strategy.is_first(bx, by);
        }
    }
    recon_hook::InternalRecon {
        width,
        height,
        r: cropped_r,
        g: cropped_g,
        b: cropped_b,
        iter,
        iters,
        xsize_blocks,
        ysize_blocks,
        raw_strategy: raw_strategy_v,
        is_first_block,
        quant_field_u8: quant_field.to_vec(),
        xsize_tiles: cfl_map.xsize_tiles,
        ysize_tiles: cfl_map.ysize_tiles,
        cfl_ytox: cfl_map.ytox.clone(),
        cfl_ytob: cfl_map.ytob.clone(),
        final_global_scale: params.global_scale,
        final_scale: params.scale,
        final_inv_scale: params.inv_scale,
    }
}

// The always-compiled perceptual-tuning surface (qf-seed pre-scale
// constants + the four `resolved_adaptive_quant_qf_seed_scale*` /
// `w44_*_is_*_class` functions) was extracted to `super::perceptual_tuning`
// so encode-only builds (no `butteraugli-loop`) can reference it. Glob
// re-export keeps the loop-internal code below referencing those symbols by
// bare name unchanged.
pub(crate) use super::perceptual_tuning::*;

// ===== Distance-aware buttloop tuning scaffolding (W38-2 #3.1).
//
// Infrastructure ported from GPU `d75bf7c` (memory
// `buttloop_rd_gap_2026-05-14.md`) for hot-swap A/B sweeps on the
// per-iter `(cur_pow, max_increase)` knobs. **Production defaults
// match libjxl at every regime** (`cur_pow=0.2`, `max_increase=100.0`
// ≈ "no cap"); the GPU's tuned LOW-regime values (`cur_pow=0.5`,
// `max_increase=1.3`) regressed RD-pareto on CPU at LOW (bfly +4-13 %
// on screenshots, +1-8 % on photos at d<2.0) when tested A/B — see
// `benchmarks/buttloop_distance_split_port_2026-05-18.tsv`. The GPU's
// tuning was calibrated against its own e7 baseline (≈9 % smaller
// bytes than cjxl e7); CPU's baseline differs and the same factor
// over-shrinks the quant field.
//
// The atomic overrides below let sweep harnesses search for a
// CPU-specific LOW value (or any other tuning) without rebuilds.
// Production code never sets them — see `resolved_cur_pow` /
// `resolved_max_increase` helpers.
//
// Hash-lock invariants at default e7 are preserved because the
// buttloop is gated at effort >= 8 (`speed_tier <= kKitten`).

/// Sweep override for `cur_pow` at low distances (`target_distance <
/// [`DEFAULT_DISTANCE_SPLIT`]`). Stored as `value × 1000` (so 500 = 0.5).
/// `i32::MIN` means "not overridden — use [`DEFAULT_CUR_POW_LOW`]".
pub static CUR_POW_X1000_LOW: AtomicI32 = AtomicI32::new(i32::MIN);

/// Sweep override for `cur_pow` at high distances (`target_distance >=
/// [`DEFAULT_DISTANCE_SPLIT`]`). `i32::MIN` means "use
/// [`DEFAULT_CUR_POW_HIGH`]".
pub static CUR_POW_X1000_HIGH: AtomicI32 = AtomicI32::new(i32::MIN);

/// Sweep override for `cur_pow` from iteration 2 on, at every distance.
/// `i32::MIN` means "use 0.0" (libjxl: only blocks above target move).
/// A non-zero value keeps coarsening good blocks in the later iterations.
pub static LATE_CUR_POW_X1000: AtomicI32 = AtomicI32::new(i32::MIN);

/// Sweep override for `max_increase` (per-iter bad-block bump cap) at
/// low distances. Stored as `value × 1000`. `i32::MIN` means "use
/// [`DEFAULT_MAX_INCREASE_LOW`]".
pub static MAX_INCREASE_X1000_LOW: AtomicI32 = AtomicI32::new(i32::MIN);

/// Sweep override for `max_increase` at high distances. `i32::MIN` means
/// "use [`DEFAULT_MAX_INCREASE_HIGH`]".
pub static MAX_INCREASE_X1000_HIGH: AtomicI32 = AtomicI32::new(i32::MIN);

/// Sweep override for `max_increase` (per-iter bad-block bump cap) at
/// HIGH distances **on screenshot-class content only**
/// (`median(mask1x1) > [`SCREENSHOT_MEDIAN_THRESHOLD`]`).
///
/// Stored as `value × 1000`. `i32::MIN` means "use
/// [`DEFAULT_MAX_INCREASE_HIGH_SCREENSHOT`]".
///
/// **Rationale**: W38-2 RD-curve audit WF3 found that e8/e9 buttloop
/// over-compresses screenshots at d≥2.0 (bfly +9-19 %, ssim2 -2 to -5
/// vs cjxl). The libjxl defaults (no cap) let the bad-block bump
/// double-or-worse on a single bad iter when text/UI blocks register
/// high tile_dist — recoverable on photos (next iter can rebalance),
/// catastrophic on screenshots (text re-bumps round-trip the next iter
/// too). A cap at HIGH for the screenshot class only is the W39-1
/// commit's documented "real WF3 fix".
///
/// Photo-class HIGH regime continues to read [`MAX_INCREASE_X1000_HIGH`]
/// → [`DEFAULT_MAX_INCREASE_HIGH`] (libjxl defaults, no cap). LOW
/// regime is unchanged from W39-1 (literal GPU LOW values regressed
/// CPU; HIGH is the only place this fix lives).
pub static MAX_INCREASE_X1000_HIGH_SCREENSHOT: AtomicI32 = AtomicI32::new(i32::MIN);

/// Sweep override for the threshold between LOW and HIGH regimes. The
/// per-iter loop picks LOW when `target_distance < threshold`, else HIGH.
/// Defaults to `2000` (= 2.0) — see [`DEFAULT_DISTANCE_SPLIT`].
///
/// Unlike the other overrides this slot is initialised to its default
/// value (NOT `i32::MIN`) so that `resolved_*` helpers always see a
/// valid split even when production runs without any harness present.
pub static DISTANCE_SPLIT_X1000: AtomicI32 = AtomicI32::new(2000);

/// Sweep override that turns off the fixed-point stop in the perceptual
/// loop (`true` = stop, the default). From iteration 2 on, `cur_pow` is 0
/// and only blocks over target can move (clamping can prevent movement).
/// With a repeatable backend, once an iteration leaves the quant field
/// bit-identical, every later iteration reproduces the same state. This
/// does not imply that all blocks meet the target. Harnesses set this to
/// `false` to time and byte-compare the full iteration count.
pub static FIXPOINT_STOP: AtomicBool = AtomicBool::new(true);

/// Helper: read an `_X1000` override; return `default` when unset.
fn read_override_x1000(slot: &AtomicI32, default: f64) -> f64 {
    let v = slot.load(Ordering::Relaxed);
    if v == i32::MIN {
        default
    } else {
        v as f64 / 1000.0
    }
}

/// W44-145: linearly interpolate the W44-109 per-effort `full_scale` based
/// on a single 8×8 block's mean `mask1x1`. Returns the per-block scale
/// to apply to `quant_field_float` for that block.
///
/// `block_mask_mean = mean(mask1x1[y*W+x] for (x,y) in block_pixels)`.
/// `full_scale` is the W44-109 per-effort scale (2.0 at e5/e6, 3.0 at e7).
///
/// Mapping:
/// - `block_mask_mean >= W44_145_PER_BLOCK_MASK_HIGH` → returns 1.0 (no scaling)
/// - `block_mask_mean <= W44_145_PER_BLOCK_MASK_LOW` → returns `full_scale`
/// - between thresholds: linear blend
///
/// Hot path: this runs once per 8×8 block (≈xsize_blocks × ysize_blocks
/// iterations), which is `nblocks` = padded_width × padded_height / 64.
/// A 1646×1062 terminal image has ~27k blocks. Pure arithmetic; no
/// allocation. The mean lookup table is computed once per encode via
/// [`per_block_mask1x1_mean`].
///
/// **Currently unused in production** (W44-145 HONEST-STOP — see
/// `vardct/encoder.rs` qf_pre_scale apply site). Retained for the
/// reproducer + potential future e8+ application where cjxl actually
/// has bimodal qac structure (terminal e8/e9 post-buttloop).
#[inline]
#[allow(dead_code)]
pub(crate) fn w44_145_per_block_qf_scale(block_mask_mean: f32, full_scale: f32) -> f32 {
    if full_scale == 1.0 {
        return 1.0;
    }
    if block_mask_mean >= W44_145_PER_BLOCK_MASK_HIGH {
        return 1.0;
    }
    if block_mask_mean <= W44_145_PER_BLOCK_MASK_LOW {
        return full_scale;
    }
    // Linear blend: scale = 1 + t * (full_scale - 1) where t is the
    // distance from HIGH (blank) toward LOW (text). HIGH → t=0 (scale=1),
    // LOW → t=1 (scale=full).
    let t = (W44_145_PER_BLOCK_MASK_HIGH - block_mask_mean)
        / (W44_145_PER_BLOCK_MASK_HIGH - W44_145_PER_BLOCK_MASK_LOW);
    1.0 + t * (full_scale - 1.0)
}

/// W44-145: compute per-8×8-block mean of a per-pixel `mask1x1` plane
/// of dimensions `padded_width × padded_height` where
/// `padded_width = xsize_blocks * 8` and `padded_height = ysize_blocks * 8`.
///
/// Returns a `Vec<f32>` of length `xsize_blocks * ysize_blocks` in
/// row-major block order (by * xsize_blocks + bx). Each entry is the
/// mean of the 64 mask1x1 pixels covering that block.
///
/// **No size budget reservation**: callers already account a `nblocks`
/// f32 buffer when they own `quant_field_float`; the returned vector
/// is the same size and lives for the duration of the qf-pre-scale
/// pass (dropped after the multiply loop).
///
/// **Currently unused in production** (W44-145 HONEST-STOP — see
/// [`w44_145_per_block_qf_scale`]). Retained for the reproducer +
/// potential future e8+ application.
#[allow(dead_code)]
pub(crate) fn per_block_mask1x1_mean(
    mask1x1: &[f32],
    padded_width: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
) -> alloc::vec::Vec<f32> {
    let nblocks = xsize_blocks * ysize_blocks;
    let mut means = alloc::vec::Vec::with_capacity(nblocks);
    for by in 0..ysize_blocks {
        for bx in 0..xsize_blocks {
            let mut sum: f32 = 0.0;
            for dy in 0..8 {
                let y = by * 8 + dy;
                let row_off = y * padded_width;
                for dx in 0..8 {
                    let x = bx * 8 + dx;
                    sum += mask1x1[row_off + x];
                }
            }
            means.push(sum * (1.0 / 64.0));
        }
    }
    means
}

/// Resolve `cur_pow` for the current iter + `target_distance`, honouring
/// any sweep overrides set in `CUR_POW_X1000_{LOW,HIGH}`.
///
/// Returns 0.0 for `iter >= 2` unless `LATE_CUR_POW_X1000` is set (only
/// iter < 2 has a good-block reclamation regime by default; later iters
/// only bump bad blocks — same as libjxl `enc_adaptive_quantization.cc:1106`).
#[cfg(test)]
pub(crate) fn resolved_cur_pow(iter: usize, target_distance: f64) -> f64 {
    resolved_cur_pow_with(iter, target_distance, None)
}

/// [`resolved_cur_pow`] with the strategy's iteration-0/1 exponent:
/// `None` is libjxl's per-regime default, `Some(v)` replaces it at every
/// distance (the `buttloop_good_block_pow` gate). Sweep overrides win
/// over both.
pub(crate) fn resolved_cur_pow_with(
    iter: usize,
    target_distance: f64,
    good_block_pow: Option<f64>,
) -> f64 {
    if iter >= 2 {
        return read_override_x1000(&LATE_CUR_POW_X1000, 0.0);
    }
    let split = read_override_x1000(&DISTANCE_SPLIT_X1000, DEFAULT_DISTANCE_SPLIT);
    if target_distance < split {
        read_override_x1000(
            &CUR_POW_X1000_LOW,
            good_block_pow.unwrap_or(DEFAULT_CUR_POW_LOW),
        )
    } else {
        read_override_x1000(
            &CUR_POW_X1000_HIGH,
            good_block_pow.unwrap_or(DEFAULT_CUR_POW_HIGH),
        )
    }
}

/// Resolve `max_increase` (per-iter bad-block bump cap) for the current
/// `target_distance`, honouring sweep overrides. Content-class-blind —
/// equivalent to [`resolved_max_increase_with_class`] called with
/// `is_screenshot = false`. Retained as a stable shim for harness /
/// test code that doesn't have a content class to pass.
///
/// Production callers should prefer [`resolved_max_increase_with_class`]
/// directly so the W39-2 WF3 fix can engage on screenshot-class input.
#[allow(dead_code)]
pub(crate) fn resolved_max_increase(target_distance: f64) -> f64 {
    resolved_max_increase_with_class(target_distance, false)
}

/// Resolve `max_increase` for the current `target_distance` AND content
/// class, honouring sweep overrides.
///
/// Only the HIGH regime (`target_distance >= DEFAULT_DISTANCE_SPLIT`) +
/// `is_screenshot = true` path reads the screenshot-specific slot
/// ([`MAX_INCREASE_X1000_HIGH_SCREENSHOT`] →
/// [`DEFAULT_MAX_INCREASE_HIGH_SCREENSHOT`]). Every other combination
/// reproduces [`resolved_max_increase`] exactly so the public defaults
/// are byte-identical on photo-class content.
///
/// This is the "real WF3 fix" the W39-1 commit documented (W39-1
/// scaffolding shipped the atomic infrastructure; this helper wires
/// content-class dispatch on top).
pub(crate) fn resolved_max_increase_with_class(target_distance: f64, is_screenshot: bool) -> f64 {
    let split = read_override_x1000(&DISTANCE_SPLIT_X1000, DEFAULT_DISTANCE_SPLIT);
    if target_distance < split {
        // LOW regime: no per-class split (W39-1 confirmed the literal
        // GPU LOW tuning regresses CPU; not the place for the WF3 fix).
        read_override_x1000(&MAX_INCREASE_X1000_LOW, DEFAULT_MAX_INCREASE_LOW)
    } else if is_screenshot {
        // HIGH regime + screenshot class → consult the screenshot slot
        // first; fall back to the photo HIGH default when neither is
        // overridden so the public defaults stay byte-identical.
        let screenshot = read_override_x1000(
            &MAX_INCREASE_X1000_HIGH_SCREENSHOT,
            DEFAULT_MAX_INCREASE_HIGH_SCREENSHOT,
        );
        // If the screenshot slot is at its "no cap" default and the
        // shared HIGH slot is overridden (sweep harness), honour the
        // harness so old sweeps keep working unchanged. The "min" picks
        // the more-restrictive cap when both are present.
        let shared = read_override_x1000(&MAX_INCREASE_X1000_HIGH, DEFAULT_MAX_INCREASE_HIGH);
        screenshot.min(shared)
    } else {
        // HIGH regime + photo class: libjxl default (no cap), honouring
        // any harness override on the shared HIGH slot.
        read_override_x1000(&MAX_INCREASE_X1000_HIGH, DEFAULT_MAX_INCREASE_HIGH)
    }
}

/// Seed values for the multi-seed butteraugli sweep (RFC#45 pick #1
/// chunk 3). Each seed runs the full quantization loop with a different
/// `kInitMul` (the constant that biases iter=1 toward the initial field
/// vs the per-iteration update). Different basins of the optimization
/// surface converge to different (qf, scale) pairs at the same butteraugli
/// target — we pick the seed with the largest mean(quant_field_float)
/// (proxy for smallest encoded bytes) that meets the butteraugli bound.
///
/// **Index 0 is ALWAYS the libjxl default** so the picker can never
/// regress below the single-seed baseline.
///
/// - `seeds = 1` ⇒ `[0.6]` — bit-identical to libjxl `FindBestQuantization`.
/// - `seeds = 2` ⇒ `[0.6, 0.4]` — adds a "trust the per-iter update more"
///   basin (smaller pullback toward initial → larger qf perturbation).
/// - `seeds = 3` ⇒ `[0.6, 0.4, 0.8]` — adds a "trust the initial more"
///   basin (more conservative; smaller qf perturbation, often hits
///   target with finer quant on noisy inputs).
/// - `seeds = 4` ⇒ `[0.6, 0.4, 0.8, 0.5]` — fills the gap near the
///   default with a fourth basin.
///
/// Capped at the length returned here (4); requesting more silently
/// saturates. The values are chosen empirically to span the
/// `kInitMul ∈ [0, 1]` interpolation interval without clustering near
/// the endpoints (where the loop degenerates to pure-update or
/// pure-pullback dynamics).
pub(crate) fn init_mul_seeds(seeds: u8) -> &'static [f64] {
    const ALL: [f64; 4] = [LIBJXL_INIT_MUL, 0.4, 0.8, 0.5];
    let n = (seeds.max(1) as usize).min(ALL.len());
    &ALL[..n]
}

// ============================================================================
// cvvdp-fork Phase 8g — per-block reducer constants (Intervention B, RFC §3.2)
// ============================================================================
//
// The per-block reducer (`butteraugli_refine_quant_field_inner_seed`, around
// the K_TILE_NORM literal at line ~2524 and the cur_pow / max_increase reads
// at lines ~2664/2672) was calibrated against butteraugli's per-pixel diffmap
// distribution (narrow-peak max-norm signal). cvvdp's per-pixel signal — even
// AFTER Phase 8c's `CVVDP_DIFFMAP_RENORM_SCALE = 0.018` magnitude alignment —
// retains a different DISTRIBUTION SHAPE (broader spatial support via the
// Laplacian pyramid + per-band CSF + cross-channel masking). The Phase 8a
// Pareto diagnosis (40.3% Pareto-front) → Phase 8c (60.0%) → Phase 8d (60.0%
// binary; -55% continuous bytes-at-equal-cvvdp at cvvdp 9.99) sequence
// confirmed magnitude alignment alone is insufficient.
//
// **What this struct ships**: a per-backend constants table consumed by the
// per-block reducer. Production switches at runtime on
// `self.cvvdp_loop && !use_vdp2 && feature("cvvdp-loop")`. When the
// butteraugli backend is active OR cvvdp-loop is compiled-out, callers see
// the [`BUTTER_BLOCK_CONSTANTS`] table whose values are EXACTLY the
// pre-Phase-8g hardcoded literals (`K_TILE_NORM = 1.2`, etc.). Hash-locks
// stay byte-identical at default features.
//
// **What this struct deliberately does NOT touch**:
//  - The W44-105/W44-109/W44-117 cluster gate constants (RFC §6 explicit
//    out-of-scope; multi-week re-calibration is a separate arc).
//  - `cur_pow` / `max_increase` — these already have env hooks
//    (`CUR_POW_X1000_{LOW,HIGH}`, `MAX_INCREASE_X1000_{LOW,HIGH}`) and
//    distance-aware resolvers (`resolved_cur_pow`,
//    `resolved_max_increase_with_class`). Per-backend dispatch goes through
//    the same resolvers; see [`BlockReducerConstants::resolved_cur_pow`] /
//    [`BlockReducerConstants::resolved_max_increase_for`] below.
//  - `effective_metric_target_distance` — Phase 4 already picks
//    `CVVDP_DISTANCE_TARGETS` lookup vs raw `target_distance` per backend.

/// Per-backend block-reducer calibration constants.
///
/// Hot path: read once per outer call to
/// `butteraugli_refine_quant_field_inner_seed` and pinned for the lifetime
/// of the seed loop. The struct is `Copy` so the read is a single load
/// per field.
///
/// **Active dispatch**: see
/// [`block_reducer_constants_for_backend`]. Production sites should never
/// construct this directly — go through the resolver so future backend
/// kinds (e.g. cvvdp-cpu vs cvvdp-gpu split tuning) get picked up.
#[derive(Copy, Clone, Debug)]
pub(crate) struct BlockReducerConstants {
    /// Pre-multiplier on the 16th-power-norm per-block tile distance.
    /// The reducer computes
    /// `tile_dist[block] = k_tile_norm * (Σ v^16 / pixels)^(1/16)`
    /// where `v = diffmap[pixel]` (post any backend renormalization).
    ///
    /// libjxl's `TileDistMap` uses `K_TILE_NORM = 1.2` (matches butteraugli
    /// distribution); cvvdp may want a different value once Phase 8g
    /// calibration captures the post-renorm tile_dist distribution.
    pub(crate) k_tile_norm: f32,
}

/// libjxl + butteraugli production constants. **Byte-identical to the
/// pre-Phase-8g hardcoded literals.** This is the value
/// [`block_reducer_constants_for_backend`] returns when cvvdp is not the
/// active backend.
pub(crate) const BUTTER_BLOCK_CONSTANTS: BlockReducerConstants = BlockReducerConstants {
    // libjxl TileDistMap: enc_adaptive_quantization.cc, K_TILE_NORM = 1.2.
    k_tile_norm: 1.2,
};

/// zensim-fork Phase 4 (2026-05-25): per-backend block-reducer
/// constants for the zensim loop. Compiled only when a zensim cargo
/// feature is on so the constants struct surface stays trivial outside
/// the feature.
///
/// **Phase 4 initial values**: butter-parity (`k_tile_norm = 1.2`).
/// The Phase 1 distribution data
/// (`benchmarks/zensim_diffmap_distribution_2026-05-25.tsv`) shows
/// zensim's per-pixel diffmap magnitudes vary by ~3 orders of magnitude
/// across the synthetic-delta scale (mean ≈ 4e-5 at smallest delta to
/// 0.12 at largest), whereas butteraugli's distribution shape is
/// narrower at the median. A principled refit per the Phase 8g
/// methodology (capture per-iter `tile_dist` distribution on a held-
/// out corpus, scale `k_tile_norm` so cvvdp/zensim `td_p95` falls near
/// `effective_target`) is queued as a Phase 8-zensim follow-on if the
/// Phase 6 Pareto sweep shows the butter-default plateau below 85%.
///
/// Documented in source: "Zensim Phase 4 ships butter-parity constants;
/// future Phase 8-zensim work may refit per zensim's distribution
/// shape per Phase 8g pattern".
///
/// **Env override**: `JXL_ZENSIM_K_TILE_NORM=<float>` replaces
/// `k_tile_norm` for bench harnesses. Only consulted when the env var
/// is present, parseable, finite, and > 0. Production callers must
/// not set this in non-bench paths.
#[cfg(any(feature = "zensim-loop", feature = "zensim-loop-gpu"))]
pub(crate) const ZENSIM_BLOCK_CONSTANTS: BlockReducerConstants = BlockReducerConstants {
    // Phase 4 starts at butter-parity. Phase 8-zensim may refit per
    // RFC §3.2 Intervention A using the same harness shape as
    // `examples/cvvdp_phase8g_tile_dist_capture.rs`.
    k_tile_norm: 1.2,
};

/// cvvdp-fork Phase 8g per-backend constants for the cvvdp loop. Compiled
/// only when the `cvvdp-loop` cargo feature is on so the constants struct
/// surface stays trivial outside the feature.
///
/// **Fit methodology**:
///
/// After Phase 8c (`CVVDP_DIFFMAP_RENORM_SCALE = 0.018`) the per-pixel
/// diffmap magnitudes match butteraugli at the median. But the per-block
/// 16th-power-norm reduction `(Σ v^16 / n)^(1/16)` is a near-max-norm
/// operation; cvvdp's broader Laplacian-pyramid + cross-channel pooled
/// signal has fewer extreme outliers than butteraugli's near-pointwise
/// max-norm signal. Net effect: post-renorm cvvdp `tile_dist` ratios
/// across blocks are MORE UNIFORM, but the per-block `diff_raw =
/// tile_dist / effective_metric_target` predicate still over-fires
/// because cvvdp's "moderate-magnitude many blocks" vs butteraugli's
/// "high-magnitude few blocks" pushes more cells past the
/// `diff > 1.0` bad-block threshold than the W44 calibration expects.
///
/// Phase 8g harness `examples/cvvdp_phase8g_tile_dist_capture.rs` measures
/// per-iter `tile_dist` distribution + bad-block rate per backend; the
/// linear-scale fit per Intervention A in the task spec sets
/// `k_tile_norm` such that cvvdp's MEAN `tile_dist / target` ratio
/// matches butteraugli's at the same nominal distance band. See the
/// Phase 8g memo for the per-cell ratios that drove the value pick.
///
/// **Env override**: `JXL_CVVDP_K_TILE_NORM=<float>` replaces
/// `k_tile_norm` for bench harnesses. Only consulted when the env var
/// is present, parseable, finite, and > 0. Production callers must not
/// set this in non-bench paths.
#[cfg(feature = "cvvdp-loop")]
pub(crate) const CVVDP_BLOCK_CONSTANTS: BlockReducerConstants = BlockReducerConstants {
    // Phase 8g fit (2026-05-25, see
    // `benchmarks/cvvdp_block_signal_distribution_2026-05-25.tsv`):
    //
    // The capture harness measured cvvdp's `tile_dist` distribution
    // post-Phase-8c renorm vs butteraugli's on the same 5 fixtures × 4
    // distances. Per-iter `bad_rate` (fraction of blocks where
    // `tile_dist > effective_metric_target`) for cvvdp was 70-100% at
    // every distance, vs butteraugli's 0-13%. This means the cvvdp loop
    // was driving qac UP on ~80% of blocks per iter (bad-block
    // tightening), while butteraugli was driving qac DOWN on ~90% of
    // blocks (good-block loosening via `cur_pow=0.2`). Same nominal
    // distance target → opposite per-iter dynamics → cvvdp's bytes-
    // overhead vs butteraugli for the same achieved JOD.
    //
    // **Linear-scale fit per RFC §3.2 Intervention A**: scale
    // `k_tile_norm` so cvvdp's `td_p95` falls near `effective_target`,
    // matching butteraugli's near-zero `bad_rate` at iter=0.
    //
    // Per-distance scales needed to align td_p95 to target:
    //   d=0.5: cvvdp_p95 = 0.028, target = 0.0029 → scale = 0.104
    //   d=1.0: cvvdp_p95 = 0.105, target = 0.0238 → scale = 0.227
    //   d=2.0: cvvdp_p95 = 0.49,  target = 0.0724 → scale = 0.148
    //   d=3.0: cvvdp_p95 = 1.39,  target = 0.1336 → scale = 0.096
    //
    // Median across distances: ~0.13. We ship the median scaled value
    // `1.2 * 0.13 = 0.156` rounded to **0.16**. The scale is not
    // distance-independent (range 0.10-0.23), so this single-value fit
    // is a Phase 8g starting point per RFC §3.2 Intervention A; per-
    // distance refinement would be a follow-on chunk (Intervention BX
    // RFC §3.4) if the Pareto re-bench shows the single value
    // plateaus below 85%.
    //
    // Equivalent absolute value: cvvdp `k_tile_norm = 0.16` vs
    // butteraugli's 1.2 (= 7.5× smaller). Documented in
    // `docs/LIBJXL_DIVERGENCES.md` Section E.
    k_tile_norm: 0.16,
};

/// Identifies which metric backend the perceptual loop is driving
/// against for the purposes of selecting block-reducer constants. The
/// `bool, bool` ctor pair is plumbed from the call site as
/// `(self.cvvdp_loop && !use_vdp2, self.zensim_loop && !use_vdp2)` —
/// the same dispatch invariant the metric-target lookup obeys. At most
/// one flag may be true at a time (zensim wins if both are set, per
/// the `propagate_resolved_metric_to_encoder` invariant).
///
/// zensim-fork Phase 4 (2026-05-25): added the `zensim` arm. The
/// pre-Phase-4 single-bool `block_reducer_constants_for_backend` is
/// preserved as a thin wrapper for source-compat with the test sites
/// at line ~4686/~4700 that didn't carry a zensim flag.
#[derive(Copy, Clone, Debug)]
pub(crate) enum ActiveMetric {
    /// Butteraugli backend (CPU or GPU). The pre-Phase-8g production
    /// default — every caller that doesn't opt into cvvdp or zensim
    /// ends up here.
    Butteraugli,
    /// cvvdp backend (CPU or GPU). Fires when
    /// `LossyConfig::with_perceptual_metric(PerceptualMetric::Cvvdp)`
    /// is set AND the `cvvdp-loop` feature is compiled in AND the
    /// active strategy is NOT `EncoderStrategy::Libjxl`.
    #[cfg_attr(not(feature = "cvvdp-loop"), allow(dead_code))]
    Cvvdp,
    /// zensim backend (CPU or GPU). Fires when
    /// `LossyConfig::with_perceptual_metric(PerceptualMetric::Zensim)`
    /// is set AND a zensim cargo feature is compiled in AND the active
    /// strategy is NOT `EncoderStrategy::Libjxl`.
    #[cfg_attr(
        not(any(feature = "zensim-loop", feature = "zensim-loop-gpu")),
        allow(dead_code)
    )]
    Zensim,
}

/// Select the active per-backend block-reducer constants.
///
/// zensim-fork Phase 4 (2026-05-25): generalised the cvvdp-only
/// dispatch to a 3-way enum. The cvvdp branch still consults the
/// `JXL_CVVDP_K_TILE_NORM` env override; the zensim branch consults
/// `JXL_ZENSIM_K_TILE_NORM`. Butteraugli branch returns
/// [`BUTTER_BLOCK_CONSTANTS`] verbatim (byte-identical to the
/// pre-Phase-8g hardcoded literals).
///
/// The env hooks are bench-only; production code MUST NOT set them.
#[inline]
pub(crate) fn block_reducer_constants_for_metric(metric: ActiveMetric) -> BlockReducerConstants {
    match metric {
        ActiveMetric::Butteraugli => BUTTER_BLOCK_CONSTANTS,
        #[cfg(feature = "cvvdp-loop")]
        ActiveMetric::Cvvdp => {
            let mut c = CVVDP_BLOCK_CONSTANTS;
            if let Ok(s) = std::env::var("JXL_CVVDP_K_TILE_NORM")
                && let Ok(v) = s.parse::<f32>()
                && v.is_finite()
                && v > 0.0
            {
                c.k_tile_norm = v;
            }
            c
        }
        #[cfg(not(feature = "cvvdp-loop"))]
        ActiveMetric::Cvvdp => BUTTER_BLOCK_CONSTANTS,
        #[cfg(any(feature = "zensim-loop", feature = "zensim-loop-gpu"))]
        ActiveMetric::Zensim => {
            let mut c = ZENSIM_BLOCK_CONSTANTS;
            if let Ok(s) = std::env::var("JXL_ZENSIM_K_TILE_NORM")
                && let Ok(v) = s.parse::<f32>()
                && v.is_finite()
                && v > 0.0
            {
                c.k_tile_norm = v;
            }
            c
        }
        #[cfg(not(any(feature = "zensim-loop", feature = "zensim-loop-gpu")))]
        ActiveMetric::Zensim => BUTTER_BLOCK_CONSTANTS,
    }
}

/// Pre-Phase-4 single-bool dispatch retained for source-compat with
/// the unit tests at lines ~4686/~4700 and any external callers that
/// didn't carry a zensim flag. Forwards to
/// [`block_reducer_constants_for_metric`] picking Cvvdp when
/// `cvvdp_loop_active` is true, Butteraugli otherwise.
///
/// New code SHOULD prefer [`block_reducer_constants_for_metric`] and
/// the [`ActiveMetric`] enum — it disambiguates zensim from the legacy
/// bool which would silently route zensim cells to the butter branch.
#[allow(dead_code)]
#[inline]
pub(crate) fn block_reducer_constants_for_backend(
    cvvdp_loop_active: bool,
) -> BlockReducerConstants {
    block_reducer_constants_for_metric(if cvvdp_loop_active {
        ActiveMetric::Cvvdp
    } else {
        ActiveMetric::Butteraugli
    })
}

/// Phase 8g (2026-05-25): env-gated per-iter `tile_dist` distribution
/// dump. Activated via `JXL_PHASE8G_TILE_DIST_DUMP=<path>`; appends one
/// TSV row per iter with summary stats sufficient to fit
/// [`CVVDP_BLOCK_CONSTANTS::k_tile_norm`] empirically.
///
/// Columns: `backend\titer\teffective_target\ttarget_distance\tnblocks\
/// tmin\tmax\tmedian\tp25\tp75\tp95\tmean\tbad_rate`.
///
/// `bad_rate` = fraction of blocks with `tile_dist > effective_target`
/// (= the `diff > 1.0` predicate fire rate). This is the
/// load-bearing metric for Intervention B calibration: at parity
/// `bad_rate_c ≈ bad_rate_b` at the same nominal distance, then the
/// per-block reducer's downstream bump magnitudes will fire equivalently.
///
/// Zero production cost when env unset (single `var_os` check).
///
/// zensim-fork Phase 4 (2026-05-25): added the `zensim_loop_active`
/// flag so rows from the zensim loop tag as `zensim` rather than being
/// silently bucketed as `butter`.
#[inline]
pub(crate) fn maybe_dump_tile_dist_stats_phase8g(
    cvvdp_loop_active: bool,
    zensim_loop_active: bool,
    iter: usize,
    effective_metric_target_distance: f32,
    target_distance: f32,
    tile_dist: &[f32],
) {
    // Fast-out: nothing to do if the env var isn't set.
    let path = match std::env::var("JXL_PHASE8G_TILE_DIST_DUMP") {
        Ok(p) if !p.is_empty() => p,
        _ => return,
    };

    if tile_dist.is_empty() {
        return;
    }

    // zensim wins over cvvdp wins over butter (matches
    // `propagate_resolved_metric_to_encoder` invariant). At most one
    // flag may be true at a time.
    let backend_tag = if zensim_loop_active {
        "zensim"
    } else if cvvdp_loop_active {
        "cvvdp"
    } else {
        "butter"
    };

    // Per-block bad-rate against the metric target.
    let bad_count = tile_dist
        .iter()
        .filter(|&&d| d > effective_metric_target_distance)
        .count();
    let nblocks = tile_dist.len();
    let bad_rate = bad_count as f64 / nblocks as f64;

    // Summary stats.
    let mut sorted: alloc::vec::Vec<f32> = tile_dist.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let pick = |frac: f64| -> f32 {
        let idx = ((nblocks as f64 * frac).floor() as usize).min(nblocks - 1);
        sorted[idx]
    };
    let min_v = sorted[0];
    let max_v = sorted[nblocks - 1];
    let median = pick(0.50);
    let p25 = pick(0.25);
    let p75 = pick(0.75);
    let p95 = pick(0.95);
    let mean: f64 = tile_dist.iter().map(|&v| v as f64).sum::<f64>() / nblocks as f64;

    use std::fs::OpenOptions;
    use std::io::Write;

    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
        // Write a header if file is new (empty length).
        if let Ok(meta) = f.metadata()
            && meta.len() == 0
        {
            let _ = writeln!(
                f,
                "backend\titer\teffective_target\ttarget_distance\tnblocks\ttd_min\ttd_max\ttd_median\ttd_p25\ttd_p75\ttd_p95\ttd_mean\tbad_rate"
            );
        }
        let _ = writeln!(
            f,
            "{backend}\t{iter}\t{etgt}\t{tgt}\t{n}\t{minv}\t{maxv}\t{med}\t{p25}\t{p75}\t{p95}\t{mean:.6}\t{br:.6}",
            backend = backend_tag,
            iter = iter,
            etgt = effective_metric_target_distance,
            tgt = target_distance,
            n = nblocks,
            minv = min_v,
            maxv = max_v,
            med = median,
            p25 = p25,
            p75 = p75,
            p95 = p95,
            mean = mean,
            br = bad_rate,
        );
    }
}

/// Outcome of one butteraugli-loop seed used by the multi-seed picker
/// in [`VarDctEncoder::butteraugli_refine_quant_field`].
#[derive(Clone)]
struct SeedOutcome {
    /// Final `DistanceParams` after the loop's terminal SetQuantField.
    params: DistanceParams,
    /// `u8` quant_field after the loop's terminal SetQuantField (length
    /// `xsize_blocks * ysize_blocks`).
    quant_field: alloc::vec::Vec<u8>,
    /// Float quant_field at loop exit (length matches `quant_field`).
    quant_field_float: alloc::vec::Vec<f32>,
    /// Butteraugli score from the compare-only last iteration (`f64::INFINITY`
    /// if the reference compare failed at any point).
    final_score: f64,
    /// Mean of the final float quant_field — the smallest-bytes proxy
    /// (larger = coarser quantization = fewer non-zero coefficients).
    mean_qf: f64,
    /// `k_init_mul` value used for this seed (for debug logging).
    /// Only read when the `debug-rect` feature is enabled.
    #[cfg_attr(not(feature = "debug-rect"), allow(dead_code))]
    k_init_mul: f64,
}

#[path = "native_goal_study.rs"]
mod native_goal_study;
#[cfg(all(feature = "__external_metric", feature = "std"))]
#[path = "seed_choice_study.rs"]
mod seed_choice_study;

/// Successful round zero leaves the same field for every seed at the start
/// of round one. The slice reuses the caller's original float snapshot.
struct SharedFirstRound<'a> {
    next_field: &'a mut [f32],
    score: &'a mut Option<f64>,
    second: Option<&'a mut Option<RoundOneObservation>>,
}

/// Captured Round-1 observation shared across subsequent seeds (`lossy_search_seeds >= 2`).
#[derive(Clone, Copy)]
struct RoundOneObservation {
    score: f64,
    inv_scale: f32,
    scale: f32,
}

impl VarDctEncoder {
    /// Butteraugli quantization loop: iteratively refines per-block quant_field
    /// by measuring perceptual distance (butteraugli) between the original image
    /// and the reconstruction from quantized coefficients.
    ///
    /// **Float-domain operation** (matching libjxl FindBestQuantization):
    /// The quant field is maintained in float domain (~0.3-1.5 range). Each
    /// iteration recomputes global_scale from the float field's median/MAD
    /// (matching libjxl's SetQuantField), then converts to u8 for quantization.
    ///
    /// Algorithm:
    /// For each iteration:
    ///   1. SetQuantField: recompute global_scale from float field, convert to u8
    ///   2. transform_and_quantize with current quant_field and new params
    ///   3. reconstruct XYB → apply gab → EPF → XYB-to-linear
    ///   4. butteraugli(original_linear, reconstructed_linear) → per-block distmap
    ///   5. Adjust float quant_field based on tile distances
    ///   6. Enforce deviation bounds from initial field
    ///
    /// AC strategy is FIXED throughout — only quant_field changes.
    /// Returns the final DistanceParams (with recomputed global_scale).
    #[cfg(feature = "butteraugli-loop")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn butteraugli_refine_quant_field(
        &self,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        padded_height: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        initial_params: &DistanceParams,
        quant_field: &mut [u8],
        quant_field_float: &mut [f32],
        initial_quant_field_float: &[f32],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        patches_data: Option<&super::patches::PatchesData>,
        splines_data: Option<&super::splines::SplinesData>,
        // W39-2 (WF3 fix): content-class hint computed once at the
        // call site from `median(mask1x1) > SCREENSHOT_MEDIAN_THRESHOLD`.
        // `true` switches the HIGH-regime `max_increase` resolution to
        // [`resolved_max_increase_with_class`]'s screenshot slot. `false`
        // (default for photo / unknown / mask-not-computed) is
        // byte-identical to pre-W39-2 behaviour.
        is_screenshot: bool,
        // W44-117: optional precomputed mask1x1 (padded, length
        // `padded_width * padded_height`). When provided AND
        // `epf_iters > 0` AND `epf_dynamic_sharpness`, we run
        // `compute_epf_sharpness` once before the loop on the initial
        // quant_dc/quant_ac, then use the resulting per-block sharpness
        // map for every buttloop iter's `apply_epf` (instead of the
        // uniform `vec![4u8; num_blocks]` seed). This closes the
        // ~0.05-0.17 max-abs linear-RGB residual identified by W44-116
        // between the buttloop's INTERNAL reconstruction (which jxl-rs
        // sees) and the shipped bitstream's production-sharpness
        // reconstruction. When `None` (e.g. animation frames, ssim2
        // path), falls back to the legacy uniform-4 seed (byte-identical
        // to pre-W44-117 behaviour).
        mask1x1: Option<&[f32]>,
        // W44-168 (Smart-Zenjxl chunk 5, 2026-05-21): optional iters
        // override. When `Some(n)`, the buttloop runs `n` iters
        // instead of `self.butteraugli_iters`. Used for the
        // content-aware iter dispatch (Mode B SmoothSkip / Mode C
        // TexturedExtend / Mode D Combined). `None` falls back to
        // `self.butteraugli_iters` (default, byte-identical to
        // pre-W44-168). The caller is responsible for the gate
        // condition `iters_override.unwrap_or(self.butteraugli_iters)
        // > 0` so the buttloop isn't entered with iters=0.
        iters_override: Option<u32>,
        // Cooperative cancellation token, polled per butteraugli iteration
        // inside `butteraugli_refine_quant_field_inner_seed`.
        stop: Option<&dyn enough::Stop>,
    ) -> Result<DistanceParams> {
        self.butteraugli_refine_quant_field_with_tune(
            linear_rgb,
            width,
            height,
            xyb_x,
            xyb_y,
            xyb_b,
            padded_width,
            padded_height,
            xsize_blocks,
            ysize_blocks,
            initial_params,
            quant_field,
            quant_field_float,
            initial_quant_field_float,
            cfl_map,
            ac_strategy,
            patches_data,
            splines_data,
            is_screenshot,
            mask1x1,
            iters_override,
            None,
            stop,
        )
    }

    #[cfg(feature = "butteraugli-loop")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn butteraugli_refine_quant_field_with_tune(
        &self,
        linear_rgb: &[f32],
        width: usize,
        height: usize,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        padded_height: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        initial_params: &DistanceParams,
        quant_field: &mut [u8],
        quant_field_float: &mut [f32],
        initial_quant_field_float: &[f32],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        patches_data: Option<&super::patches::PatchesData>,
        splines_data: Option<&super::splines::SplinesData>,
        is_screenshot: bool,
        mask1x1: Option<&[f32]>,
        iters_override: Option<u32>,
        tuning: Option<super::tuning_policy::TuningPolicy>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<DistanceParams> {
        let ac_rdoq = tuning.and_then(|c| c.ac_rdoq_in_loop());
        use crate::budget::MemoryBudget;

        // EX-J11 chunk 2: HDR-aware loss dispatch.
        //
        // Default path (`HdrLoss::Butteraugli`) is byte-identical to
        // every release prior to EX-J11 — the existing butteraugli
        // reference setup + per-iter compare below runs unchanged.
        //
        // `HdrLoss::Vdp2` (opt-in via [`crate::LossyConfig::with_hdr_loss`])
        // skips the butteraugli reference precompute and routes each
        // per-iter compare through [`super::hdr_vdp2_lite::compare_vdp2_planar`]
        // — a calibrated subset of HDR-VDP-2 that adapts to the encode's
        // `intensity_target`. See the module docs in
        // [`super::hdr_vdp2_lite`] for the deviations from the full paper
        // (cortex channels, chromatic sensitivity, masking model — all
        // chunk-3 follow-ons).
        if let Err(e) = super::hdr_metrics::validate_loss(self.hdr_loss) {
            return Err(crate::error::Error::NotImplemented(alloc::format!(
                "HDR loss dispatch: {e} (selected: {})",
                self.hdr_loss.as_str()
            )));
        }
        // EX-J11 chunk 4: belt-and-braces resolve of `HdrLoss::Auto`.
        // The public LossyConfig pipeline calls
        // `LossyConfig::resolve_hdr_loss(...)` before assigning
        // `enc.hdr_loss`, so by the time we reach this loop `Auto`
        // has normally been replaced by `Butteraugli` or `Vdp2`.
        // Direct construction of `VarDctEncoder` (e.g. from tests or
        // internal callers) may still leave `Auto` here — resolve with
        // `None` (no transfer-function hint available at this layer)
        // so we land on the SDR-safe `Butteraugli` path.
        let resolved_loss = self.hdr_loss.resolve(None);
        let use_vdp2 = matches!(resolved_loss, super::hdr_metrics::HdrLoss::Vdp2);

        let budget = self.budget.as_ref();
        let target_distance = self.distance;
        let num_blocks = xsize_blocks * ysize_blocks;
        let padded_pixels = padded_width * padded_height;

        // Issue #93: the CPU butteraugli backend's `ButteraugliReference`
        // builds a multi-resolution psycho pyramid + masks (the dominant,
        // long-lived allocation of the whole buttloop — heaptrack put it at
        // 6.35 GB on the OOMing sweep). It is allocated *inside* butteraugli
        // (`new_linear_planar`), so it was invisible to the encoder's
        // `MemoryBudget`: the default 4 GiB lossy cap could not see it and a
        // large rendition OOM-killed the host instead of failing gracefully.
        // We reserve the reference's a-priori precompute estimate below
        // (only on the CPU butteraugli path that actually allocates it) and
        // hold the guard for the backend's whole lifetime so the cap bounds
        // the buttloop. Pure memory accounting — encoded bytes are
        // unchanged. `None` (no cap) makes the guard inert.
        let mut _butteraugli_precompute_guard: Option<crate::budget::BudgetGuard> = None;

        // W44-168: resolve the iter count once — override (if Some)
        // wins, else fall back to the encoder's fixed-per-effort
        // `self.butteraugli_iters`. Mode A (Baseline) callers pass
        // `None` and get byte-identical pre-W44-168 behaviour.
        let resolved_iter_count = iters_override.unwrap_or(self.butteraugli_iters);

        // W39-2 diagnostic — gated by env var so it's free in normal
        // runs. Set `JXL_BUTTLOOP_W39_DEBUG=1` to see the screenshot
        // classification + cap-resolution per encode.
        #[cfg(feature = "std")]
        if std::env::var("JXL_BUTTLOOP_W39_DEBUG").is_ok() {
            let cap = resolved_max_increase_with_class(target_distance as f64, is_screenshot);
            eprintln!(
                "[W39-2 buttloop] dist={:.3} is_screenshot={} resolved_max_increase={:.3} iters={}",
                target_distance, is_screenshot, cap, resolved_iter_count,
            );
        }

        // Precompute the perceptual reference from the original image ONCE.
        // Deinterleave to planar so both metric paths consume the same layout.
        //
        // For `HdrLoss::Butteraugli` we additionally build a `ButteraugliReference`
        // (the cached separated-frequencies + masking precompute). For
        // `HdrLoss::Vdp2` we skip that precompute — VDP2-lite has no separable
        // per-image cache; it walks both planes per-iter (the pyramid construction
        // dominates and is only sub-linear in the image size).
        //
        // The planar `ref_r/g/b` planes are kept alive for the full loop
        // duration so the VDP2 path can re-use them across iterations. Budget
        // is reserved permanently in the VDP2 branch (vs the butteraugli branch
        // where the planes are released after the reference precompute takes
        // ownership of an internal copy).
        // VDP2-lite reads its reference straight from the interleaved
        // `linear_rgb` (see `compare_vdp2_interleaved`), so the VDP2 path
        // needs no planar reference planes at all. The butteraugli path
        // still needs them for the backend's one-shot reference precompute,
        // but only transiently: the backend keeps its own internal copy, so
        // they are built inside the butteraugli branch below and dropped
        // the moment `set_reference` returns — freeing ~144 MB at 12 MP
        // that previously stayed live for the entire loop on both paths.
        // intensity_target the VDP2-lite path uses to map linear-RGB [0,1]
        // onto absolute display luminance in cd/m². Pulled from the
        // VarDctEncoder field that the public LossyConfig::with_intensity_target
        // setter populates. SDR encodes default to 255.0, matching the
        // existing initialiser in vardct/encoder.rs:549.
        let vdp2_intensity_target = self.intensity_target;

        // W44-phase3-B1: replace the inline `ButteraugliReference::new_linear_planar` +
        // per-iter `compare_linear_planar` calls with a pluggable
        // [`PerceptualBackend`] (renamed from `ButteraugliBackend` in cvvdp-fork
        // Phase 2, 2026-05-24). The CPU backend wraps the same two calls
        // verbatim — bit-identical to pre-W44-phase3-B1 behaviour when
        // `self.gpu_butteraugli == false` (production default). When the
        // caller opts in via [`LossyConfig::with_gpu_butteraugli`] AND the
        // `gpu-butteraugli` cargo feature is on AND CUDA initialises, the
        // backend dispatches to the GPU pipeline (~27× faster at 1024²+
        // per W44-RECON-DEEP/A7).
        #[cfg(feature = "__external_metric")]
        if use_vdp2 && self.external_metric.is_some() {
            return Err(crate::error::Error::InvalidInput(
                "an external loop metric replaces butteraugli; the HDR path scores with VDP2"
                    .into(),
            ));
        }
        let mut backend_target_override: Option<f32> = None;
        let backend: Option<alloc::boxed::Box<dyn super::perceptual_backend::PerceptualBackend>> =
            if use_vdp2 {
                // VDP2 path: the planar refs (reserved by
                // `_ref_planes_guard` above) are walked every iteration;
                // skip the butteraugli precompute.
                None
            } else {
                // Butteraugli path: the backend's reference precompute
                // takes its own internal copy of `ref_r/g/b` (already
                // reserved by `_ref_planes_guard` above).
                // W44-RECON-DEEP/A10: dispatch `intensity_target` on the
                // encoded transfer function (libjxl-parity with
                // `enc_adaptive_quantization.cc:949-953`). SDR (sRGB /
                // Linear / Bt709 / Dci / Unknown / no color_encoding) →
                // 80 cd/m²; PQ / HLG → metadata `intensity_target` (typically
                // 10000.0 / 1000.0). Without this, HDR encodes computed
                // butteraugli at SDR luminance and the buttloop converged on
                // the wrong perceptual target.
                let metric_intensity_target = match self.color_encoding.as_ref() {
                    Some(ce) => libjxl_butteraugli_intensity_target(
                        ce.transfer_function,
                        self.intensity_target,
                    ),
                    // No color_encoding override: treat as SDR (matches the
                    // default `ColorEncoding::srgb()` path which has
                    // `transfer_function = Srgb` → returns 80.0).
                    None => LIBJXL_BUTTERAUGLI_SDR_INTENSITY_TARGET,
                };
                let butteraugli_params = crate::heuristics::loop_butteraugli_params(width, height)
                    .with_intensity_target(metric_intensity_target)
                    .with_compute_diffmap(true);
                // Multi-metric Phase 0 (RFC #3 §4, 2026-05-25):
                // `construct_backend` now takes a single bundled
                // `MetricSelection`. The legacy bool fields on
                // `VarDctEncoder` (set by
                // `propagate_resolved_metric_to_encoder`) are
                // translated back into the metric + device variants
                // here; the buttloop body still keys off
                // `self.cvvdp_loop` directly for the metric-target
                // lookup and bytes-tighten dispatch.
                use super::perceptual_backend::MetricSelection;
                use crate::api::{PerceptualDevice, PerceptualMetric};
                // zensim-fork Phase 3 (2026-05-25): zensim wins over cvvdp
                // wins over butteraugli at the dispatch level. The
                // `propagate_resolved_metric_to_encoder` helper sets
                // exactly one of `zensim_loop` / `cvvdp_loop` true (or
                // neither for butteraugli); the order below is just
                // defense-in-depth in case a downstream caller poked
                // both fields manually.
                let metric = if self.zensim_loop {
                    PerceptualMetric::Zensim
                } else if self.cvvdp_loop {
                    PerceptualMetric::Cvvdp
                } else {
                    PerceptualMetric::Butteraugli
                };
                let device = if self.zensim_loop {
                    if self.zensim_use_cpu {
                        PerceptualDevice::Cpu
                    } else {
                        PerceptualDevice::Gpu
                    }
                } else if self.cvvdp_loop {
                    // For cvvdp the CPU vs GPU toggle is on
                    // `cvvdp_use_cpu`; gpu_butteraugli is irrelevant
                    // unless cvvdp falls back to butteraugli (handled
                    // inside `construct_backend`).
                    if self.cvvdp_use_cpu {
                        PerceptualDevice::Cpu
                    } else {
                        PerceptualDevice::Gpu
                    }
                } else if self.gpu_butteraugli {
                    PerceptualDevice::Gpu
                } else {
                    PerceptualDevice::Cpu
                };
                let selection = MetricSelection {
                    metric,
                    device,
                    // Phase 1 of RFC
                    // `docs/RFC_BUTTERAUGLI_TARGET_SYMMETRY.md`
                    // (2026-05-26): mirror the resolved
                    // `self.perceptual_target_score` on the bundled
                    // selection so the field stays coherent across
                    // every site that inspects the `MetricSelection`.
                    // The actual consumption is via
                    // `self.perceptual_target_score` in the
                    // `effective_metric_target_distance` dispatch
                    // below — backend ctors themselves do NOT read
                    // this field. The Libjxl strict-parity
                    // short-circuit already fired in the resolver
                    // (`LossyConfig::resolve_perceptual_target_score`),
                    // so `self.perceptual_target_score` is `None` for
                    // Libjxl-strategy encodes regardless of caller
                    // input.
                    target_score: self.perceptual_target_score,
                    // Phase 1 display-config backfill (2026-05-25): the
                    // resolved display is already on `VarDctEncoder` via
                    // `propagate_resolved_metric_to_encoder` (set from
                    // `LossyConfig::resolve_target_display`). Read it
                    // back here so the cvvdp backend ctor receives the
                    // matching DisplayConfig.
                    target_display: self.target_display,
                };
                let mut b =
                    super::perceptual_backend::external_backend(self).unwrap_or_else(|| {
                        super::perceptual_backend::construct_backend(
                            width as u32,
                            height as u32,
                            butteraugli_params,
                            metric_intensity_target,
                            selection,
                        )
                    });
                let strict = b.strict_failures();
                if let Err(e) =
                    b.configure_color(self.color_encoding.as_ref(), metric_intensity_target)
                {
                    if strict {
                        return Err(e);
                    }
                    return Ok(initial_params.clone());
                }
                match b.configure_target(target_distance, self.perceptual_target_score) {
                    Ok(override_target) => backend_target_override = override_target,
                    Err(e) => {
                        if strict {
                            return Err(e);
                        }
                        return Ok(initial_params.clone());
                    }
                }
                // #106: select the actual backend first so CPU fallback and
                // GPU's optional CPU shadow cannot evade this reservation.
                // Reserve construction + comparison scratch + retained pool,
                // not just the reference pyramid; hold it through all seeds.
                let peak = b.cpu_butteraugli_peak_bytes(width, height).ok_or(
                    crate::error::Error::DimensionOverflow {
                        width,
                        height,
                        channels: 3,
                    },
                )?;
                _butteraugli_precompute_guard =
                    Some(MemoryBudget::reserve_opt(budget, peak as u64)?);
                // Build the planar reference transiently for the one-shot
                // precompute, then drop it: the backend caches its own
                // internal copy, so holding these ~144 MB (at 12 MP) for
                // the whole loop would be pure waste. Scoped to this block
                // so they free before the iteration loop. Budget guard
                // tracks the (short) lifetime.
                let n = width * height;
                let _ref_planes_guard =
                    MemoryBudget::reserve_opt(budget, (n as u64).saturating_mul(4 * 3))?;
                // Honor the runtime fallible-alloc policy (alloc preference):
                // these three image-sized planes use `try_reserve` when the
                // caller opted into fallible alloc, else the fast infallible
                // `vec!` (byte-identical to the prior code). Budget is already
                // reserved by `_ref_planes_guard` above.
                let fallible = budget.is_some_and(|b| b.is_fallible());
                let mut ref_r = crate::budget::vec_f32_zeroed_fallible(fallible, n)?;
                let mut ref_g = crate::budget::vec_f32_zeroed_fallible(fallible, n)?;
                let mut ref_b = crate::budget::vec_f32_zeroed_fallible(fallible, n)?;
                for i in 0..n {
                    ref_r[i] = linear_rgb[i * 3];
                    ref_g[i] = linear_rgb[i * 3 + 1];
                    ref_b[i] = linear_rgb[i * 3 + 2];
                }
                let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
                if let Err(e) =
                    b.set_reference_with_stop(&ref_r, &ref_g, &ref_b, width, height, stop_ref)
                {
                    if strict || matches!(e, crate::error::Error::Cancelled) {
                        return Err(e);
                    }
                    return Ok(initial_params.clone());
                }
                Some(b)
            };

        // Compute deviation bounds from the FLOAT initial field (libjxl lines 968-976).
        // These prevent the quant field from diverging too far from the initial field.
        let initial_qf_min = initial_quant_field_float
            .iter()
            .copied()
            .reduce(f32::min)
            .unwrap_or(0.01)
            .max(1e-6);
        let initial_qf_max = initial_quant_field_float
            .iter()
            .copied()
            .reduce(f32::max)
            .unwrap_or(1.0);
        let initial_qf_ratio = initial_qf_max / initial_qf_min;
        let qf_max_deviation_low = (250.0f32 / initial_qf_ratio).sqrt();
        let asymmetry = 2.0f32.min(qf_max_deviation_low);
        let qf_lower = initial_qf_min / (asymmetry * qf_max_deviation_low);
        let qf_higher = initial_qf_max * (qf_max_deviation_low / asymmetry);

        // W44-105 production fix: on screenshot-class content at d>=2 + e>=8 buttloop,
        // scale up the initial quant_field_float by a content-aware factor BEFORE the
        // loop runs. Rationale: butteraugli's metric is too lenient on text-heavy
        // screenshot reconstructions — our iter-0 reconstruction reports score ≈ 2
        // vs target=4 (lots of headroom), so the loop reduces precision globally
        // (`cur_pow=0.2` path on "good" blocks), starving text blocks of qac. cjxl
        // produces internal buttloop score 47.7 on the same initial qf (per
        // libjxl debug patch verified W44-105), then refines text qac to 97+ via
        // `bad block` bumps. Our reconstruction doesn't trigger the bad-block path
        // because butteraugli reports our text as fine.
        //
        // The fix: start the buttloop from a coarser qf field on
        // screenshot-class content. The loop then naturally refines DOWN via
        // `cur_pow=0.2` but settles at a higher equilibrium that preserves text
        // qac. Verified A/B on terminal e8 d=4 (W44-103 wedge cell):
        //   scale=1.0 → bytes=28088 SSIM2=81.84 bfly=2.80 (default — wedge)
        //   scale=4.0 → bytes=36788 SSIM2=85.26 bfly=1.76 (+31% bytes, +3.42 SSIM2)
        //   scale=6.0 → bytes=41187 SSIM2=86.70 bfly=1.84 (+47% bytes, +4.86 SSIM2)
        //   cjxl     → bytes=56066 SSIM2=87.58 bfly=2.52 (reference)
        //
        // Even at SCALE=10 we ship FEWER bytes than cjxl (48k vs 56k) with
        // matching SSIM2 (87.5 vs 87.6) — the scale-up doesn't cause runaway
        // bytes, it just gives the buttloop a wider exploration window.
        //
        // Gated on:
        //   - `is_screenshot` (median(mask1x1) > SCREENSHOT_MEDIAN_THRESHOLD=95)
        //   - target_distance >= BUTTLOOP_QF_SEED_SCALE_MIN_DISTANCE (= 3.5
        //     after W44-107; was 2.0 in W44-105 — the W44-106 ledger refresh
        //     showed the d=2..3 regime regressed codec_wiki e8 d=3 from
        //     FIXED to OPEN. Tightening the gate to d>=3.5 preserves the
        //     d=4+ wins (the largest cluster) and reverts the codec_wiki
        //     d=3 cell to the pre-W44-105 baseline; the sacrificed d=2/2.5
        //     wins remain within FIXED status per W44-106 paired data)
        //   - butteraugli_iters > 0 (only applies when buttloop runs at all)
        //
        // W44-108 sub-discriminator (admits the d in [2.0, 3.5) band the
        // W44-107 tightening sacrificed): when the image's
        // `m3_colourfulness` is below
        // `BUTTLOOP_QF_SEED_SCALE_LOW_COLOUR_M3_MAX` (= 30.0), fire the
        // 4× seed scale at d >= `BUTTLOOP_QF_SEED_SCALE_SUB_MIN_DISTANCE`
        // (= 2.0) instead of waiting for d >= 3.5. The probe
        // (`examples/w44_108_proxy_probe.rs`) showed terminal (M3=14),
        // imac_g3 (M3=14), imac_dark (M3=21) cleanly separated from
        // codec_wiki (M3=146); the 30.0 threshold has ~5× margin both
        // sides. Photos already fail `is_screenshot` (mask<<95), so this
        // sub-gate cannot fire on them. Reads
        // `self.zenanalyze_proxies` — `None` (defaults / non-sRGB-u8
        // input layouts) falls back to the W44-107 gate
        // (byte-identical to that path).
        //
        // The atomic override below lets sweep harnesses tune the scale per-class
        // without rebuilds; production defaults to 4.0 (SCALE=4 from the sweep).
        // W44-129 Chunk C: read the resolved `buttloop_qf_seed` enum from
        // `ResolvedImprovements` (populated by Chunk B
        // `LossyConfig::resolve_improvements`).
        //
        // Policy translation:
        //   * `AutoScale4` (default) → existing W44-105/107/108 auto gate
        //     with scale `DEFAULT_BUTTLOOP_SCREENSHOT_QF_SEED_SCALE` = 4.0
        //   * `AutoScale(s)` → same gate predicate but caller picks the scale
        //   * `ForceScale(s)` → no gate; always scale by `s` (sweep harness)
        //   * `Off` → never scale; `scale == 1.0` (Libjxl strategy)
        //
        // W44-130 Chunk D: `resolved_improvements` is now always
        // populated (default `AutoScale4` for direct
        // `VarDctEncoder::new` test callers) — bit-identical to
        // pre-Chunk-D.
        let buttloop_qf_seed_policy = self.resolved_improvements.buttloop_qf_seed;
        let w44_108_low_colour = self
            .zenanalyze_proxies
            .is_some_and(|p| p.m3_colourfulness < BUTTLOOP_QF_SEED_SCALE_LOW_COLOUR_M3_MAX);
        // Task #12 (#74): LOW-COLOUR p25 exclude — mirrors the e5-7 path in
        // `perceptual_tuning::resolved_adaptive_quant_qf_seed_scale_with_policy`.
        // Pure-white-background low-colour PHOTOS (e.g. beard-oil m3=23.4,
        // is_screenshot median=100) leak the m3<24 gate but have photographic
        // p25; low-colour (m3<24) content requires a saturated p25 (genuine
        // flat-UI content) on BOTH the sub-band AND the d ≥ 3.5 main band.
        // Scoped to low-colour: HIGH-colour main-band SHIP cells (windows95,
        // imessage) short-circuit to `true` (p25 not even computed);
        // low-colour SHIP screenshots (p25 ≥ 98.9) stay byte-identical.
        // `mask1x1 == None` (non-screenshot / mask not materialised) →
        // `true`, preserving pre-fix behaviour. See
        // [`BUTTLOOP_QF_SEED_SCALE_SUB_BAND_MIN_P25`].
        // W44-231 training hook — see the tuning-side twin.
        let p25_env =
            std::env::var_os("JXL_QFSEED_P25_DISABLE").is_some_and(|v| v != "0" && !v.is_empty());
        let low_colour_p25_ok = p25_env
            || !w44_108_low_colour
            || match mask1x1 {
                Some(m) => {
                    super::encoder::percentile_mask1x1(
                        m,
                        padded_width,
                        width,
                        height,
                        0.25,
                        self.budget.as_ref(),
                    )? >= BUTTLOOP_QF_SEED_SCALE_SUB_BAND_MIN_P25
                }
                None => true,
            };
        // W44-213: tuning-override-aware min-distance + scale lookups.
        let buttloop_min_distance = crate::runtime_or_default!(
            BUTTLOOP_QF_SEED_SCALE_MIN_DISTANCE,
            buttloop_qf_seed_scale_min_distance,
        );
        // W44-230 (2026-08-20): textured-low-colour exclude — the e8/e9
        // buttloop twin of the e5-7 W44-109-side exclude in
        // `perceptual_tuning::resolved_adaptive_quant_qf_seed_scale_with_policy`.
        // Photo-in-screenshot-clothing / scan-texture content (high
        // luma_var, sparse edges) leaks the low-colour sub-band and takes
        // the 4x seed with +26..48% bytes vs cjxl at e9 d>=2 (8028 /
        // 6006, `benchmarks/imazen26_hunt_2026-08-20.md`). Same
        // discriminator + env escape as the tuning-side exclude.
        let w44_230_env =
            std::env::var_os("JXL_W44_230_DISABLE").is_some_and(|v| v != "0" && !v.is_empty());
        let w44_230_textured = self.resolved_improvements.textured_low_colour_exclude
            && !w44_230_env
            && w44_108_low_colour
            && super::perceptual_tuning::w44_230_is_textured_low_colour(
                self.zenanalyze_proxies.as_ref(),
            );
        // W44-231: learned sub-band admission (buttloop twin of the
        // tuning-side exclude; same scope, same env escape, fail-open).
        let w44_231_env =
            std::env::var_os("JXL_W44_231_DISABLE").is_some_and(|v| v != "0" && !v.is_empty());
        let w44_231_bad = !w44_231_env
            && w44_108_low_colour
            && target_distance < buttloop_min_distance
            && self.learned_subband_bad == Some(true);
        let auto_gate_fires = is_screenshot
            && low_colour_p25_ok
            && !w44_230_textured
            && !w44_231_bad
            && (target_distance >= buttloop_min_distance
                || (w44_108_low_colour
                    && target_distance >= BUTTLOOP_QF_SEED_SCALE_SUB_MIN_DISTANCE));
        let buttloop_qf_seed_scale = match buttloop_qf_seed_policy {
            crate::api::ButtloopQfSeedPolicy::AutoScale4 => {
                if auto_gate_fires {
                    crate::runtime_or_default!(
                        DEFAULT_BUTTLOOP_SCREENSHOT_QF_SEED_SCALE,
                        buttloop_default_screenshot_qf_seed_scale,
                    )
                } else {
                    1.0
                }
            }
            crate::api::ButtloopQfSeedPolicy::AutoScale(s) => {
                if auto_gate_fires {
                    s
                } else {
                    1.0
                }
            }
            crate::api::ButtloopQfSeedPolicy::ForceScale(s) => s,
            crate::api::ButtloopQfSeedPolicy::Off => 1.0,
        };

        // W44-132 Chunk F: env-var `JXL_BUTTLOOP_INITIAL_QF_SCALE` is
        // now consumed inside `EncoderStrategy::resolve`'s env-var
        // fallback layer (api.rs::apply_env_var_fallbacks) — when the
        // policy is at its `Default::default()` (== `AutoScale4`), the
        // env value promotes it to `AutoScale(env_value)` BEFORE this
        // call site sees it (still subject to the gate). Explicit
        // caller settings via `EncoderStrategy::Custom` or
        // `StrategyOverrides` win over the env-var; the legacy
        // "env-var always overrides" semantic ended with Chunk F. See
        // `apply_env_var_fallbacks` for the rationale.

        let use_lagrangian = backend
            .as_deref()
            .is_some_and(|b| b.uses_lagrangian_steering());
        if buttloop_qf_seed_scale != 1.0 && !use_lagrangian {
            for v in quant_field_float.iter_mut() {
                *v *= buttloop_qf_seed_scale;
            }
        }

        // Pre-allocate buffers reused across iterations. These are
        // function-scope locals dropped when this method returns, so the
        // reservation is RAII (released on return) rather than permanent:
        // a permanent reservation kept counting them against the budget
        // through the post-buttloop entropy phase, where they no longer
        // exist — a chunk of the 12 MP HDR 2 GB cap overrun. Accounting
        // only; byte-identical output. (sharpness is u8, tile_dist is f32
        // of num_blocks, recon_* are f32 of padded_pixels.)
        let _loop_buffers_guard = MemoryBudget::reserve_opt(
            budget,
            (num_blocks as u64)
                .saturating_add((num_blocks as u64).saturating_mul(4))
                .saturating_add((padded_pixels as u64).saturating_mul(4 * 3)),
        )?;
        let mut tile_dist = vec![0.0f32; num_blocks];
        let mut recon_r = vec![0.0f32; padded_pixels];
        let mut recon_g = vec![0.0f32; padded_pixels];
        let mut recon_b = vec![0.0f32; padded_pixels];
        let mut transform_out =
            super::transform::TransformOutput::new(xsize_blocks, ysize_blocks, budget)?;

        // W44-117: seed the buttloop's `apply_epf` sharpness map from
        // `compute_epf_sharpness` on the initial reconstruction.
        //
        // Pre-W44-117 the loop passed `vec![4u8; num_blocks]` (uniform
        // sharpness=4) to every `apply_epf` call. The shipped bitstream's
        // EPF metadata, however, comes from `compute_epf_sharpness` run
        // AFTER the buttloop on the FINAL recon — so the buttloop's
        // INTERNAL reconstruction (the linear-RGB image it measures
        // butteraugli against) diverged from jxl-rs's decoded output
        // by 0.05-0.17 max-abs on photos (W44-111 → W44-116 forensic
        // chain). The W44-105/107/108/109 qac-scale chain was a
        // partial palliative that lifted the seed quant_field so the
        // buttloop's optimistic-by-construction measurement settled on
        // a coarser equilibrium; the underlying mismatch was untouched.
        //
        // W44-116 Option B closes the gap by computing the sharpness
        // map ONCE before the loop (using the same `transform_out`
        // scratch the loop reuses), then passing it to every iter's
        // `apply_epf`. The post-loop production `compute_epf_sharpness`
        // call still runs on the final recon (so the SHIPPED bitstream
        // gets a final-iter-fitted map), but the buttloop's iters
        // converge against a map that's much closer to the production
        // map than uniform-4 was.
        //
        // Cost: one extra transform-quantize-reconstruct + one
        // `compute_epf_sharpness` call. The sharpness compute reuses
        // `base_recon` across its `candidates.len() ∈ {2, 3}`
        // candidates, so amortised cost is roughly equivalent to one
        // extra buttloop iter. At e9 (4 iters) that's +25%; the
        // measured impact is gated by the cell budget gate (≤ +20%
        // accept).
        //
        // Gated on:
        //   - `initial_params.epf_iters > 0` — no point computing a
        //     sharpness map if EPF won't run anyway. When EPF is off
        //     the sharpness vector is never read by `apply_epf`.
        //   - `self.profile.epf_dynamic_sharpness` — at low effort
        //     levels the production path also skips the per-block
        //     search and writes a uniform default sharpness map; seed
        //     consistently with that path (uniform-4 → `apply_epf`
        //     uses sharpness=4 → matches production exactly).
        //   - `mask1x1.is_some()` — `compute_epf_sharpness` needs a
        //     per-pixel mask. Callers that didn't precompute mask1x1
        //     (animation frames, ssim2 path) fall back to uniform-4
        //     (byte-identical to pre-W44-117).
        //
        // Fallback path is the legacy uniform-4: identical behaviour
        // to every pre-W44-117 release.
        //
        // W44-129 Chunk C: read the resolved `buttloop_epf_sharpness_seed`
        // enum from `ResolvedImprovements` (populated by Chunk B
        // `LossyConfig::resolve_improvements`).
        //
        // Policy translation:
        //   * `AutoW44_117 { min_distance }` (default) → existing W44-117
        //     seed compute, gated on `target_distance >= min_distance`.
        //   * `LegacyUniform4` → force pre-W44-117 uniform-4 seed (Libjxl
        //     strategy). Equivalent to `JXL_W44_117_DISABLE=1`.
        //   * `PerIterRecompute` → `#[doc(hidden)]` reserved-for-future;
        //     currently behaves identically to `AutoW44_117`.
        //
        // W44-130 Chunk D: `resolved_improvements` is now always
        // populated (default `AutoW44_117 { min_distance: 1.0 }` for
        // direct `VarDctEncoder::new` test callers) — bit-identical to
        // pre-Chunk-D.
        //
        // W44-132 Chunk F: env-vars `JXL_W44_117_DISABLE=1` and
        // `JXL_W44_120_EPF_SEED_MIN_DISTANCE=<f32>` are now consumed
        // inside `EncoderStrategy::resolve`'s env-var fallback layer
        // (api.rs::apply_env_var_fallbacks) — when the policy is at
        // its `Default::default()` (== `AutoW44_117 { min_distance:
        // 1.0 }`), the env vars promote it to `LegacyUniform4` or
        // `AutoW44_117 { min_distance: env }` BEFORE this call site
        // sees it. Explicit caller settings via `EncoderStrategy::
        // Custom` or `StrategyOverrides` win over the env-var; the
        // legacy "env-var always overrides" semantic ended with
        // Chunk F. See `apply_env_var_fallbacks` for the rationale.
        let epf_seed_policy = self.resolved_improvements.buttloop_epf_sharpness_seed;
        let w44_117_force_off = matches!(
            epf_seed_policy,
            crate::api::EpfSharpnessSeed::LegacyUniform4
        );

        // W44-120 distance gate: the W44-117 seed compute only fires at
        // `target_distance >= min_distance`. Default `1.0` (W44-120
        // bisect pick) closes the terminal e8/e9 d=0.8 SSIM2 -1.87
        // regression vs pre-W44-117. The threshold is read from the
        // resolved `EpfSharpnessSeed::AutoW44_117 { min_distance }`
        // variant — production default is 1.0 (Chunk A enum Default
        // impl) matching the const `W44_120_EPF_SEED_MIN_DISTANCE`.
        // For `LegacyUniform4` / `PerIterRecompute` variants the
        // distance gate logic is moot (the outer `w44_117_force_off`
        // already forces the legacy path under `LegacyUniform4`).
        let w44_120_min_distance = match epf_seed_policy {
            crate::api::EpfSharpnessSeed::AutoW44_117 { min_distance } => min_distance,
            _ => W44_120_EPF_SEED_MIN_DISTANCE,
        };
        let w44_120_distance_gate_passes = target_distance >= w44_120_min_distance;

        // W44-142 (2026-05-20): codec_wiki-class suppression sub-gate.
        //
        // Reads `self.zenanalyze_proxies` and the env-var opt-out. If the
        // proxies show a codec_wiki-class image (m3 ≥ 60 AND ed < 0.05)
        // AND target_distance is below the suppression cap (< 2.0), the
        // W44-117 sharpness map compute is skipped (= legacy uniform-4
        // seed) AND the W44-140 fade block is skipped. Closes the
        // codec_wiki d=1.2/1.6/1.8 SSIM2 regression cluster that the
        // W44-141 ledger refresh surfaced as a follow-on to W44-140.
        //
        // The sub-gate composes with the W44-118 `is_screenshot`
        // mask>95 gate (already passes for codec_wiki) and the W44-120
        // distance gate (`target_distance >= 1.0`); both are
        // load-bearing for the EPF seed mechanism in general.
        //
        // Photos cannot fire this gate: all CID22 photos have edge_density
        // ≥ 0.16 (textured), so even the colourful 1189261 (m3=98.84) is
        // correctly rejected by the ed sub-gate. Terminal-class screens
        // (text-only, low colourfulness) are rejected by the m3 sub-gate.
        //
        // Env override: `JXL_W44_142_SUPPRESS_DISABLE=1` opts out without
        // a rebuild (sweep harness use). When unset / `0` the gate fires
        // per the constants. Production default is `0` (enabled).
        #[cfg(feature = "std")]
        let env_w44_142_disable = std::env::var("JXL_W44_142_SUPPRESS_DISABLE")
            .ok()
            .as_deref()
            == Some("1");
        #[cfg(not(feature = "std"))]
        let env_w44_142_disable = false;
        #[cfg(feature = "std")]
        let env_w44_142_max_distance = std::env::var("JXL_W44_142_SUPPRESS_MAX_DISTANCE")
            .ok()
            .and_then(|s| s.parse::<f32>().ok());
        #[cfg(not(feature = "std"))]
        let env_w44_142_max_distance: Option<f32> = None;
        let w44_142_max_distance =
            env_w44_142_max_distance.unwrap_or(W44_142_EPF_SEED_SUPPRESS_MAX_DISTANCE);
        let w44_142_suppress_fires = !env_w44_142_disable
            && target_distance < w44_142_max_distance
            && self.zenanalyze_proxies.is_some_and(|p| {
                p.m3_colourfulness >= W44_142_EPF_SEED_SUPPRESS_M3_MIN
                    && p.edge_density < W44_142_EPF_SEED_SUPPRESS_EDGE_DENSITY_MAX
            });

        let use_chroma_prices = tuning.is_some_and(|cfg| cfg.use_chroma_price())
            && !self.profile.use_libjxl_wp_dc_quant
            && !self.uses_gradient_dc_quantization();
        let tuning_uniform_sharpness = tuning
            .and_then(|_| super::tuning_policy::use_uniform_epf(self.distance).then_some(7u8));
        let sharpness: Vec<u8> = if let Some(val) = tuning_uniform_sharpness {
            vec![val; num_blocks]
        } else if !w44_117_force_off
            && !w44_142_suppress_fires
            && w44_120_distance_gate_passes
            && initial_params.epf_iters > 0
            && self.profile.epf_dynamic_sharpness
            && let Some(m1x1) = mask1x1
            && m1x1.len() == padded_pixels
        {
            // Quantize the (post-W44-105-scale) quant_field_float to u8
            // using initial_params.inv_scale, matching the inner-seed
            // loop's iter-0 quantization step. The inner loop will
            // re-quantize per-iter via its own `current_params.inv_scale`;
            // this one-shot quantization is just to feed the seed
            // transform.
            let qf_vec = quantize_quant_field(quant_field_float, initial_params.inv_scale);

            // One-shot transform + quantize into `transform_out`. The
            // inner-seed loop will overwrite `transform_out` on its
            // first iter (via the same `transform_and_quantize_into`
            // call), so the scratch is correctly reused.
            //
            // We pass a mutable copy of `qf_vec` because
            // `transform_and_quantize_into` takes `&mut [u8]`; it
            // doesn't mutate the field for our shipped paths, but the
            // signature requires it.
            let mut qf_seed = qf_vec;
            self.transform_and_quantize_into_rdoq(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                initial_params,
                &mut qf_seed,
                cfl_map,
                ac_strategy,
                &mut transform_out,
                ac_rdoq,
                None,
            );
            if use_chroma_prices {
                super::quantize_wp::price_chroma_dc_group(
                    &mut transform_out.quant_dc,
                    &transform_out.float_dc,
                    xsize_blocks,
                    ysize_blocks,
                    initial_params.inv_dc_quant,
                    initial_params.dc_cfl_factors(),
                    initial_params.scale_dc,
                    initial_params.extra_dc_precision,
                );
            }

            // Call `compute_epf_sharpness` with the same `original_xyb`
            // (xyb_x/y/b is post-patches-subtraction xyb), quant_dc /
            // quant_ac from the one-shot transform, the seed
            // quant_field_u8, the precomputed mask, the initial
            // DistanceParams, the CFL map, the AC strategy map, and
            // `enable_gaborish`. Identical signature to the post-loop
            // call site in `encoder.rs::encode_inner`.
            super::epf::compute_epf_sharpness(
                [xyb_x, xyb_y, xyb_b],
                &transform_out.quant_dc,
                &transform_out.quant_ac,
                &qf_seed,
                m1x1,
                initial_params,
                cfl_map,
                ac_strategy,
                self.enable_gaborish,
                xsize_blocks,
                ysize_blocks,
                budget,
                self.resolved_improvements.dc_adaptive_smoothing,
                self.profile.quant_weights_libjxl,
                self.profile.dct_pass_order_libjxl,
            )?
        } else {
            // Legacy / fallback path: uniform sharpness=4 seed.
            // Byte-identical to every pre-W44-117 release.
            vec![4u8; num_blocks]
        };

        // W44-140: distance-aware linear blend between the W44-117
        // sharpness map and uniform-4 within the band
        // `[w44_120_min_distance, w44_140_fade_max]`. Closes the residual
        // terminal e8/e9 d=1.0-1.6 SSIM2 oscillations W44-120 documented
        // as out-of-scope for pure threshold tightening — net +1.124
        // SSIM2 across the cluster vs the pre-W44-140 always-100%-W44-117
        // path, byte-identical to pre-W44-140 main at all distances
        // outside the blend band.
        //
        // Active when (in addition to the W44-117 gate predicate above):
        //   - `target_distance < w44_140_fade_max` (above fade_max the
        //     weight clamps to 1 → no-op).
        //   - `w44_140_fade_max > w44_120_min_distance` (degenerate
        //     fade_max <= min_distance disables the blend — caller can
        //     set `JXL_W44_140_EPF_SEED_FADE_MAX=1.0` to opt out without
        //     a rebuild).
        //
        // Production default: `W44_140_EPF_SEED_FADE_MAX` = 1.5. Sweep
        // override: `JXL_W44_140_EPF_SEED_FADE_MAX=<f32>`.
        //
        // Blend formula (per-block):
        //   weight = clamp((target_distance - min_distance) /
        //                  (fade_max - min_distance), 0.0, 1.0)
        //   blended[i] = round(weight * sharpness[i] + (1 - weight) * 4)
        //
        // At `target_distance >= fade_max` weight = 1 → byte-identical
        // to pre-W44-140 main. At `target_distance == min_distance`
        // weight = 0 → uniform-4 (= LegacyUniform4 effective in this
        // band). Linear interp between.
        let mut sharpness = sharpness;
        if tuning_uniform_sharpness.is_none()
            && !w44_117_force_off
            && !w44_142_suppress_fires
            && w44_120_distance_gate_passes
            && initial_params.epf_iters > 0
            && self.profile.epf_dynamic_sharpness
        {
            #[cfg(feature = "std")]
            let env_fade_max = std::env::var("JXL_W44_140_EPF_SEED_FADE_MAX")
                .ok()
                .and_then(|s| s.parse::<f32>().ok());
            #[cfg(not(feature = "std"))]
            let env_fade_max: Option<f32> = None;
            let fade_max = env_fade_max.unwrap_or(W44_140_EPF_SEED_FADE_MAX);
            if fade_max > w44_120_min_distance && target_distance < fade_max {
                let span = fade_max - w44_120_min_distance;
                let weight = ((target_distance - w44_120_min_distance) / span).clamp(0.0, 1.0);
                if weight < 1.0 {
                    let inv_w = 1.0 - weight;
                    for v in sharpness.iter_mut() {
                        let blended = weight * (*v as f32) + inv_w * 4.0;
                        *v = blended.round().clamp(0.0, 7.0) as u8;
                    }
                }
            }
        }

        // Saturate at consumption to bound worst-case CPU even when the
        // caller skipped LossyConfig::validate (which would have rejected
        // values > MAX_QUANT_LOOP_ITERS with IterCountOutOfRange). Each
        // iteration runs a full butteraugli pipeline; capping prevents
        // a malicious or buggy caller from DoS-ing the encoder.
        //
        // W44-168: use the resolved iter count (`iters_override` or
        // `self.butteraugli_iters`) so Mode C TexturedExtend (0 → 2 at
        // e7) and Mode B SmoothSkip (iters - 1 at e8+) take effect.
        let iters = (resolved_iter_count.min(crate::api::MAX_QUANT_LOOP_ITERS)) as usize;
        // RFC#45 chunks 1 + 2 (tiers renumbered +1 by the 2026-08-29
        // ladder shift): e11/e12/e13 push butteraugli_iters to
        // 8/16/32 via the effort table (see effort.rs). The saturating
        // `.min()` above already bounds the loop; this debug-assert documents
        // the structural invariant so future effort levels can't sneak past
        // `MAX_QUANT_LOOP_ITERS` (= 32 after chunk 2) and underflow the
        // compare-only exit (`if iter == iters { break }` below).
        debug_assert!(
            iters <= crate::api::MAX_QUANT_LOOP_ITERS as usize,
            "butteraugli loop iters={} exceeds MAX_QUANT_LOOP_ITERS={} \
             (effort table must saturate at the cap)",
            iters,
            crate::api::MAX_QUANT_LOOP_ITERS,
        );

        // RFC#45 pick #1 chunk 3 — multi-seed butteraugli sweep.
        //
        // At e ≤ 9 the profile sets `lossy_search_seeds = 1` and the seed
        // table is `[LIBJXL_INIT_MUL]` (= 0.6) — bit-identical to the
        // single-seed libjxl `FindBestQuantization`. At e10/e11 we fan
        // out 2/4 different `kInitMul` values, run the full loop on a
        // clone of (`quant_field`, `quant_field_float`) per seed, then
        // pick the seed with the largest mean(`quant_field_float`)
        // (proxy for smallest encoded bytes — coarser quant produces
        // fewer non-zero AC coefficients and thus shorter Huffman/ANS
        // streams) whose final butteraugli score does not exceed
        // `K_BUTTERAUGLI_ACCEPT_FACTOR * target_distance`. If no seed
        // meets that bound (rare; usually means target_distance is so
        // small the loop didn't converge on any seed), the seed with
        // the smallest final score wins instead — the worst-case for
        // multi-seed is the same `final_score` as single-seed because
        // `init_mul_seeds[0]` is always `LIBJXL_INIT_MUL`.
        let seeds = if use_lagrangian {
            init_mul_seeds(1)
        } else {
            init_mul_seeds(self.profile.lossy_search_seeds)
        };

        // Snapshot the caller's starting buffers so each seed starts
        // from the SAME initial state (the caller hands us the post-AQ
        // float field; without snapshotting, seed N+1 would start from
        // seed N's post-loop field and the sweep would degenerate).
        let initial_qf_u8_snapshot = quant_field.to_vec();
        let initial_qf_float_snapshot = quant_field_float.to_vec();

        let mut outcomes: alloc::vec::Vec<SeedOutcome> =
            alloc::vec::Vec::with_capacity(seeds.len());

        // W44-118 Mode D probe: per-iter sharpness recompute (Option A
        // from W44-116 fix-shape menu). Env-gated; production default
        // (unset) preserves W44-117 Option B one-shot seed behaviour.
        // Cost: extra compute_epf_sharpness call per buttloop iter.
        #[cfg(feature = "std")]
        let w44_118_per_iter_sharpness =
            std::env::var("JXL_W44_118_PER_ITER_SHARPNESS").is_ok_and(|v| v == "1");
        #[cfg(not(feature = "std"))]
        let w44_118_per_iter_sharpness = false;

        // Mutable sharpness so the per-iter recompute (Mode D) can
        // overwrite. Default path never mutates it (Mode B reuses the
        // W44-117 one-shot seed verbatim).
        let mut sharpness_mut = sharpness;

        // W44-phase3-B1: backend handle is `&mut` inside the seed loop
        // because GPU backends need &mut self for kernel dispatch (and
        // for the host-side sRGB pack scratch buffer). The Option dance
        // matches the legacy `reference: Option<ButteraugliReference>`
        // semantics: VDP2 path = None, butteraugli path = Some(_).
        let mut backend = backend;

        // cvvdp-fork Phase 4 (2026-05-24): compute the metric-direction
        // target the inner seed loop will converge against. For the
        // butteraugli backend (production default OR cvvdp-loop feature
        // off OR `LossyConfig::cvvdp_loop` unset) this is the
        // butteraugli-direction `target_distance` verbatim → byte-identical
        // to pre-Phase-4 behaviour. For the cvvdp backend (opt-in via
        // `LossyConfig::with_cvvdp_loop(Some(true))`) this is the
        // cvvdp-direction target from `cvvdp_targets.rs`, so the inner
        // loop's `td > target` and `tile_dist / target` math lives in
        // the same units as the per-iter compare score (which the cvvdp
        // GPU backend already maps to butteraugli-direction `10 - JOD`).
        //
        // Routing match: `cvvdp_loop` was resolved at API entry via
        // `LossyConfig::resolve_cvvdp_loop` and propagated to
        // `VarDctEncoder.cvvdp_loop`. The flag-on path here only fires
        // when (a) the field is true AND (b) we're not on the VDP2
        // branch (VDP2-lite is a separate metric) AND (c) the feature
        // is compiled in. Outside the feature, `cvvdp_loop` defaults to
        // `false` per the `VarDctEncoder::default()` initialiser, so
        // the branch is dead-code-eliminated.
        // zensim-fork Phase 4 (2026-05-25): metric-target dispatch is
        // now 3-way. Precedence (matches the
        // `propagate_resolved_metric_to_encoder` dispatch invariant at
        // metric backend construction): zensim > cvvdp > butteraugli.
        // The flag-on branches only fire when (a) the corresponding
        // field is true on `VarDctEncoder` AND (b) we're not on the
        // VDP2 branch (VDP2-lite is a separate metric) AND (c) the
        // feature is compiled in. Outside any feature, the matching
        // field defaults to `false` per the
        // `VarDctEncoder::default()` initialiser, so the branch is
        // dead-code-eliminated.
        // Phase 1 of RFC `docs/RFC_BUTTERAUGLI_TARGET_SYMMETRY.md`
        // (2026-05-26): closes the implicit-identity gap in
        // `with_perceptual_target_score`.
        //
        // Pre-Phase-1: the `target_score` field on
        // `LossyConfig::perceptual_target_score` was stored on the
        // config + plumbed through `MetricSelection.target_score` and
        // then DROPPED at `perceptual_backend.rs::construct_backend`
        // (the `let _ = selection.target_score;` no-op binding). The
        // dispatch below never consulted it; all three metric arms
        // returned a forward-direction `distance → score` lookup
        // (cvvdp/zensim) or the identity (butteraugli).
        //
        // Phase 1: when the caller opts in via
        // `LossyConfig::with_perceptual_target_score(Some(s))`:
        // - butteraugli: invert via the new `butteraugli_targets.rs`
        //   table (`score → effective_distance`). The buttloop's
        //   `accept_bound = K_BUTTERAUGLI_ACCEPT_FACTOR * effective_distance`
        //   then drives convergence to approximately the requested
        //   butter score (corpus-median calibration; per-image
        //   variance per RFC §1.3).
        // - cvvdp: use the caller's `target_score` DIRECTLY as the
        //   metric-native convergence target — bypasses the forward
        //   distance-table because the caller already supplied a
        //   cvvdp-direction score.
        // - zensim: same as cvvdp — use the caller's score directly
        //   as the zensim butter-direction convergence target.
        //
        // EncoderStrategy::Libjxl strict-parity invariant: the
        // resolver `LossyConfig::resolve_perceptual_target_score`
        // forces `None` for Libjxl, so `self.perceptual_target_score`
        // is always `None` on that path (target_score override is
        // silently dropped, preserving the W44-126 byte-lock).
        //
        // Default `perceptual_target_score = None` falls through to
        // the existing forward-direction arm, preserving hash-locks
        // 36/36 byte-identical.
        #[cfg(feature = "butteraugli-loop")]
        let caller_target_score = self.perceptual_target_score;
        #[cfg(not(feature = "butteraugli-loop"))]
        let caller_target_score: Option<f32> = None;

        #[allow(unused_labels)]
        let effective_metric_target_distance: f32 = 'lookup: {
            if let Some(override_target) = backend_target_override {
                break 'lookup override_target;
            }
            #[cfg(any(feature = "zensim-loop", feature = "zensim-loop-gpu"))]
            {
                if self.zensim_loop && !use_vdp2 {
                    // Phase 1: caller-supplied score is in zensim
                    // butter-direction (already metric-native);
                    // bypass the forward table. NaN-guard: fall back
                    // to the seed table if the caller's value is
                    // non-finite or non-positive.
                    if let Some(score) = caller_target_score
                        && score.is_finite()
                        && score > 0.0
                    {
                        break 'lookup score;
                    }
                    break 'lookup super::zensim_targets::zensim_target_score_for_distance(
                        target_distance,
                    );
                }
            }
            #[cfg(feature = "cvvdp-loop")]
            {
                if self.cvvdp_loop && !use_vdp2 {
                    // Phase 1: caller-supplied score is in cvvdp
                    // butter-direction (`10 - JOD`, smaller=better);
                    // bypass the forward distance-table. NaN-guard:
                    // fall back to the per-display table on
                    // non-finite / non-positive values.
                    if let Some(score) = caller_target_score
                        && score.is_finite()
                        && score > 0.0
                    {
                        break 'lookup score;
                    }
                    // Phase 1 display-config backfill (2026-05-25): route
                    // through the per-display lookup. `self.target_display`
                    // is populated by `propagate_resolved_metric_to_encoder`
                    // from `LossyConfig::resolve_target_display` (which
                    // already applied the EncoderStrategy::Libjxl
                    // strict-parity short-circuit). Default
                    // `DisplayConfig::WebSdr80` keeps the lookup byte-
                    // identical to the pre-Phase-1 single-table path.
                    break 'lookup
                        super::cvvdp_targets::cvvdp_target_score_for_distance_and_display(
                            target_distance,
                            self.target_display,
                        );
                }
            }
            #[cfg(not(any(
                feature = "zensim-loop",
                feature = "zensim-loop-gpu",
                feature = "cvvdp-loop"
            )))]
            {
                let _ = use_vdp2; // silence unused on no-feature builds
            }
            // Butteraugli arm — Phase 1 inverts via
            // `butteraugli_targets::butteraugli_effective_distance_for_target_score`
            // when the caller opts in. Default `None` preserves the
            // pre-Phase-1 identity arm (`effective_distance == target_distance`).
            #[cfg(feature = "butteraugli-loop")]
            if let Some(score) = caller_target_score {
                break 'lookup
                    super::butteraugli_targets::butteraugli_effective_distance_for_target_score(
                        score,
                    );
            }
            target_distance
        };

        let external_metric_none = {
            #[cfg(feature = "__external_metric")]
            {
                self.external_metric.is_none()
            }
            #[cfg(not(feature = "__external_metric"))]
            {
                true
            }
        };
        let share_second = tuning.is_some()
            && self.profile.effort >= 8
            && self.profile.decoding_speed_tier == 0
            && !self.profile.dct_pass_order_libjxl
            && !self.profile.quant_weights_libjxl
            && seeds.len() >= 2
            && iters >= 2
            && stop.is_none()
            && !use_vdp2
            && !w44_118_per_iter_sharpness
            && self.loop_trace.is_none()
            && external_metric_none
            && !self.is_grayscale
            && !self.bit_depth_16
            && self.bits_per_sample_override.is_none_or(|bits| bits == 8)
            && self.source_bit_depth.is_none()
            && self.source_gamma.is_none()
            && self.icc_profile.is_none()
            && self.color_encoding.as_ref().is_none_or(|ce| ce.is_srgb())
            && budget.is_none_or(|b| {
                b.cap() >= crate::api::Limits::DEFAULT_MAX_MEMORY_BYTES && !b.is_fallible()
            })
            && backend
                .as_deref()
                .is_some_and(|b| b.name() == "cpu" && b.supports_fixed_point_stop())
            && !self.gpu_butteraugli
            && !self.cvvdp_loop
            && !self.zensim_loop
            && !self.use_lf_frame
            && self.perceptual_target_score.is_none()
            && self.intensity_target.to_bits() == 255.0_f32.to_bits()
            && [
                &CUR_POW_X1000_LOW,
                &CUR_POW_X1000_HIGH,
                &MAX_INCREASE_X1000_LOW,
                &MAX_INCREASE_X1000_HIGH,
                &MAX_INCREASE_X1000_HIGH_SCREENSHOT,
            ]
            .iter()
            .all(|knob| knob.load(Ordering::Relaxed) == i32::MIN)
            && DISTANCE_SPLIT_X1000.load(Ordering::Relaxed) == 2000
            && FIXPOINT_STOP.load(Ordering::Relaxed)
            && !cfg!(any(
                feature = "__internal_recon_hook",
                feature = "__env_var_diagnostics",
                feature = "debug-rect",
                feature = "debug-tokens",
                feature = "debug-dc",
                feature = "debug-ac-strategy",
                feature = "debug-w44-65",
                feature = "profile-phases",
                feature = "trace-bitstream",
                feature = "investigate-adjust-quant-block-ac",
                feature = "tuning-override"
            ))
            && num_blocks > 0
            && num_blocks <= padded_pixels
            && tile_dist.len() == num_blocks;
        let mut initial_qf_float_snapshot = initial_qf_float_snapshot;
        let mut first_round_score: Option<f64> = None;
        let mut second_round: Option<RoundOneObservation> = None;
        #[cfg(all(feature = "__external_metric", feature = "std"))]
        let stock_share_first_round = tuning.is_none()
            && self.profile.effort == 13
            && self.profile.decoding_speed_tier == 0
            && !self.profile.dct_pass_order_libjxl
            && !self.profile.quant_weights_libjxl
            && seeds.len() == 4
            && iters == 32
            && stop.is_none()
            && !use_vdp2
            && !w44_118_per_iter_sharpness
            && self.loop_trace.is_none()
            && self.external_metric.is_none()
            && !self.is_grayscale
            && !self.bit_depth_16
            && self.bits_per_sample_override.is_none_or(|bits| bits == 8)
            && self.source_bit_depth.is_none()
            && self.source_gamma.is_none()
            && self.icc_profile.is_none()
            && self.color_encoding.as_ref().is_none_or(|ce| ce.is_srgb())
            && budget.is_none_or(|b| {
                b.cap() == crate::api::Limits::DEFAULT_MAX_MEMORY_BYTES && !b.is_fallible()
            })
            && backend
                .as_deref()
                .is_some_and(|b| b.name() == "cpu" && b.supports_fixed_point_stop())
            && !cfg!(any(
                feature = "__internal_recon_hook",
                feature = "__env_var_diagnostics",
                feature = "debug-rect",
                feature = "debug-tokens",
                feature = "debug-dc",
                feature = "debug-ac-strategy",
                feature = "debug-w44-65",
                feature = "profile-phases",
                feature = "trace-bitstream"
            ))
            && std::env::var("IMAZEN_JXLRDO_E13_PREFIX").as_deref() == Ok("shared-first-v1")
            && !std::env::vars_os().any(|(key, _)| {
                let key = key.as_encoded_bytes();
                key.starts_with(b"JXL_")
                    || key.starts_with(b"__JXL_")
                    || key.starts_with(b"ZENJXL_")
            });
        #[cfg(not(all(feature = "__external_metric", feature = "std")))]
        let stock_share_first_round = false;
        let share_first_round = share_second || stock_share_first_round;

        let goal_control = native_goal_study::GoalControl::selected(
            self.profile.effort == 12
                && self.profile.decoding_speed_tier == 0
                && !self.profile.dct_pass_order_libjxl
                && !self.profile.quant_weights_libjxl
                && backend.as_deref().is_some_and(|b| b.name() == "external"),
        );
        for &k_init_mul in seeds {
            // Restore starting state for this seed (skipped on seed 0 because
            // quant_field/quant_field_float already hold it, but cheap enough
            // to always do for clarity).
            quant_field.copy_from_slice(&initial_qf_u8_snapshot);
            quant_field_float.copy_from_slice(&initial_qf_float_snapshot);

            let outcome = self.butteraugli_refine_quant_field_inner_seed(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                padded_height,
                xsize_blocks,
                ysize_blocks,
                initial_params,
                quant_field,
                quant_field_float,
                initial_quant_field_float,
                cfl_map,
                ac_strategy,
                patches_data,
                splines_data,
                backend.as_deref_mut(),
                linear_rgb,
                width,
                height,
                use_vdp2,
                vdp2_intensity_target,
                qf_lower,
                qf_higher,
                &mut sharpness_mut,
                &mut tile_dist,
                &mut recon_r,
                &mut recon_g,
                &mut recon_b,
                &mut transform_out,
                iters,
                k_init_mul,
                is_screenshot,
                w44_118_per_iter_sharpness,
                mask1x1,
                // cvvdp-fork Phase 4: metric-direction target for the
                // inner loop's bad-block + accept-bound + diff_raw math.
                effective_metric_target_distance,
                ac_rdoq,
                use_chroma_prices,
                goal_control,
                seeds.len() > 1,
                stop,
                (share_first_round
                    && (outcomes.is_empty()
                        || if share_second {
                            second_round.is_some()
                        } else {
                            first_round_score.is_some()
                        }))
                .then_some(SharedFirstRound {
                    next_field: &mut initial_qf_float_snapshot,
                    score: &mut first_round_score,
                    second: share_second.then_some(&mut second_round),
                }),
            )?;
            outcomes.push(outcome);
        }

        // Pick the winner. Selection rule:
        //   1. Prefer seeds with final_score <= K_BUTTERAUGLI_ACCEPT_FACTOR * target.
        //   2. Among those, pick the largest mean_qf (proxy for smallest bytes).
        //   3. If none meet bound, pick the smallest final_score (degenerates
        //      to single-seed worst-case because seed 0 = LIBJXL_INIT_MUL).
        //
        // cvvdp-fork Phase 4 (2026-05-24): the accept-bound multiplies
        // the effective METRIC target (cvvdp-direction when the cvvdp
        // backend is active, butteraugli-direction otherwise). The
        // butteraugli case is byte-identical to pre-Phase-4 because
        // `effective_metric_target_distance == target_distance` then.
        let accept_bound = K_BUTTERAUGLI_ACCEPT_FACTOR * effective_metric_target_distance as f64;
        let winner_idx = {
            let qualifying: alloc::vec::Vec<usize> = (0..outcomes.len())
                .filter(|&i| outcomes[i].final_score <= accept_bound)
                .collect();
            if !qualifying.is_empty() {
                qualifying
                    .into_iter()
                    .max_by(|&a, &b| outcomes[a].mean_qf.total_cmp(&outcomes[b].mean_qf))
                    .expect("non-empty by filter")
            } else {
                (0..outcomes.len())
                    .min_by(|&a, &b| outcomes[a].final_score.total_cmp(&outcomes[b].final_score))
                    .unwrap_or(0)
            }
        };

        #[cfg(all(feature = "__external_metric", feature = "std"))]
        let winner_idx = if self.profile.effort == 13
            && self.profile.decoding_speed_tier == 0
            && !self.profile.dct_pass_order_libjxl
            && !self.profile.quant_weights_libjxl
            && outcomes.len() == 4
            && backend.as_deref().is_some_and(|b| b.name() == "cpu")
        {
            std::env::var("IMAZEN_JXLRDO_E13_SEED").map_or(winner_idx, |arm| {
                let terminal =
                    core::array::from_fn(|i| (outcomes[i].final_score, outcomes[i].mean_qf));
                seed_choice_study::select(&arm, &terminal, winner_idx, accept_bound)
            })
        } else {
            winner_idx
        };

        let winner_idx = if goal_control.nearest_goal {
            native_goal_study::choose(
                winner_idx,
                outcomes
                    .iter()
                    .enumerate()
                    .map(|(i, outcome)| (i, outcome.final_score, outcome.mean_qf)),
                f64::from(effective_metric_target_distance),
            )
        } else {
            winner_idx
        };

        // Emit a one-line debug summary of all seeds so post-hoc analysis
        // can spot when the picker is consistently choosing non-default
        // seeds (signal that the libjxl default `kInitMul=0.6` is
        // sub-optimal on this image / distance combination). The
        // `summary` is only formatted when the `debug-rect` feature
        // is enabled — without it the macro `if false {}` gate drops
        // the whole arm.
        #[cfg(feature = "debug-rect")]
        let summary: alloc::string::String = {
            use alloc::string::String;
            let mut s = String::new();
            for (i, o) in outcomes.iter().enumerate() {
                if i > 0 {
                    s.push(' ');
                }
                let marker = if i == winner_idx { "*" } else { "" };
                s.push_str(&alloc::format!(
                    "[{marker}{i} k={:.2} bfly={:.3} qf_mean={:.4}]",
                    o.k_init_mul,
                    o.final_score,
                    o.mean_qf
                ));
            }
            s
        };
        #[cfg(not(feature = "debug-rect"))]
        let summary = "";
        debug_rect!(
            "bfly/seeds",
            0,
            0,
            width,
            height,
            "n={} winner={} accept<={:.3} {}",
            outcomes.len(),
            winner_idx,
            accept_bound,
            summary,
        );

        // Shed transient evaluation scratch (pyramids, diffmap pools) once
        // the refinement loop finishes, lowering Peak RSS before entropy coding.
        if let Some(b) = backend.as_deref_mut() {
            b.release_scratch();
        }

        // Promote winner into the caller's mutable buffers.
        let winner = outcomes.swap_remove(winner_idx);
        quant_field.copy_from_slice(&winner.quant_field);
        quant_field_float.copy_from_slice(&winner.quant_field_float);
        Ok(winner.params)
    }

    /// Inner per-seed body of the butteraugli quantization loop.
    /// Runs up to `iters + 1` iterations on the supplied
    /// `quant_field_float` (and the matching u8 `quant_field`) and
    /// returns the resulting [`SeedOutcome`].
    ///
    /// `k_init_mul` selects the basin: it scales the iter-1 pullback
    /// toward `initial_quant_field_float` (libjxl uses 0.6;
    /// [`init_mul_seeds`] returns other values for the multi-seed
    /// sweep at e10/e11). Buffers (`tile_dist`, `recon_*`,
    /// `transform_out`) are re-used between seeds — the caller is
    /// responsible for resetting `quant_field`/`quant_field_float`
    /// between calls (each seed starts from the same initial state).
    #[cfg(feature = "butteraugli-loop")]
    #[allow(clippy::too_many_arguments)]
    fn butteraugli_refine_quant_field_inner_seed(
        &self,
        xyb_x: &[f32],
        xyb_y: &[f32],
        xyb_b: &[f32],
        padded_width: usize,
        padded_height: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        initial_params: &DistanceParams,
        quant_field: &mut [u8],
        quant_field_float: &mut [f32],
        initial_quant_field_float: &[f32],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        patches_data: Option<&super::patches::PatchesData>,
        splines_data: Option<&super::splines::SplinesData>,
        // `Some(backend)` for the butteraugli path (chunk-1 default).
        // `None` for the VDP2-lite path (chunk-2 opt-in via
        // `HdrLoss::Vdp2`) — the metric reads `ref_r/g/b` directly.
        // W44-phase3-B1: pluggable backend trait — CPU (default) or GPU
        // (opt-in via `LossyConfig::with_gpu_butteraugli` + cargo feature
        // `gpu-butteraugli`). The CPU backend wraps the same
        // `ButteraugliReference::compare_linear_planar` call the pre-
        // W44-phase3-B1 code used inline. Explicit lifetime: bound to
        // `'_` (= the call's lifetime) so the borrow checker doesn't
        // promote the trait-object lifetime to `'static`.
        backend: Option<&mut (dyn super::perceptual_backend::PerceptualBackend + '_)>,
        // Planar linear-RGB reference planes (always populated by the
        // top-level call). Sized `width × height` with stride = width.
        // Tightly-interleaved linear-RGB reference (the encoder's
        // `linear_rgb`). Only the VDP2-lite path reads it, per-iter via
        // `compare_vdp2_interleaved`; the butteraugli path uses the
        // backend's own cached reference and ignores this. Passing it
        // interleaved lets the caller skip materializing 3 planar
        // reference planes (~144 MB at 12 MP).
        ref_interleaved: &[f32],
        // Logical image extent. Distinct from `padded_width`/`padded_height`
        // (which describe the reconstruction buffer's row stride).
        width: usize,
        height: usize,
        // EX-J11 chunk 2: select the perceptual metric.
        use_vdp2: bool,
        // VDP2-lite display-luminance target in cd/m². Unused on the
        // butteraugli path (which dispatches `intensity_target` on the
        // encoded TF — 80 for SDR, metadata `intensity_target` for
        // PQ/HLG; see `libjxl_butteraugli_intensity_target`).
        vdp2_intensity_target: f32,
        qf_lower: f32,
        qf_higher: f32,
        sharpness: &mut [u8],
        tile_dist: &mut [f32],
        recon_r: &mut [f32],
        recon_g: &mut [f32],
        recon_b: &mut [f32],
        transform_out: &mut super::transform::TransformOutput,
        iters: usize,
        k_init_mul: f64,
        // W39-2 (WF3 fix): plumbed from
        // [`Self::butteraugli_refine_quant_field`] so the inner loop's
        // per-iter `resolved_max_increase_with_class` can pick the
        // screenshot HIGH cap when content was classified as
        // screenshot. `false` (default for photo / unknown) is
        // byte-identical to pre-W39-2 behaviour.
        is_screenshot: bool,
        // W44-118 Mode D bisection: when true AND mask1x1 is Some,
        // recompute sharpness per-iter using the current transform_out
        // (post-iter-quantize) instead of reusing the W44-117 one-shot
        // seed. Env-gated; production default false.
        w44_118_per_iter_sharpness: bool,
        mask1x1: Option<&[f32]>,
        // cvvdp-fork Phase 4 (2026-05-24): the "metric-direction"
        // convergence target this seed uses for the per-block
        // `td > effective_metric_target_distance` filter, the
        // `tile_dist / effective_metric_target_distance` per-block bump
        // ratio, and the picker's `K_BUTTERAUGLI_ACCEPT_FACTOR *
        // effective_metric_target_distance` accept bound. When the
        // active backend is butteraugli (production default), the
        // caller passes `target_distance` here verbatim and behaviour
        // is byte-identical to pre-Phase-4. When the cvvdp backend is
        // active, the caller passes the cvvdp-direction target read
        // from `super::cvvdp_targets::cvvdp_target_score_for_distance`,
        // so the comparison surface for `iter_score`, `tile_dist`, and
        // `accept_bound` all live in the same units. The bitstream
        // `target_distance` (consumed by `DistanceParams::compute_from_quant_field`)
        // is NOT remapped — that's the quality target encoded into the
        // file, not the metric target. See
        // `docs/archive/RFC_CVVDP_PHASE4_BRIEF.md` Step 4.
        effective_metric_target_distance: f32,
        ac_rdoq: Option<super::tuning_policy::AcRdoqConfig>,
        use_chroma_prices: bool,
        goal_control: native_goal_study::GoalControl,
        multi_seed: bool,
        // Cooperative cancellation token, polled once per butteraugli iteration.
        stop: Option<&dyn enough::Stop>,
        mut first_round: Option<SharedFirstRound<'_>>,
    ) -> Result<SeedOutcome> {
        use super::epf;
        use super::reconstruct::{reconstruct_xyb, xyb_to_linear_rgb_planar};

        let target_distance = self.distance;
        // cvvdp-fork Phase 4: cached alias for the three metric-axis
        // sites below. The bitstream-quality `target_distance` is read
        // separately (it goes into DistanceParams + rate-control math
        // and stays butteraugli-direction always).
        let effective_metric_target_distance: f32 = effective_metric_target_distance;
        let num_blocks = xsize_blocks * ysize_blocks;
        let padded_pixels = padded_width * padded_height;
        debug_assert_eq!(ref_interleaved.len(), width * height * 3);
        debug_assert!(use_vdp2 == backend.is_none());
        // Re-bind as mutable Option for in-loop re-borrowing. Each iter
        // takes `backend.as_deref_mut()` so the compare call doesn't
        // consume the outer Option.
        let mut backend = backend;
        debug_assert_eq!(padded_pixels, recon_r.len());
        let mut current_params;
        // Score from the final compare-only iteration (i == iters).
        // `INFINITY` until first compare succeeds — propagates to picker
        // selection: any seed that failed every compare is unselectable
        // unless every seed failed.
        let mut last_score: f64 = f64::INFINITY;

        let use_lagrangian = backend
            .as_deref()
            .is_some_and(|b| b.uses_lagrangian_steering());

        // Only the native Standard path uses the plain DC quantizer in both
        // the loop and the final encode. A post-loop DC check must preserve
        // that pairing.
        let retry_terminal_dc = !use_lagrangian
            && !self.libjxl_compat_exact
            && !self.resolved_improvements.dc_encode_libjxl_parity
            && self.lossy_tuning == crate::api::LossyTuning::Standard
            && !initial_params.fixed_quantizer
            && !self.use_lf_frame
            && !self.profile.use_libjxl_wp_dc_quant
            && backend
                .as_deref()
                .is_some_and(|b| b.supports_terminal_dc_retry());
        let accept_bound =
            K_BUTTERAUGLI_ACCEPT_FACTOR * f64::from(effective_metric_target_distance);
        let mut terminal_params: Option<DistanceParams> = None;
        let mut terminal_dc_cand: Option<i32> = None;
        let mut lagrangian_state = use_lagrangian
            .then(|| LagrangianLoopState::new(num_blocks, self.perceptual_target_score));

        // B7a (W44-phase3-B7, 2026-05-23): persistent diffmap Vec reused
        // across iters. The CPU + GPU backends fill this in-place via
        // `compare_with_reference`'s `diffmap_out` parameter, eliminating
        // the ~width*height*4 B/iter fresh allocation the prior
        // `BackendCompareResult { diffmap: Vec<f32> }` path produced.
        let mut diffmap_vec: alloc::vec::Vec<f32> = alloc::vec::Vec::new();
        // The field the current iteration encoded, kept for the
        // fixed-point check after Step 8.
        let fixpoint_stop = !use_lagrangian
            && FIXPOINT_STOP.load(Ordering::Relaxed)
            && backend
                .as_deref()
                .is_some_and(|b| b.supports_fixed_point_stop());
        // The recon-hook captures key on `iter == iters` (or every iter),
        // so they keep the full schedule.
        #[cfg(feature = "__internal_recon_hook")]
        let fixpoint_stop = fixpoint_stop
            && !recon_hook::capture_enabled()
            && !recon_hook::steps_capture_enabled()
            && !recon_hook::all_iters_enabled();
        let mut encoded_qf: alloc::vec::Vec<f32> = alloc::vec::Vec::new();

        // The iteration-0/1 good-block exponent: libjxl's per-regime
        // default unless the `buttloop_good_block_pow` gate is on.
        let good_block_pow = self
            .resolved_improvements
            .buttloop_good_block_pow
            .then(|| zenjxl_good_block_pow(self.zenanalyze_proxies.as_ref()));

        // Both physical and replayed observations use the current seed's update.
        let update_field = |iter: usize,
                            quant_field_float: &mut [f32],
                            tile_dist: &[f32],
                            inv_global_scale: f32,
                            quantizer_scale: f32,
                            loss: f64| {
            let mean_before = if goal_control.signed_field {
                mean_qf_float(quant_field_float)
            } else {
                0.0
            };
            const K_ORIGINAL_COMPARISON_ROUND: usize = 1;
            if iter == K_ORIGINAL_COMPARISON_ROUND {
                let k_one_minus_init_mul = 1.0 - k_init_mul;
                for bi in 0..num_blocks {
                    let init_qf = initial_quant_field_float[bi] as f64;
                    let cur_qf = quant_field_float[bi] as f64;
                    let clamp_val = k_one_minus_init_mul * cur_qf + k_init_mul * init_qf;
                    if cur_qf < clamp_val {
                        let mut v = clamp_val as f32;
                        if v > qf_higher {
                            v = qf_higher;
                        }
                        if v < qf_lower {
                            v = qf_lower;
                        }
                        quant_field_float[bi] = v;
                    }
                }
            }

            let cur_pow: f64 = resolved_cur_pow_with(iter, target_distance as f64, good_block_pow);
            let max_increase: f64 =
                resolved_max_increase_with_class(target_distance as f64, is_screenshot);

            if cur_pow == 0.0 {
                adjust_late_quant_field(
                    &mut quant_field_float[..num_blocks],
                    tile_dist,
                    effective_metric_target_distance,
                    max_increase,
                    inv_global_scale,
                    quantizer_scale,
                    qf_lower,
                    qf_higher,
                );
            } else {
                for bi in 0..num_blocks {
                    assert!(
                        tile_dist[bi].is_finite(),
                        "butteraugli loop: non-finite tile_dist[{bi}] = {}",
                        tile_dist[bi]
                    );
                    assert!(
                        quant_field_float[bi].is_finite(),
                        "butteraugli loop: non-finite quant_field_float[{bi}] = {}",
                        quant_field_float[bi]
                    );
                    let diff_raw = tile_dist[bi] / effective_metric_target_distance;
                    let diff = diff_raw.min(max_increase as f32);
                    if diff <= 1.0 {
                        assert!(
                            diff.is_finite(),
                            "perceptual loop: non-finite diff = {diff} (tile_dist={}, effective_metric_target={effective_metric_target_distance})",
                            tile_dist[bi]
                        );
                        let safe_diff = diff.max(0.0) as f64;
                        let factor = safe_diff.powf(cur_pow) as f32;
                        assert!(
                            factor.is_finite(),
                            "butteraugli loop: non-finite powf factor diff={diff} pow={cur_pow}"
                        );
                        quant_field_float[bi] *= factor;
                    } else {
                        let old = quant_field_float[bi];
                        quant_field_float[bi] = old * diff;
                        let qf_old = (old * inv_global_scale + 0.5).floor() as i32;
                        let qf_new =
                            (quant_field_float[bi] * inv_global_scale + 0.5).floor() as i32;
                        if qf_old == qf_new {
                            quant_field_float[bi] = old + quantizer_scale;
                        }
                    }
                    quant_field_float[bi] = quant_field_float[bi].clamp(qf_lower, qf_higher);
                }
            }
            if goal_control.signed_field
                && let Some(factor) = native_goal_study::correction(
                    mean_before,
                    mean_qf_float(quant_field_float),
                    loss,
                    f64::from(effective_metric_target_distance),
                )
            {
                for qf in quant_field_float {
                    *qf = (*qf * factor).clamp(qf_lower, qf_higher);
                }
            }
        };

        let reconstruct_to_linear = |transform_out: &super::transform::TransformOutput,
                                     params: &DistanceParams,
                                     quant_field: &[u8],
                                     sharpness: &[u8],
                                     recon_r: &mut [f32],
                                     recon_g: &mut [f32],
                                     recon_b: &mut [f32],
                                     #[cfg(feature = "__internal_recon_hook")]
                                     capture_steps: bool|
         -> Result<[alloc::vec::Vec<f32>; 3]> {
            let mut planes = reconstruct_xyb(
                &transform_out.quant_dc,
                &transform_out.quant_ac,
                params,
                quant_field,
                cfl_map,
                ac_strategy,
                xsize_blocks,
                ysize_blocks,
                self.resolved_improvements.dc_adaptive_smoothing,
                self.profile.quant_weights_libjxl,
                self.profile.dct_pass_order_libjxl,
            );
            #[cfg(feature = "__internal_recon_hook")]
            let step_after_recon = capture_steps.then(|| recon_hook::Xyb {
                x: planes[0].clone(),
                y: planes[1].clone(),
                b: planes[2].clone(),
            });
            if self.enable_gaborish {
                super::reconstruct::gab_smooth_visible(
                    &mut planes,
                    padded_width,
                    padded_height,
                    width,
                    height,
                );
            }
            #[cfg(feature = "__internal_recon_hook")]
            let step_after_gab = (capture_steps && self.enable_gaborish).then(|| recon_hook::Xyb {
                x: planes[0].clone(),
                y: planes[1].clone(),
                b: planes[2].clone(),
            });
            if params.epf_iters > 0 {
                epf::apply_epf_with_sigma(
                    &mut planes,
                    quant_field,
                    sharpness,
                    params.scale,
                    params.epf_iters,
                    xsize_blocks,
                    ysize_blocks,
                    padded_width,
                    padded_height,
                    ac_strategy,
                    (width, height),
                    self.budget.as_ref(),
                    params.epf_sigma,
                )?;
            }
            #[cfg(feature = "__internal_recon_hook")]
            let step_after_epf = (capture_steps && params.epf_iters > 0).then(|| recon_hook::Xyb {
                x: planes[0].clone(),
                y: planes[1].clone(),
                b: planes[2].clone(),
            });
            if let Some(pd) = patches_data {
                super::patches::add_patches(&mut planes, padded_width, pd, self.distance);
            }
            #[cfg(feature = "__internal_recon_hook")]
            let step_after_patches =
                (capture_steps && patches_data.is_some()).then(|| recon_hook::Xyb {
                    x: planes[0].clone(),
                    y: planes[1].clone(),
                    b: planes[2].clone(),
                });
            if let Some(sd) = splines_data {
                super::splines::add_splines(&mut planes, padded_width, width, height, sd);
            }
            #[cfg(feature = "__internal_recon_hook")]
            let step_after_splines =
                (capture_steps && splines_data.is_some()).then(|| recon_hook::Xyb {
                    x: planes[0].clone(),
                    y: planes[1].clone(),
                    b: planes[2].clone(),
                });
            #[cfg(feature = "__internal_recon_hook")]
            if let Some(after_recon_xyb) = step_after_recon {
                recon_hook::store_steps(recon_hook::StepXyb {
                    padded_width,
                    padded_height,
                    width,
                    height,
                    after_recon_xyb,
                    after_gab: step_after_gab,
                    after_epf: step_after_epf,
                    after_patches: step_after_patches,
                    after_splines: step_after_splines,
                });
            }
            xyb_to_linear_rgb_planar(
                &planes[0],
                &planes[1],
                &planes[2],
                recon_r,
                recon_g,
                recon_b,
                padded_pixels,
            );
            super::reconstruct::normalize_metric_rgb(
                [recon_r, recon_g, recon_b],
                width,
                height,
                padded_width,
                self.intensity_target,
            );
            Ok(planes)
        };

        // Schedule iters+1 passes (matching libjxl: the last is compare-only).
        // i=0..iters-1: SetQuantField + roundtrip + compare + adjust
        // i=iters: SetQuantField + roundtrip + compare
        for iter in 0..=iters {
            // Cooperative cancellation checkpoint, per butteraugli iteration —
            // this loop (a full reconstruct + metric compare per iter) is the
            // slowest VarDCT phase at effort 8+. Byte-identical under an
            // `Unstoppable` token / `None`.
            if let Some(s) = stop {
                s.check().map_err(|_| crate::error::Error::Cancelled)?;
            }
            if iter == 0
                && let Some(score) = first_round.as_ref().and_then(|state| *state.score)
            {
                last_score = score;
                continue;
            }
            let saved_round_one = first_round
                .as_ref()
                .and_then(|state| state.second.as_deref())
                .copied()
                .flatten();
            if iter == 1
                && let Some(saved) = saved_round_one
            {
                last_score = saved.score;
                update_field(
                    iter,
                    quant_field_float,
                    tile_dist,
                    saved.inv_scale,
                    saved.scale,
                    saved.score,
                );
                continue;
            }
            // Step 1: SetQuantField — recompute global_scale from float field,
            // then convert float → u8.
            // (libjxl: quantizer.SetQuantField(initial_quant_dc, quant_field, &raw_quant_field))
            current_params = initial_params.with_quant_field(quant_field_float);

            let traced_qf = self.loop_trace.as_ref().map(|_| quant_field_float.to_vec());

            // Convert float → u8 with current params' inv_scale
            // (libjxl: SetQuantFieldRect: ClampVal(row_qf[x] * inv_global_scale_ + 0.5f, 1, 255))
            let qf_vec = quantize_quant_field(quant_field_float, current_params.inv_scale);
            quant_field.copy_from_slice(&qf_vec);
            // Step 2: Transform and quantize with current params.
            // `transform_out` is `&mut TransformOutput` from our caller;
            // the helper wants `&mut TransformOutput` too, so reborrow.
            self.transform_and_quantize_into_rdoq(
                xyb_x,
                xyb_y,
                xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                &current_params,
                quant_field,
                cfl_map,
                ac_strategy,
                &mut *transform_out,
                ac_rdoq,
                None,
            );

            // W45-RECON (2026-09-22): feed the post-QuantizeWP DC values
            // into the per-iter reconstruction. libjxl's `RoundtripImage`
            // decodes the *shipped* DC stream — `AddVarDCTDC` writes the
            // WP-snapped ints to `stream_images_` and `DequantDC`
            // (enc_modular.cc:1797) dequantizes THOSE into
            // `shared.dc_storage`. Our `reconstruct_xyb` reads
            // `transform_out.quant_dc` directly, so without this pass the
            // loop measures a pre-WP DC the decoder never produces —
            // systematically optimistic scores (~5% on photo_512, and
            // the flat64 internal-vs-decode gap 0.021-vs-0.456). Gated
            // on `use_libjxl_wp_dc_quant` so each mode's recon matches
            // the stream it actually ships (normal mode ships pre-WP).
            // The next iter's `transform_and_quantize_into` overwrites
            // `quant_dc` with fresh round() values, so re-applying WP
            // per iter is safe — and the post-loop transform pass
            // produces a fresh pre-WP grid that the existing post-loop
            // `requantize_dc_group` call handles once.
            // Env kill-switch `JXL_LOOP_WP_OFF=1` for A/B bisection only.
            if self.profile.use_libjxl_wp_dc_quant && std::env::var_os("JXL_LOOP_WP_OFF").is_none()
            {
                super::quantize_wp::requantize_dc_group(
                    &mut transform_out.quant_dc,
                    &transform_out.float_dc,
                    xsize_blocks,
                    0,
                    0,
                    xsize_blocks,
                    ysize_blocks,
                    current_params.scale_dc,
                    current_params.extra_dc_precision,
                    self.uses_gradient_dc_quantization(),
                    self.reference_dc_y_factor(&current_params),
                );
            }
            if use_chroma_prices {
                super::quantize_wp::price_chroma_dc_group(
                    &mut transform_out.quant_dc,
                    &transform_out.float_dc,
                    xsize_blocks,
                    ysize_blocks,
                    current_params.inv_dc_quant,
                    current_params.dc_cfl_factors(),
                    current_params.scale_dc,
                    current_params.extra_dc_precision,
                );
            }

            // W44-118 Mode D: per-iter sharpness recompute. Replaces
            // the W44-117 one-shot seed (which froze sharpness from
            // iter-0 quantization, drifting from the post-buttloop
            // production sharpness map at high d). When enabled, the
            // sharpness used for THIS iter's apply_epf matches what
            // compute_epf_sharpness would produce on the SAME
            // quant_dc/quant_ac the iter just produced — much closer
            // to what the post-loop production compute_epf_sharpness
            // would produce on the converged state.
            //
            // Cost: extra compute_epf_sharpness call per iter (~10-30%
            // buttloop slowdown). Production default off; this is a
            // bisection switch only.
            if w44_118_per_iter_sharpness
                && current_params.epf_iters > 0
                && self.profile.epf_dynamic_sharpness
                && let Some(m1x1) = mask1x1
                && m1x1.len() == padded_width * padded_height
                && let Ok(new_sharpness) = super::epf::compute_epf_sharpness(
                    [xyb_x, xyb_y, xyb_b],
                    &transform_out.quant_dc,
                    &transform_out.quant_ac,
                    quant_field,
                    m1x1,
                    &current_params,
                    cfl_map,
                    ac_strategy,
                    self.enable_gaborish,
                    xsize_blocks,
                    ysize_blocks,
                    self.budget.as_ref(),
                    self.resolved_improvements.dc_adaptive_smoothing,
                    self.profile.quant_weights_libjxl,
                    self.profile.dct_pass_order_libjxl,
                )
            {
                // Overwrite sharpness with the per-iter computed map.
                sharpness.copy_from_slice(&new_sharpness);
            }

            // Step 3–4: Reconstruct XYB, apply loop filters/patches/splines,
            // and convert to planar linear RGB.
            let mut planes = reconstruct_to_linear(
                transform_out,
                &current_params,
                quant_field,
                sharpness,
                recon_r,
                recon_g,
                recon_b,
                #[cfg(feature = "__internal_recon_hook")]
                (iter == iters && recon_hook::steps_capture_enabled()),
            )?;

            // W45-RECON per-iter probe (2026-09-22): dump recon stats for
            // EVERY iter when JXL_RECON_ALL_ITERS=1 — the iter-1 score
            // split vs cjxl (ours 0.199 vs 0.028 on a flat fixture) needs
            // per-iter recon content, not just the final-iter capture.
            #[cfg(feature = "__internal_recon_hook")]
            if recon_hook::all_iters_enabled() {
                let n = recon_g.len() as f64;
                let sum: f64 = recon_g.iter().map(|&v| v as f64).sum();
                let min = recon_g.iter().copied().fold(f32::INFINITY, f32::min);
                let max = recon_g.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let uniq: std::collections::BTreeSet<u32> =
                    recon_g.iter().map(|&v| v.to_bits()).collect();
                let dc0 = transform_out.quant_dc[1]
                    .first()
                    .and_then(|r| r.first())
                    .copied()
                    .unwrap_or(-1);
                let dc_min = transform_out.quant_dc[1]
                    .iter()
                    .flat_map(|r| r.iter())
                    .min()
                    .copied()
                    .unwrap_or(-1);
                let dc_max = transform_out.quant_dc[1]
                    .iter()
                    .flat_map(|r| r.iter())
                    .max()
                    .copied()
                    .unwrap_or(-1);
                let fdc0 = transform_out.float_dc[1]
                    .first()
                    .copied()
                    .unwrap_or(f32::NAN);
                let fdc_min = transform_out.float_dc[1]
                    .iter()
                    .copied()
                    .fold(f32::INFINITY, f32::min);
                let fdc_max = transform_out.float_dc[1]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                eprintln!(
                    "recon/iter {iter}/{iters}: g mean={:.6} min={:.6} max={:.6} uniq={} dcY[0]={dc0} dcY=[{dc_min}..{dc_max}] fdcY[0]={fdc0:.4} fdcY=[{fdc_min:.4}..{fdc_max:.4}]",
                    sum / n,
                    min,
                    max,
                    uniq.len()
                );
            }

            // Debug hook (Layer-1 invariant for the quality-drift investigation):
            // capture the buttloop's INTERNAL reconstruction at the FINAL iter,
            // cropped to (width, height) — this is the linear-RGB image the loop
            // measures butteraugli against. The drift hypothesis is that this
            // diverges from what the user-facing decoder produces from the SHIPPED
            // bitstream (jxl-rs / jxl-oxide). Comparing the two pinpoints the bug.
            // See memory/quality_drift_investigation_2026-05-15.md.
            #[cfg(feature = "__internal_recon_hook")]
            if iter == iters && recon_hook::capture_enabled() {
                recon_hook::store(build_internal_recon(
                    width,
                    height,
                    padded_width,
                    recon_r,
                    recon_g,
                    recon_b,
                    iter,
                    iters,
                    xsize_blocks,
                    ysize_blocks,
                    ac_strategy,
                    quant_field,
                    cfl_map,
                    &current_params,
                ));
            }

            // Step 5: Perceptual comparison.
            //
            // Dispatches on `use_vdp2`:
            //  - false (default): butteraugli `compare_linear_planar` against
            //    the precomputed reference (chunk-1 byte-identical path).
            //  - true (`HdrLoss::Vdp2` opt-in): VDP2-lite, walks ref + rec
            //    planar planes through the multi-scale CSF pyramid in
            //    [`super::hdr_vdp2_lite::compare_vdp2_planar`].
            //
            // Both metrics produce `score: f64` and a per-pixel `diffmap`
            // sized to the logical `width × height` extent. On compare
            // failure (rare — typically NaN inputs the reconstruction
            // shouldn't produce) we bail out with the previous iter's score
            // so the picker prefers any seed that converged.
            //
            // B7a (2026-05-23): `diffmap_vec` is hoisted outside the iter
            // loop and reused across iters via `&mut diffmap_vec`. The CPU
            // backend's `compare_linear_planar_into` writes into it
            // directly; the GPU backend resizes and overwrites.
            let tile_dist = if saved_round_one.is_some() {
                &mut planes[0][..num_blocks]
            } else {
                &mut *tile_dist
            };
            let need_owned_diffmap = self.loop_trace.is_some() || {
                #[cfg(feature = "__internal_recon_hook")]
                {
                    std::env::var_os("JXL_AQDBG_DUMP").is_some()
                }
                #[cfg(not(feature = "__internal_recon_hook"))]
                {
                    false
                }
            };
            let need_iter_score =
                (use_lagrangian && iter == 0 && self.perceptual_target_score.is_some())
                    || goal_control.signed_field
                    || first_round.is_some()
                    || cfg!(feature = "debug-rect")
                    || {
                        #[cfg(feature = "__internal_recon_hook")]
                        {
                            recon_hook::all_iters_enabled()
                        }
                        #[cfg(not(feature = "__internal_recon_hook"))]
                        {
                            false
                        }
                    };
            let map_only_iter = iter < iters && !need_owned_diffmap && !need_iter_score;
            let mut tiles_computed_by_backend = false;
            let mut iter_was_map_only = false;

            let iter_score: f64 = if use_vdp2 {
                match super::hdr_vdp2_lite::compare_vdp2_interleaved(
                    ref_interleaved,
                    recon_r,
                    recon_g,
                    recon_b,
                    width,
                    height,
                    padded_width,
                    vdp2_intensity_target,
                ) {
                    Ok(r) => {
                        // VDP2-lite still returns its own owned Vec; move it
                        // into the persistent buffer to preserve the same
                        // shape downstream.
                        diffmap_vec = r.diffmap;
                        r.score
                    }
                    Err(_) => {
                        let mean_qf = mean_qf_float(quant_field_float);
                        return Ok(SeedOutcome {
                            params: current_params,
                            quant_field: quant_field.to_vec(),
                            quant_field_float: quant_field_float.to_vec(),
                            final_score: last_score,
                            mean_qf,
                            k_init_mul,
                        });
                    }
                }
            } else {
                // W44-phase3-B1: dispatch to the pluggable backend trait.
                // Backends that support zero-copy lending (`zenpsy-api` /
                // Revision-7 `zensim-a`) reduce directly into `tile_dist` and
                // skip copying any full-image diffmap unless tracing/AQDBG is
                // active. CPU butteraugli returns `None` here and runs the
                // exact existing `compare_with_reference` + 16-norm path.
                let bref = backend
                    .as_deref_mut()
                    .expect("non-VDP2 path must carry a butteraugli backend (top-level invariant)");
                let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
                let compare_res = if !need_owned_diffmap {
                    if let Some(res) = bref.compare_into_tiles(
                        recon_r,
                        recon_g,
                        recon_b,
                        padded_width,
                        width,
                        height,
                        ac_strategy,
                        tile_dist,
                        stop_ref,
                        map_only_iter,
                    ) {
                        tiles_computed_by_backend = true;
                        iter_was_map_only = map_only_iter;
                        res
                    } else {
                        bref.compare_with_stop(
                            recon_r,
                            recon_g,
                            recon_b,
                            padded_width,
                            width,
                            height,
                            &mut diffmap_vec,
                            stop_ref,
                        )
                    }
                } else {
                    bref.compare_with_stop(
                        recon_r,
                        recon_g,
                        recon_b,
                        padded_width,
                        width,
                        height,
                        &mut diffmap_vec,
                        stop_ref,
                    )
                };
                let result = match compare_res {
                    Ok(r) => r,
                    Err(e) => {
                        if bref.strict_failures() || matches!(e, crate::error::Error::Cancelled) {
                            return Err(e);
                        }
                        let mean_qf = mean_qf_float(quant_field_float);
                        return Ok(SeedOutcome {
                            params: current_params,
                            quant_field: quant_field.to_vec(),
                            quant_field_float: quant_field_float.to_vec(),
                            final_score: last_score,
                            mean_qf,
                            k_init_mul,
                        });
                    }
                };
                result.score
            };

            // Record metric score for the picker (rewritten every iter;
            // the value at loop exit is what the picker compares against the
            // target). Stored before the iter==iters early-break below so the
            // compare-only last iteration is included.
            if !iter_was_map_only {
                last_score = iter_score;
            }

            // W45-RECON: pair the per-iter score with the recon/iter dump.
            #[cfg(feature = "__internal_recon_hook")]
            if recon_hook::all_iters_enabled() {
                eprintln!(
                    "score/iter {iter}/{iters}: score={iter_score:.6} gs={} qdc={} edp={}",
                    current_params.global_scale,
                    current_params.quant_dc,
                    current_params.extra_dc_precision,
                );
            }

            // Step 6: Compute per-block tile distance (16th-power norm,
            // matching libjxl TileDistMap). Skipped when the backend already
            // reduced its native spatial map directly into `tile_dist`.
            let active_metric = {
                #[cfg(any(feature = "zensim-loop", feature = "zensim-loop-gpu"))]
                {
                    if self.zensim_loop && !use_vdp2 {
                        ActiveMetric::Zensim
                    } else if self.cvvdp_loop && !use_vdp2 {
                        ActiveMetric::Cvvdp
                    } else {
                        ActiveMetric::Butteraugli
                    }
                }
                #[cfg(not(any(feature = "zensim-loop", feature = "zensim-loop-gpu")))]
                {
                    if self.cvvdp_loop && !use_vdp2 {
                        ActiveMetric::Cvvdp
                    } else {
                        ActiveMetric::Butteraugli
                    }
                }
            };
            if !tiles_computed_by_backend {
                let block_constants = block_reducer_constants_for_metric(active_metric);
                let k_tile_norm = block_constants.k_tile_norm;
                let diffmap_buf: &[f32] = &diffmap_vec;
                tile_dist.fill(0.0);
                for by in 0..ysize_blocks {
                    for bx in 0..xsize_blocks {
                        if !ac_strategy.is_first(bx, by) {
                            continue;
                        }
                        let covered_x = ac_strategy.covered_blocks_x(bx, by);
                        let covered_y = ac_strategy.covered_blocks_y(bx, by);
                        let px_start_x = bx * BLOCK_DIM;
                        let px_start_y = by * BLOCK_DIM;
                        let px_end_x = ((bx + covered_x) * BLOCK_DIM).min(width);
                        let px_end_y = ((by + covered_y) * BLOCK_DIM).min(height);
                        if px_start_x >= width || px_start_y >= height {
                            continue;
                        }
                        let mut dist_norm = 0.0f64;
                        let mut pixels = 0.0f64;
                        for py in px_start_y..px_end_y {
                            for px in px_start_x..px_end_x {
                                let v = diffmap_buf[py * width + px] as f64;
                                let v2 = v * v;
                                let v4 = v2 * v2;
                                let v8 = v4 * v4;
                                let v16 = v8 * v8;
                                dist_norm += v16;
                                pixels += 1.0;
                            }
                        }
                        if pixels == 0.0 {
                            pixels = 1.0;
                        }
                        let td =
                            k_tile_norm * (dist_norm / pixels).sqrt().sqrt().sqrt().sqrt() as f32;
                        for sy in 0..covered_y {
                            for sx in 0..covered_x {
                                tile_dist[(by + sy) * xsize_blocks + (bx + sx)] = td;
                            }
                        }
                    }
                }
            }

            // cvvdp-fork Phase 8g (2026-05-25): env-gated per-iter
            // tile_dist distribution dump. Used by the Phase 8g calibration
            // harness (`examples/cvvdp_phase8g_tile_dist_capture.rs`) to
            // measure per-backend `tile_dist` distribution + bad-block
            // rate so the per-backend `k_tile_norm` value can be fitted
            // empirically. Zero production cost when env unset.
            // zensim-fork Phase 4 (2026-05-25): zensim/cvvdp/butter
            // 3-way tag at the bench dump site.
            let zensim_active_now = {
                #[cfg(any(feature = "zensim-loop", feature = "zensim-loop-gpu"))]
                {
                    self.zensim_loop && !use_vdp2
                }
                #[cfg(not(any(feature = "zensim-loop", feature = "zensim-loop-gpu")))]
                {
                    false
                }
            };
            maybe_dump_tile_dist_stats_phase8g(
                self.cvvdp_loop && !use_vdp2 && !zensim_active_now,
                zensim_active_now,
                iter,
                effective_metric_target_distance,
                target_distance,
                tile_dist,
            );

            // W45-RECON (2026-09-23): AQDBG-style per-iter artifact dump,
            // mirroring the JXL_AQDBG_DUMP hook in the instrumented libjxl
            // v0.12.0 worktree (enc_adaptive_quantization.cc). Writes
            // iter<n>_{quant_field.f32,rawqf.u8,acstrat.u8,diffmap.f32,
            // tiledist.f32,recon.f32} — each with a small header (2×i32 dims;
            // recon adds a third i32 = 3 channels, planar, visible region) —
            // plus an `AQDBG iter=...` stderr line matching the cjxl format
            // field-for-field. Diagnostic only; env-gated, zero cost unset.
            #[cfg(feature = "__internal_recon_hook")]
            if let Some(dump_dir) = std::env::var_os("JXL_AQDBG_DUMP") {
                use std::io::Write as _;
                let dir = std::path::PathBuf::from(dump_dir);
                let write_buf = |name: String, v: &[u8]| {
                    let _ = std::fs::File::create(dir.join(name)).map(|mut f| f.write_all(v));
                };
                let write_f32 = |name: String, w: usize, h: usize, data: &[f32]| {
                    let mut v = alloc::vec::Vec::with_capacity(8 + data.len() * 4);
                    v.extend_from_slice(&(w as i32).to_le_bytes());
                    v.extend_from_slice(&(h as i32).to_le_bytes());
                    for &x in data {
                        v.extend_from_slice(&x.to_le_bytes());
                    }
                    write_buf(name, &v);
                };
                write_f32(
                    alloc::format!("iter{iter}_quant_field.f32"),
                    xsize_blocks,
                    ysize_blocks,
                    quant_field_float,
                );
                write_f32(
                    alloc::format!("iter{iter}_diffmap.f32"),
                    width,
                    height,
                    &diffmap_vec,
                );
                write_f32(
                    alloc::format!("iter{iter}_tiledist.f32"),
                    xsize_blocks,
                    ysize_blocks,
                    tile_dist,
                );
                {
                    let mut v = alloc::vec::Vec::with_capacity(8 + quant_field.len());
                    v.extend_from_slice(&(xsize_blocks as i32).to_le_bytes());
                    v.extend_from_slice(&(ysize_blocks as i32).to_le_bytes());
                    v.extend_from_slice(quant_field);
                    write_buf(alloc::format!("iter{iter}_rawqf.u8"), &v);
                }
                {
                    let mut v = alloc::vec::Vec::with_capacity(8 + num_blocks);
                    v.extend_from_slice(&(xsize_blocks as i32).to_le_bytes());
                    v.extend_from_slice(&(ysize_blocks as i32).to_le_bytes());
                    for by in 0..ysize_blocks {
                        for bx in 0..xsize_blocks {
                            v.push(ac_strategy.raw_strategy(bx, by));
                        }
                    }
                    write_buf(alloc::format!("iter{iter}_acstrat.u8"), &v);
                }
                {
                    let mut v = alloc::vec::Vec::with_capacity(12 + 3 * width * height * 4);
                    v.extend_from_slice(&(width as i32).to_le_bytes());
                    v.extend_from_slice(&(height as i32).to_le_bytes());
                    v.extend_from_slice(&3i32.to_le_bytes());
                    for plane in [&*recon_r, &*recon_g, &*recon_b] {
                        for y in 0..height {
                            for x in 0..width {
                                v.extend_from_slice(&plane[y * padded_width + x].to_le_bytes());
                            }
                        }
                    }
                    write_buf(alloc::format!("iter{iter}_recon.f32"), &v);
                }
                // Extended probes for encoded-content divergence analysis:
                // XYB input planes (padded), quantized DC ints, float DC,
                // quantized AC coefficient cells, CfL tile maps.
                {
                    let np = padded_width * padded_height;
                    let mut v = alloc::vec::Vec::with_capacity(12 + 3 * np * 4);
                    v.extend_from_slice(&(padded_width as i32).to_le_bytes());
                    v.extend_from_slice(&(padded_height as i32).to_le_bytes());
                    v.extend_from_slice(&3i32.to_le_bytes());
                    for plane in [xyb_x, xyb_y, xyb_b] {
                        for &x in &plane[..np] {
                            v.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    write_buf(alloc::format!("iter{iter}_xyb.f32"), &v);
                }
                {
                    let mut v = alloc::vec::Vec::with_capacity(12 + 3 * num_blocks * 4);
                    v.extend_from_slice(&(xsize_blocks as i32).to_le_bytes());
                    v.extend_from_slice(&(ysize_blocks as i32).to_le_bytes());
                    v.extend_from_slice(&3i32.to_le_bytes());
                    for ch in &transform_out.quant_dc {
                        for row in ch {
                            for &x in row {
                                v.extend_from_slice(&x.to_le_bytes());
                            }
                        }
                    }
                    write_buf(alloc::format!("iter{iter}_quant_dc.i32"), &v);
                }
                {
                    let mut v = alloc::vec::Vec::with_capacity(12 + 3 * num_blocks * 4);
                    v.extend_from_slice(&(xsize_blocks as i32).to_le_bytes());
                    v.extend_from_slice(&(ysize_blocks as i32).to_le_bytes());
                    v.extend_from_slice(&3i32.to_le_bytes());
                    for ch in &transform_out.float_dc {
                        for &x in ch {
                            v.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    write_buf(alloc::format!("iter{iter}_dcfloat.f32"), &v);
                }
                {
                    let mut v =
                        alloc::vec::Vec::with_capacity(12 + 3 * num_blocks * DCT_BLOCK_SIZE * 4);
                    v.extend_from_slice(&(xsize_blocks as i32).to_le_bytes());
                    v.extend_from_slice(&(ysize_blocks as i32).to_le_bytes());
                    v.extend_from_slice(&3i32.to_le_bytes());
                    for ch in &transform_out.quant_ac {
                        for row in ch {
                            for cell in row {
                                for &x in cell {
                                    v.extend_from_slice(&x.to_le_bytes());
                                }
                            }
                        }
                    }
                    write_buf(alloc::format!("iter{iter}_quant_ac.i32"), &v);
                }
                {
                    let mut v = alloc::vec::Vec::with_capacity(12 + 2 * cfl_map.ytox.len());
                    v.extend_from_slice(&(cfl_map.xsize_tiles as i32).to_le_bytes());
                    v.extend_from_slice(&(cfl_map.ysize_tiles as i32).to_le_bytes());
                    v.extend_from_slice(&2i32.to_le_bytes());
                    for &x in &cfl_map.ytox {
                        v.push(x as u8);
                    }
                    for &x in &cfl_map.ytob {
                        v.push(x as u8);
                    }
                    write_buf(alloc::format!("iter{iter}_cmap.i8"), &v);
                }
                let mut sorted = quant_field_float.to_vec();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
                let qf_mean: f64 = quant_field_float.iter().map(|&v| v as f64).sum::<f64>()
                    / quant_field_float.len() as f64;
                eprintln!(
                    "AQDBG iter={iter} score={iter_score:.6} gs={} qdc={} \
                     qf_min={:.5} qf_med={:.5} qf_max={:.5} qf_mean={:.5}",
                    current_params.global_scale,
                    current_params.quant_dc,
                    sorted[0],
                    sorted[sorted.len() / 2],
                    sorted[sorted.len() - 1],
                    qf_mean,
                );
            }

            // Log per-iteration summary
            {
                let qf_min = quant_field_float
                    .iter()
                    .copied()
                    .reduce(f32::min)
                    .unwrap_or(0.0);
                let qf_max = quant_field_float
                    .iter()
                    .copied()
                    .reduce(f32::max)
                    .unwrap_or(0.0);
                let qf_sum: f64 = quant_field_float.iter().map(|&v| v as f64).sum();
                let qf_avg = qf_sum / quant_field_float.len() as f64;
                let td_max = tile_dist.iter().copied().reduce(f32::max).unwrap_or(0.0);
                // cvvdp-fork Phase 4: bad_blocks is metric-direction
                // (compares tile_dist to the effective metric target).
                let bad_blocks = tile_dist
                    .iter()
                    .filter(|&&d| d > effective_metric_target_distance)
                    .count();
                debug_rect!(
                    "bfly/iter",
                    0,
                    0,
                    width,
                    height,
                    "iter={}/{} score={:.3} target={:.3} (metric_target={:.5}) gs={} qf_avg={:.4} qf=[{:.4};{:.4}] td_max={:.2} bad={}",
                    iter,
                    iters,
                    iter_score,
                    target_distance,
                    effective_metric_target_distance,
                    current_params.global_scale,
                    qf_avg,
                    qf_min,
                    qf_max,
                    td_max,
                    bad_blocks
                );
            }

            if let (Some(trace), Some(quant_field)) = (&self.loop_trace, traced_qf) {
                let crop = |plane: &[f32]| -> alloc::vec::Vec<f32> {
                    (0..height)
                        .flat_map(|y| plane[y * padded_width..y * padded_width + width].iter())
                        .copied()
                        .collect()
                };
                trace.push(crate::LoopFrame {
                    seed: k_init_mul,
                    iter: iter as u32,
                    metric: if use_vdp2 {
                        "vdp2"
                    } else {
                        match active_metric {
                            #[cfg(feature = "__external_metric")]
                            ActiveMetric::Butteraugli if self.external_metric.is_some() => {
                                "external"
                            }
                            ActiveMetric::Butteraugli => "butteraugli",
                            ActiveMetric::Cvvdp => "cvvdp",
                            ActiveMetric::Zensim => "zensim",
                        }
                    },
                    score: iter_score,
                    target: f64::from(effective_metric_target_distance),
                    width: width as u32,
                    height: height as u32,
                    xsize_blocks: xsize_blocks as u32,
                    ysize_blocks: ysize_blocks as u32,
                    quant_field,
                    next_quant_field: None,
                    tile_dist: tile_dist.to_vec(),
                    diffmap: diffmap_vec.clone(),
                    recon: [crop(recon_r), crop(recon_g), crop(recon_b)],
                });
            }

            if let Some(lag) = lagrangian_state.as_mut() {
                lag.measure_and_observe(
                    iter,
                    ref_interleaved,
                    recon_r,
                    recon_g,
                    recon_b,
                    padded_width,
                    width,
                    height,
                    ac_strategy,
                    &transform_out.quant_ac,
                    quant_field_float,
                    &current_params,
                    iter_score,
                );
            }

            if iter == iters {
                if retry_terminal_dc && last_score.is_finite() && last_score > accept_bound {
                    terminal_dc_cand = pick_terminal_dc_candidate(
                        &transform_out.float_dc,
                        tile_dist,
                        &current_params,
                    );
                }
                terminal_params = Some(current_params);
                break;
            }
            // Iterations 0 and 1 have their own rules (good-block
            // reclamation, the clamp toward the initial field), so only
            // the cur_pow = 0 regime has a fixed point worth checking.
            let check_fixpoint = fixpoint_stop && iter >= 2;
            if check_fixpoint {
                encoded_qf.clear();
                encoded_qf.extend_from_slice(quant_field_float);
            }

            if iter == 1
                && iter_score.is_finite()
                && let Some(state) = first_round.as_mut()
                && state.score.is_some()
                && let Some(slot) = state.second.as_deref_mut()
            {
                state.next_field.copy_from_slice(quant_field_float);
                *slot = Some(RoundOneObservation {
                    score: iter_score,
                    inv_scale: current_params.inv_scale,
                    scale: current_params.scale,
                });
            }
            if let Some(lag) = lagrangian_state.as_mut() {
                lag.update_quant_field(
                    iter,
                    quant_field_float,
                    initial_quant_field_float,
                    tile_dist,
                    ac_strategy,
                    qf_lower,
                    qf_higher,
                    current_params.inv_scale,
                    current_params.scale,
                    target_distance,
                    is_screenshot,
                    good_block_pow,
                    k_init_mul,
                    iter_score,
                );
            } else {
                update_field(
                    iter,
                    quant_field_float,
                    tile_dist,
                    current_params.inv_scale,
                    current_params.scale,
                    iter_score,
                );
            }
            if iter == 0
                && iter_score.is_finite()
                && let Some(state) = first_round.as_mut()
            {
                if state.second.is_none() {
                    state.next_field.copy_from_slice(quant_field_float);
                }
                *state.score = Some(iter_score);
            }
            if let Some(trace) = &self.loop_trace {
                trace.set_next_quant_field(quant_field_float);
            }
            // From iter >= 2, Step 7 is inactive and Step 8 uses cur_pow=0
            // with the same bounds and bump rule for every remaining iter.
            // An unchanged field may still contain above-target blocks at
            // qf_higher. With stable sweep overrides, the same field gives
            // the same params, integer quantizers, transform coefficients,
            // reconstruction, sharpness (frozen or recomputed), score and
            // map on a repeatable backend. Step 8 then repeats this fixed
            // point. The final compare-only pass would leave those buffers
            // and last_score unchanged, including the seed picker's inputs.
            // Compare bits explicitly: neither epsilon nor float equality
            // establishes the bit identity required by this shortcut.
            if check_fixpoint && quant_fields_bit_equal(&encoded_qf, quant_field_float) {
                // Honor cancellation requested during this last compare,
                // even though the next iteration checkpoint is omitted.
                if let Some(s) = stop {
                    s.check().map_err(|_| crate::error::Error::Cancelled)?;
                }
                let dc_cand = (retry_terminal_dc
                    && (iter_was_map_only
                        || (last_score.is_finite() && last_score > accept_bound)))
                    .then(|| {
                        pick_terminal_dc_candidate(
                            &transform_out.float_dc,
                            tile_dist,
                            &current_params,
                        )
                    })
                    .flatten();
                if iter_was_map_only
                    && (multi_seed || dc_cand.is_some())
                    && let Some(bref) = backend.as_deref_mut()
                {
                    let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
                    if let Some(res) = bref.compare_into_tiles(
                        recon_r,
                        recon_g,
                        recon_b,
                        padded_width,
                        width,
                        height,
                        ac_strategy,
                        tile_dist,
                        stop_ref,
                        false,
                    ) {
                        match res {
                            Ok(r) => last_score = r.score,
                            Err(e)
                                if bref.strict_failures()
                                    || matches!(e, crate::error::Error::Cancelled) =>
                            {
                                return Err(e);
                            }
                            Err(_) => {}
                        }
                    }
                }
                if last_score.is_finite() && last_score > accept_bound {
                    terminal_dc_cand = dc_cand;
                }
                terminal_params = Some(current_params);
                break;
            }
        }

        // Compute the converged final params from the seed loop's exit
        // state. We do this BEFORE the post-loop DC verification and Phase 8d
        // tighten pass so both normal (`iter == iters`) and `fixpoint_stop`
        // exits share identical post-loop semantics.
        let mut final_params =
            terminal_params.unwrap_or_else(|| initial_params.with_quant_field(quant_field_float));
        if let Some(lag) = lagrangian_state
            && let Some((best_qf, best_params, best_score)) = lag.into_best()
        {
            quant_field_float.copy_from_slice(&best_qf);
            final_params = best_params;
            last_score = best_score;
        }

        // Post-loop DC phase-aliasing verification (≤ 1 pass, zero AC re-DCT).
        // Runs identically whether the AC loop ended at `iter == iters` or via
        // `fixpoint_stop`, preserving bit-exact fixed-point stop parity.
        if let Some(cand_qdc) = terminal_dc_cand
            && let Some(bref) = backend.as_mut()
        {
            if let Some(s) = stop {
                s.check().map_err(|_| crate::error::Error::Cancelled)?;
            }
            let mut cand_params = final_params.clone();
            cand_params.quant_dc = cand_qdc;
            cand_params.scale_dc = cand_qdc as f32 * cand_params.scale;

            super::quantize_wp::requantize_dc_from_float(
                &mut transform_out.quant_dc,
                &transform_out.float_dc,
                xsize_blocks,
                ysize_blocks,
                &cand_params,
            );
            if use_chroma_prices {
                super::quantize_wp::price_chroma_dc_group(
                    &mut transform_out.quant_dc,
                    &transform_out.float_dc,
                    xsize_blocks,
                    ysize_blocks,
                    cand_params.inv_dc_quant,
                    cand_params.dc_cfl_factors(),
                    cand_params.scale_dc,
                    cand_params.extra_dc_precision,
                );
            }
            let mut cand_planes = reconstruct_to_linear(
                transform_out,
                &cand_params,
                quant_field,
                sharpness,
                recon_r,
                recon_g,
                recon_b,
                #[cfg(feature = "__internal_recon_hook")]
                false,
            )?;
            let stop_ref: &dyn enough::Stop = stop.unwrap_or(&enough::Unstoppable);
            let compare_res = bref
                .compare_into_tiles(
                    recon_r,
                    recon_g,
                    recon_b,
                    padded_width,
                    width,
                    height,
                    ac_strategy,
                    &mut cand_planes[0][..num_blocks],
                    stop_ref,
                    false,
                )
                .unwrap_or_else(|| {
                    bref.compare_with_stop(
                        recon_r,
                        recon_g,
                        recon_b,
                        padded_width,
                        width,
                        height,
                        &mut diffmap_vec,
                        stop_ref,
                    )
                });
            match compare_res {
                Ok(res) => {
                    let retry_score = res.score;
                    let accepted = retry_score.is_finite()
                        && retry_score < last_score
                        && (retry_score <= accept_bound || retry_score <= last_score * 0.90);
                    debug_rect!(
                        "bfly/terminal_dc",
                        0,
                        0,
                        width,
                        height,
                        "quant_dc={} stock={last_score:.6} retry={retry_score:.6} accepted={accepted}",
                        cand_params.quant_dc
                    );
                    if accepted {
                        #[cfg(feature = "__internal_recon_hook")]
                        {
                            if recon_hook::steps_capture_enabled() {
                                let _ = reconstruct_to_linear(
                                    transform_out,
                                    &cand_params,
                                    quant_field,
                                    sharpness,
                                    recon_r,
                                    recon_g,
                                    recon_b,
                                    true,
                                )?;
                            }
                            if recon_hook::capture_enabled() {
                                recon_hook::store(build_internal_recon(
                                    width,
                                    height,
                                    padded_width,
                                    recon_r,
                                    recon_g,
                                    recon_b,
                                    iters,
                                    iters,
                                    xsize_blocks,
                                    ysize_blocks,
                                    ac_strategy,
                                    quant_field,
                                    cfl_map,
                                    &cand_params,
                                ));
                            }
                        }
                        final_params = cand_params;
                        last_score = retry_score;
                    }
                }
                Err(e) if bref.strict_failures() || matches!(e, crate::error::Error::Cancelled) => {
                    return Err(e);
                }
                Err(_) => {}
            }
        }

        // cvvdp-fork Phase 8d (2026-05-25): post-convergence bytes-tighten
        // exit pass (Variant 1 batched single-probe per RFC §3.3
        // Intervention C). After the seed loop converges quant_field_float
        // to satisfy the cvvdp metric target, probe larger qac integers
        // (= coarser quantization = fewer bytes) while the score still
        // satisfies `target * (1 + ε)`. Each accepted probe gives back
        // bytes everywhere; the bump step halves after each accept so
        // the search converges on the maximal-still-passing global step.
        //
        // **Critical design note**: a uniform multiplicative bump on
        // `quant_field_float` is a NO-OP — the downstream
        // `compute_from_quant_field` re-derives `global_scale` from the
        // (now uniformly scaled) median/MAD, exactly cancelling the
        // scale-back through `quantize_quant_field`. The bytes-axis
        // intervention has to bump the QAC INTEGERS directly while
        // keeping `final_params` (= the seed loop's converged
        // global_scale + inv_scale) PINNED. We do that by:
        //
        //  1. PIN `final_params` before the probe loop (already done above).
        //  2. Probe by bumping the qf_float values multiplicatively
        //     (call this `qf_probe`) AND by computing the probed qac
        //     integers via `quantize_quant_field(qf_probe,
        //     final_params.inv_scale)`. Because `inv_scale` is FROZEN
        //     to the converged value, a 4% bump on qf_float DOES yield
        //     larger qac integers (the [1, 255] clamp + i8 floor are
        //     the rounding mechanism — see `quantize_quant_field`).
        //  3. On accept: persist the probed qf_float AND the probed
        //     u8 qac as the new working state. The final SetQuantField
        //     below uses the pinned `final_params`, so the saved state
        //     reaches the bitstream encoder as-is.
        //  4. On reject: restore both qf_float and qac to the last
        //     accepted state.
        //
        // The pass is gated on:
        //  1. The `cvvdp-loop-tighten` cargo feature being compiled in.
        //  2. `self.cvvdp_bytes_tighten` being true (propagated from
        //     `LossyConfig::resolve_cvvdp_bytes_tighten`).
        //  3. `self.cvvdp_loop` being true (the pass is structurally
        //     unsuitable for the butteraugli loop — see Phase 8d field
        //     doc + RFC §3.3).
        //  4. `backend.is_some()` AND `!use_vdp2` (the pass uses the
        //     same backend trait as the inner loop; no VDP2-lite pathway).
        //
        // When any gate fails, the pass is skipped — byte-identical
        // to pre-Phase-8d.
        //
        // Wall hit: ~`(max_iters + 1)` cvvdp scores in the worst case.
        // At `MAX_OUTER_ITERS = 5` and 4 seed iters, this is ~125%
        // additive wall on the inner seed loop. Production callers can
        // opt out via `LossyConfig::with_cvvdp_bytes_tighten(Some(false))`
        // or via env `JXL_CVVDP_BYTES_TIGHTEN_MAX_ITERS=0`.
        #[cfg(feature = "cvvdp-loop-tighten")]
        let tighten_active =
            self.cvvdp_bytes_tighten && self.cvvdp_loop && !use_vdp2 && backend.is_some();
        #[cfg(not(feature = "cvvdp-loop-tighten"))]
        let tighten_active = false;

        if tighten_active {
            #[cfg(feature = "cvvdp-loop-tighten")]
            {
                let (max_iters, mut step, tol_frac) =
                    super::perceptual_backend::resolved_cvvdp_bytes_tighten_settings();
                // Sentinel: 0 iters → pass disabled (env-only escape
                // hatch for benches that want the pre-Phase-8d behaviour
                // without rebuilding).
                if max_iters > 0 {
                    // The accept tolerance is relative to the metric
                    // target. cvvdp target ≈ 0.0314 at d=1.0 → tol ≈
                    // 1.57e-4 at the default 0.005 fraction. Small
                    // enough to stay near the converged operating point;
                    // large enough that the seed loop's natural
                    // under-shoot leaves room for the bump.
                    let accept_threshold =
                        (effective_metric_target_distance as f64) * (1.0 + tol_frac as f64);

                    // PIN inv_scale at the converged value so that
                    // bumping qf_float DOES change the quantized
                    // integers. See Phase 8d design note above.
                    let pinned_inv_scale = final_params.inv_scale;

                    debug_rect!(
                        "bfly/tighten",
                        0,
                        0,
                        width,
                        height,
                        "Phase8d ENTER target={:.6} accept<={:.6} step0={:.4} max_iters={} \
                         seed_last_score={:.6} pinned_inv_scale={:.6}",
                        effective_metric_target_distance,
                        accept_threshold,
                        step,
                        max_iters,
                        last_score,
                        pinned_inv_scale
                    );

                    // Save the converged state so we can revert if a
                    // probe fails. This guarantees the final state is
                    // at least as good as the seed loop's exit point.
                    let mut accepted_qf_float: alloc::vec::Vec<f32> = quant_field_float.to_vec();
                    let mut accepted_qf_u8: alloc::vec::Vec<u8> = quant_field.to_vec();
                    let mut accepted_score: f64 = last_score;
                    let mut accepts: u32 = 0;
                    let mut rejects: u32 = 0;

                    for outer in 0..max_iters {
                        // Apply the multiplicative LOOSEN to the current
                        // ACCEPTED state, not to whatever
                        // quant_field_float currently holds. This makes
                        // the search a coarse line-search rather than
                        // a runaway multiplicative drift.
                        //
                        // **Direction note**: LOOSENING = `qf *= (1 - step)`,
                        // not `qf *= (1 + step)`. The encoder's
                        // `quantize_coeff_ac` formula is
                        // `q = round(coef * inv_weight * qac)` where
                        // `qac = params.scale * quant_int` and
                        // `quant_int ≈ qf_float * inv_scale`. Bigger
                        // qf_float → bigger qac → bigger `q` integers
                        // → MORE entropy bytes (finer quantization).
                        // Smaller qf_float → smaller qac → smaller `q`
                        // → more zero coeffs → FEWER bytes (coarser
                        // quantization). The Phase 8d v1 bench
                        // 2026-05-25 measured `qf *= 1.04` producing
                        // +1.5 to +4.3% bytes — exactly this direction
                        // confusion. v2 (this code) uses `qf *= 0.96`
                        // which is the actual bytes-tighten direction.
                        let loosen_factor = 1.0_f32 - step;
                        for bi in 0..num_blocks {
                            let loosened = accepted_qf_float[bi] * loosen_factor;
                            quant_field_float[bi] = loosened.clamp(qf_lower, qf_higher);
                        }

                        // PIN PARAMS: use `final_params` (which still
                        // holds the seed loop's converged inv_scale)
                        // for both quantize_quant_field AND the
                        // downstream transform. This is the crucial
                        // step — without it, compute_from_quant_field
                        // re-derives global_scale from the bumped
                        // median/MAD and the probe degenerates to a
                        // no-op (verified by the Phase 8d v1 bench
                        // 2026-05-25 which showed bytes UP +1.5 to +4.3%
                        // before this fix landed).
                        let qf_vec = quantize_quant_field(quant_field_float, pinned_inv_scale);
                        quant_field.copy_from_slice(&qf_vec);

                        // Transform + quantize with PINNED params.
                        self.transform_and_quantize_into_rdoq(
                            xyb_x,
                            xyb_y,
                            xyb_b,
                            padded_width,
                            xsize_blocks,
                            ysize_blocks,
                            &final_params,
                            quant_field,
                            cfl_map,
                            ac_strategy,
                            &mut *transform_out,
                            ac_rdoq,
                            None,
                        );
                        if use_chroma_prices {
                            super::quantize_wp::price_chroma_dc_group(
                                &mut transform_out.quant_dc,
                                &transform_out.float_dc,
                                xsize_blocks,
                                ysize_blocks,
                                final_params.inv_dc_quant,
                                final_params.dc_cfl_factors(),
                                final_params.scale_dc,
                                final_params.extra_dc_precision,
                            );
                        }

                        // Reconstruct XYB with PINNED params.
                        let mut planes = reconstruct_xyb(
                            &transform_out.quant_dc,
                            &transform_out.quant_ac,
                            &final_params,
                            quant_field,
                            cfl_map,
                            ac_strategy,
                            xsize_blocks,
                            ysize_blocks,
                            self.resolved_improvements.dc_adaptive_smoothing,
                            self.profile.quant_weights_libjxl,
                            self.profile.dct_pass_order_libjxl,
                        );

                        if self.enable_gaborish {
                            super::reconstruct::gab_smooth_visible(
                                &mut planes,
                                padded_width,
                                padded_height,
                                width,
                                height,
                            );
                        }
                        if final_params.epf_iters > 0 {
                            epf::apply_epf_with_sigma(
                                &mut planes,
                                quant_field,
                                sharpness,
                                final_params.scale,
                                final_params.epf_iters,
                                xsize_blocks,
                                ysize_blocks,
                                padded_width,
                                padded_height,
                                ac_strategy,
                                (width, height),
                                self.budget.as_ref(),
                                final_params.epf_sigma,
                            )?;
                        }
                        if let Some(pd) = patches_data {
                            super::patches::add_patches(
                                &mut planes,
                                padded_width,
                                pd,
                                self.distance,
                            );
                        }
                        if let Some(sd) = splines_data {
                            super::splines::add_splines(
                                &mut planes,
                                padded_width,
                                width,
                                height,
                                sd,
                            );
                        }
                        xyb_to_linear_rgb_planar(
                            &planes[0],
                            &planes[1],
                            &planes[2],
                            recon_r,
                            recon_g,
                            recon_b,
                            padded_pixels,
                        );
                        super::reconstruct::normalize_metric_rgb(
                            [recon_r, recon_g, recon_b],
                            width,
                            height,
                            padded_width,
                            self.intensity_target,
                        );

                        // Score the probe. Backend invariant: !use_vdp2 +
                        // backend.is_some() were checked when computing
                        // `tighten_active`; we restate the same dispatch.
                        let bref = backend
                            .as_deref_mut()
                            .expect("Phase 8d gate must have a backend");
                        let probe_score = match bref.compare_with_reference(
                            recon_r,
                            recon_g,
                            recon_b,
                            padded_width,
                            width,
                            height,
                            &mut diffmap_vec,
                        ) {
                            Ok(r) => r.score,
                            Err(_) => {
                                // Compare failed (rare; should be
                                // upstream bug). Revert the probe and
                                // exit the tighten loop conservatively.
                                quant_field_float.copy_from_slice(&accepted_qf_float);
                                quant_field.copy_from_slice(&accepted_qf_u8);
                                debug_rect!(
                                    "bfly/tighten",
                                    0,
                                    0,
                                    width,
                                    height,
                                    "Phase8d ABORT outer={} compare_err — revert + break",
                                    outer
                                );
                                break;
                            }
                        };

                        let pass = probe_score <= accept_threshold;
                        debug_rect!(
                            "bfly/tighten",
                            0,
                            0,
                            width,
                            height,
                            "Phase8d outer={}/{}: loosen={:.4} probe_score={:.6} \
                             accept<={:.6} → {}",
                            outer,
                            max_iters,
                            loosen_factor,
                            probe_score,
                            accept_threshold,
                            if pass { "ACCEPT" } else { "REJECT" }
                        );

                        if pass {
                            // Accept: copy probe into accepted state +
                            // shrink step for next iter.
                            accepted_qf_float.copy_from_slice(quant_field_float);
                            accepted_qf_u8.copy_from_slice(quant_field);
                            accepted_score = probe_score;
                            accepts += 1;
                            step *= 0.5;
                            // Bail early if step underflows perceptibility
                            // (qac differences below ~0.1% don't change
                            // quantized integer output).
                            if step < 0.001 {
                                break;
                            }
                        } else {
                            // Reject: revert quant_field_float AND qac
                            // to last accepted state. transform_out
                            // and recon_* buffers now hold the
                            // (rejected) probe's pixels — that's fine;
                            // the final SetQuantField below repopulates
                            // them via the post-Phase-8d finalization
                            // logic that mirrors the rejected state's
                            // last-accepted quant_field_float.
                            quant_field_float.copy_from_slice(&accepted_qf_float);
                            quant_field.copy_from_slice(&accepted_qf_u8);
                            rejects += 1;
                            // First reject: stop (we've found the
                            // cliff OR the seed loop's exit point
                            // already had no headroom).
                            break;
                        }
                    }

                    // Propagate the final accepted score into last_score
                    // so SeedOutcome.final_score reflects the
                    // post-tighten value (matters for the seed picker's
                    // accept_bound + mean_qf decision in the outer
                    // driver).
                    last_score = accepted_score;
                    debug_rect!(
                        "bfly/tighten",
                        0,
                        0,
                        width,
                        height,
                        "Phase8d EXIT accepts={} rejects={} final_score={:.6} final_step={:.4}",
                        accepts,
                        rejects,
                        accepted_score,
                        step
                    );
                    let _ = accepts;
                    let _ = rejects;
                }
            }
        }

        // Phase 8d finalization: regardless of whether the tighten pass
        // ran, write the current `quant_field_float` through
        // `quantize_quant_field(_, final_params.inv_scale)` to produce
        // the bitstream qac. When the tighten pass was active, this
        // pinned-params quantize matches the last accepted probe (so
        // `accepted_qf_u8` == `quant_field` is invariant). When the
        // tighten pass was skipped, this reproduces the pre-Phase-8d
        // final SetQuantField behaviour byte-for-byte (because
        // `final_params` was computed identically to the pre-Phase-8d
        // path).
        let qf_vec = quantize_quant_field(quant_field_float, final_params.inv_scale);
        quant_field.copy_from_slice(&qf_vec);

        let mean_qf = mean_qf_float(quant_field_float);
        Ok(SeedOutcome {
            params: final_params,
            quant_field: quant_field.to_vec(),
            quant_field_float: quant_field_float.to_vec(),
            final_score: last_score,
            mean_qf,
            k_init_mul,
        })
    }
}

/// Exact identity for the fixed-point shortcut, including signed zero.
#[cfg(feature = "butteraugli-loop")]
fn quant_fields_bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// Self-calibrated, scale-invariant perceptual steering state for
/// `PsyLoopMetric` under `PsySteeringPolicy::Auto`.
///
/// Anchors a per-frame distortion threshold `T_frame` from iteration 0's active
/// bit-mass weighted `tile_dist` distribution (eliminating all per-metric magic
/// constants and distance-dependent bitrate drift), optionally applies gentle
/// Lagrangian MSE sensitivity weighting so low-MSE smooth bokeh is never
/// starved, and drives JXL's convergent `update_field` schedule with closed-loop
/// rate-proxy protection.
#[cfg(feature = "butteraugli-loop")]
struct LagrangianLoopState {
    tile_bits: alloc::vec::Vec<f32>,
    tile_eff: alloc::vec::Vec<f32>,
    target_score_override: Option<f32>,
    base_rate: f64,
    last_rate: f64,
    p50_ref: f64,
    gamma_frame: f64,
    frame_target: f64,
}

#[cfg(feature = "butteraugli-loop")]
impl LagrangianLoopState {
    fn new(num_blocks: usize, target_score_override: Option<f32>) -> Self {
        Self {
            tile_bits: alloc::vec![0.0; num_blocks],
            tile_eff: alloc::vec![0.0; num_blocks],
            target_score_override,
            base_rate: 0.0,
            last_rate: 0.0,
            p50_ref: 1.0,
            gamma_frame: 1.0,
            frame_target: 0.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn measure_and_observe(
        &mut self,
        iter: usize,
        _ref_interleaved: &[f32],
        _recon_r: &[f32],
        _recon_g: &[f32],
        _recon_b: &[f32],
        _padded_width: usize,
        _width: usize,
        _height: usize,
        ac_strategy: &AcStrategyMap,
        quant_ac: &[alloc::vec::Vec<alloc::vec::Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
        _quant_field_float: &[f32],
        _current_params: &DistanceParams,
        _iter_score: f64,
    ) {
        let xsize_blocks = ac_strategy.xsize_blocks;
        let ysize_blocks = ac_strategy.ysize_blocks;
        self.tile_bits.fill(0.0);
        let mut total_rate = 0.0f64;

        for by in 0..ysize_blocks {
            for bx in 0..xsize_blocks {
                if !ac_strategy.is_first(bx, by) {
                    continue;
                }
                let covered_x = ac_strategy.covered_blocks_x(bx, by);
                let covered_y = ac_strategy.covered_blocks_y(bx, by);
                let mut ac_bits = 0.0f64;
                for sy in 0..covered_y {
                    let row_idx = by + sy;
                    for sx in 0..covered_x {
                        let col_idx = bx + sx;
                        for plane in quant_ac {
                            let cell = &plane[row_idx][col_idx];
                            let start_k = usize::from(sx == 0 && sy == 0);
                            for &c in &cell[start_k..] {
                                if c != 0 {
                                    let mag = c.unsigned_abs();
                                    let bits = 32 - mag.leading_zeros();
                                    ac_bits += 1.5 + f64::from(bits);
                                }
                            }
                        }
                    }
                }
                total_rate += ac_bits;
                let area = (covered_x * covered_y) as f32;
                let bits_per_block = (ac_bits as f32) / area.max(1.0);
                for sy in 0..covered_y {
                    for sx in 0..covered_x {
                        self.tile_bits[(by + sy) * xsize_blocks + (bx + sx)] = bits_per_block;
                    }
                }
            }
        }

        self.last_rate = total_rate.max(1.0);
        if iter == 0 {
            self.base_rate = self.last_rate;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_quant_field(
        &mut self,
        iter: usize,
        quant_field_float: &mut [f32],
        initial_quant_field_float: &[f32],
        tile_dist: &[f32],
        ac_strategy: &AcStrategyMap,
        qf_lower: f32,
        qf_higher: f32,
        inv_global_scale: f32,
        quantizer_scale: f32,
        target_distance: f32,
        is_screenshot: bool,
        good_block_pow: Option<f64>,
        k_init_mul: f64,
        iter_score: f64,
    ) {
        let xsize_blocks = ac_strategy.xsize_blocks;
        let ysize_blocks = ac_strategy.ysize_blocks;
        let num_blocks = xsize_blocks * ysize_blocks;
        if num_blocks == 0 {
            return;
        }

        // Self-calibrated spread- and scale-invariant steering:
        //   On iter 0, fit `(p50_ref, gamma_frame)` from the image's active
        //   bit-mass weighted tile_dist distribution so that heavy-tailed maps
        //   (e.g. multi-scale or quadratic energy maps) are compressed to a
        //   calibrated `p95/p50 <= 1.60` while well-behaved amplitude maps stay
        //   uncompressed (`gamma <= 1.0`), and freeze `frame_target` at the
        //   calibrated `p95`. Closed-loop AC bit-budget feedback keeps frame
        //   rate anchored across distances and content classes without any
        //   metric-specific constants.
        const CALIBRATED_SPREAD_TARGET: f64 = 1.60;
        const CALIBRATED_EARLY_CUR_POW: f64 = 0.25;
        const CALIBRATED_MAX_INCREASE: f64 = 1.50;

        if iter == 0 {
            let mut sum_area = 0.0f64;
            let mut sum_bits = 0.0f64;
            for by in 0..ysize_blocks {
                for bx in 0..xsize_blocks {
                    if !ac_strategy.is_first(bx, by) {
                        continue;
                    }
                    let area = (ac_strategy.covered_blocks_x(bx, by)
                        * ac_strategy.covered_blocks_y(bx, by))
                        as f64;
                    sum_bits += area * f64::from(self.tile_bits[by * xsize_blocks + bx]).max(0.0);
                    sum_area += area;
                }
            }
            let mean_bits = (sum_bits / sum_area.max(1.0)).max(1e-3);

            let mut pairs: alloc::vec::Vec<(f64, f64)> = alloc::vec::Vec::new();
            let mut total_w = 0.0f64;
            for by in 0..ysize_blocks {
                for bx in 0..xsize_blocks {
                    if !ac_strategy.is_first(bx, by) {
                        continue;
                    }
                    let area = (ac_strategy.covered_blocks_x(bx, by)
                        * ac_strategy.covered_blocks_y(bx, by))
                        as f64;
                    let idx = by * xsize_blocks + bx;
                    let td = f64::from(tile_dist[idx]).max(0.0);
                    let b = f64::from(self.tile_bits[idx]).max(0.0);
                    let w = area * (b + 0.05 * mean_bits);
                    if w > 0.0 {
                        pairs.push((td, w));
                        total_w += w;
                    }
                }
            }
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let weighted_q = |q: f64| -> f64 {
                let cutoff = total_w * q;
                let mut acc = 0.0f64;
                let mut val = 0.0f64;
                for &(v, w) in &pairs {
                    acc += w;
                    val = v;
                    if acc >= cutoff {
                        break;
                    }
                }
                val
            };
            let p50 = weighted_q(0.50);
            let p95 = weighted_q(0.95);
            if p95 <= 1e-18 {
                self.frame_target = 0.0;
                return;
            }
            let p50_safe = p50.max(p95 * 1e-3);
            let log_spread = (p95 / p50_safe).max(1.02).ln();
            self.p50_ref = p50_safe;
            self.gamma_frame = (CALIBRATED_SPREAD_TARGET.ln() / log_spread).clamp(0.14, 1.0);

            let mut t_cal = (p95 / p50_safe).powf(self.gamma_frame);
            if let Some(target_override) = self.target_score_override
                && iter_score.is_finite()
                && iter_score > 1e-12
                && target_override > 1e-9
            {
                let ratio = (f64::from(target_override) / iter_score).clamp(0.10, 10.0);
                t_cal *= ratio.powf(self.gamma_frame);
            }
            self.frame_target = t_cal;
        } else if self.target_score_override.is_none()
            && self.base_rate > 1.0
            && self.frame_target > 1e-12
        {
            // Closed-loop rate safety guard: prevent runaway bit inflation on
            // any image or distance.
            let rate_ratio = self.last_rate / self.base_rate;
            if rate_ratio > 1.02 {
                self.frame_target *= (rate_ratio / 1.02).powf(0.40);
            }
        }

        if !self.frame_target.is_finite() || self.frame_target <= 1e-12 {
            return;
        }

        // Map raw `tile_dist` onto the frozen calibrated scale.
        self.tile_eff.resize(num_blocks, 0.0);
        let inv_p50 = 1.0 / self.p50_ref.max(1e-18);
        let g = self.gamma_frame;
        for bi in 0..num_blocks {
            let td = f64::from(tile_dist[bi]).max(0.0);
            self.tile_eff[bi] = if td > 0.0 {
                (td * inv_p50).powf(g) as f32
            } else {
                0.0
            };
        }
        let eff_target = self.frame_target as f32;

        // Run JXL's convergent `update_field` schedule with capped step growth.
        const K_ORIGINAL_COMPARISON_ROUND: usize = 1;
        if iter == K_ORIGINAL_COMPARISON_ROUND {
            let k_one_minus_init_mul = 1.0 - k_init_mul;
            for bi in 0..num_blocks {
                let init_qf = f64::from(initial_quant_field_float[bi]);
                let cur_qf = f64::from(quant_field_float[bi]);
                let clamp_val = k_one_minus_init_mul * cur_qf + k_init_mul * init_qf;
                if cur_qf < clamp_val {
                    quant_field_float[bi] = (clamp_val as f32).clamp(qf_lower, qf_higher);
                }
            }
        }

        let _ = good_block_pow;
        let cur_pow: f64 = if iter < 2 {
            CALIBRATED_EARLY_CUR_POW
        } else {
            0.0
        };
        let max_increase: f64 = CALIBRATED_MAX_INCREASE.min(resolved_max_increase_with_class(
            f64::from(target_distance),
            is_screenshot,
        ));

        if cur_pow == 0.0 {
            adjust_late_quant_field(
                &mut quant_field_float[..num_blocks],
                &self.tile_eff[..num_blocks],
                eff_target,
                max_increase,
                inv_global_scale,
                quantizer_scale,
                qf_lower,
                qf_higher,
            );
        } else {
            for bi in 0..num_blocks {
                let diff_raw = self.tile_eff[bi] / eff_target;
                let diff = diff_raw.min(max_increase as f32);
                if diff <= 1.0 {
                    let factor = f64::from(diff.max(0.0)).powf(cur_pow) as f32;
                    quant_field_float[bi] *= factor;
                } else {
                    let old = quant_field_float[bi];
                    quant_field_float[bi] = old * diff;
                    let qf_old = (old * inv_global_scale + 0.5).floor() as i32;
                    let qf_new = (quant_field_float[bi] * inv_global_scale + 0.5).floor() as i32;
                    if qf_old == qf_new {
                        quant_field_float[bi] = old + quantizer_scale;
                    }
                }
                quant_field_float[bi] = quant_field_float[bi].clamp(qf_lower, qf_higher);
            }
        }
    }

    fn into_best(self) -> Option<(alloc::vec::Vec<f32>, DistanceParams, f64)> {
        None
    }
}

/// The stationary Step 8 transition used at every iteration from index 2.
/// Keep the arithmetic identical to the early-iteration bad-block branch.
#[cfg(feature = "butteraugli-loop")]
#[allow(clippy::too_many_arguments)]
fn adjust_late_quant_field(
    quant_field_float: &mut [f32],
    tile_dist: &[f32],
    effective_metric_target_distance: f32,
    max_increase: f64,
    inv_global_scale: f32,
    quantizer_scale: f32,
    qf_lower: f32,
    qf_higher: f32,
) {
    // Only adjust bad blocks (diff > 1.0)
    // (libjxl enc_adaptive_quantization.cc:1066-1086)
    for bi in 0..quant_field_float.len() {
        // butteraugli's ButteraugliReference is finite by
        // construction on any finite XYB input — non-finite
        // here is always an upstream bug. The 270-encode
        // trigger-fixture sweep + the math (XYB transform is
        // total on ℝ via cbrt + bias) prove these never fire
        // on legitimate input.
        assert!(
            tile_dist[bi].is_finite(),
            "butteraugli loop: non-finite tile_dist[{bi}] = {} \
         (upstream butteraugli should never produce non-finite)",
            tile_dist[bi]
        );
        assert!(
            quant_field_float[bi].is_finite(),
            "butteraugli loop: non-finite quant_field_float[{bi}] = {} \
         (clamps should keep this finite every iter)",
            quant_field_float[bi]
        );
        // cvvdp-fork Phase 4: diff_raw is the per-block bump
        // ratio in metric-direction units. Bitstream
        // `target_distance` is NOT used here — we want the
        // metric the buttloop is actually converging against.
        let diff_raw = tile_dist[bi] / effective_metric_target_distance;
        // W38-2 #3.1: cap the per-iter bump (no-op in HIGH
        // regime where max_increase = 100.0).
        let diff = diff_raw.min(max_increase as f32);
        if diff > 1.0 {
            let old = quant_field_float[bi];
            quant_field_float[bi] = old * diff;
            // Minimum step check: if rounding to integer quant produces
            // the same value, bump by one quantizer step
            // (libjxl: if (fi == pi) row_q[x] = old + quantizer.Scale())
            let qf_old = (old * inv_global_scale + 0.5).floor() as i32;
            let qf_new = (quant_field_float[bi] * inv_global_scale + 0.5).floor() as i32;
            if qf_old == qf_new {
                quant_field_float[bi] = old + quantizer_scale;
            }
        }
        quant_field_float[bi] = quant_field_float[bi].clamp(qf_lower, qf_higher);
    }
}

/// Mean of the float quant_field — the picker's smallest-bytes proxy
/// in [`VarDctEncoder::butteraugli_refine_quant_field`]. Larger mean
/// means coarser per-block quantization, which empirically correlates
/// with smaller encoded bytes on photographic content (fewer non-zero
/// AC coefficients → shorter Huffman/ANS streams). Computed in `f64`
/// to avoid catastrophic cancellation on large block counts.
#[cfg(feature = "butteraugli-loop")]
fn mean_qf_float(quant_field_float: &[f32]) -> f64 {
    if quant_field_float.is_empty() {
        return 0.0;
    }
    let sum: f64 = quant_field_float.iter().map(|&v| v as f64).sum();
    sum / quant_field_float.len() as f64
}

/// Debug hook for capturing the buttloop's internal reconstruction at the
/// final iteration. Off by default; gated by `feature = "__internal_recon_hook"`.
///
/// The hook is single-threaded by design (a global `Mutex<Option<...>>`) — it's
/// only meant for the Layer-1 drift-investigation test, which runs one encode
/// at a time. Concurrent encodes with capture enabled will race and one will
/// overwrite the other's recon.
///
/// The recon stored here is exactly what the buttloop measures butteraugli
/// against on its last iteration: planar linear RGB, cropped to (width, height),
/// AFTER reconstruct_xyb → gab_smooth → EPF → add_patches → add_splines →
/// xyb_to_linear_rgb_planar. If this diverges from what the user-facing decoder
/// produces from the shipped bitstream, the buttloop is targeting an image the
/// decoder never delivers — that's the drift root cause.
#[cfg(feature = "__internal_recon_hook")]
pub mod recon_hook {
    use alloc::vec::Vec;
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, PoisonError};

    /// Captured internal reconstruction: the exact planar linear RGB image the
    /// buttloop compared against the original on its final iteration.
    ///
    /// `r`, `g`, `b` are each `width * height` f32 in linear RGB (NOT sRGB).
    /// Values are NOT clamped to [0, 1] — the encoder operates on linear-light
    /// floats and may produce values slightly outside that range near saturation.
    #[derive(Clone)]
    pub struct InternalRecon {
        pub width: usize,
        pub height: usize,
        pub r: Vec<f32>,
        pub g: Vec<f32>,
        pub b: Vec<f32>,
        pub iter: usize,
        pub iters: usize,
        // Per-block strategy info for chunk-2 diff-map correlation.
        // Length: xsize_blocks * ysize_blocks, row-major.
        pub xsize_blocks: usize,
        pub ysize_blocks: usize,
        pub raw_strategy: Vec<u8>,
        pub is_first_block: Vec<bool>,
        pub quant_field_u8: Vec<u8>,
        // Per-tile CfL state used by the buttloop's reconstruction.
        // Length: xsize_tiles * ysize_tiles, row-major.
        pub xsize_tiles: usize,
        pub ysize_tiles: usize,
        pub cfl_ytox: Vec<i8>,
        pub cfl_ytob: Vec<i8>,
        // W44-112 Layer-1.5: `DistanceParams` the buttloop's FINAL iter used.
        // Compared against `ProductionQf` (captured after the post-buttloop
        // `transform_and_quantize_with_source`) to discriminate candidates
        // 1 (params drift) and 2 (sequential vs parallel).
        pub final_global_scale: i32,
        pub final_scale: f32,
        pub final_inv_scale: f32,
    }

    static CAPTURE_ENABLED: AtomicBool = AtomicBool::new(false);
    static LAST_RECON: Mutex<Option<InternalRecon>> = Mutex::new(None);

    /// Enable or disable capture. Defaults to disabled — even with the feature
    /// compiled in, no recon is captured unless this is set to `true`.
    pub fn set_capture_enabled(enabled: bool) {
        CAPTURE_ENABLED.store(enabled, Ordering::SeqCst);
    }

    /// Returns the current capture-enabled state. Called by the buttloop on
    /// every final iteration; cheap relaxed load.
    pub fn capture_enabled() -> bool {
        CAPTURE_ENABLED.load(Ordering::Relaxed)
    }

    /// W45-RECON (2026-09-22): per-iter recon-stats dump gate.
    /// `JXL_RECON_ALL_ITERS=1` env var; defaults off. Env is read once per
    /// buttloop iter — fine for diagnostics.
    pub fn all_iters_enabled() -> bool {
        std::env::var_os("JXL_RECON_ALL_ITERS").is_some()
    }

    /// Store the recon from the buttloop's final iteration. Overwrites any
    /// prior recon — pair with `take_last` to drain between encodes.
    pub fn store(recon: InternalRecon) {
        let mut guard = LAST_RECON.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = Some(recon);
    }

    /// Take (consume) the last captured recon, leaving `None` behind.
    /// Returns `None` if no encode has captured a recon since the last take
    /// (or since process start).
    pub fn take_last() -> Option<InternalRecon> {
        let mut guard = LAST_RECON.lock().unwrap_or_else(PoisonError::into_inner);
        guard.take()
    }

    // ═════════════════════════════════════════════════════════════════════════
    // W44-112: post-PRODUCTION quant_field capture
    //
    // The InternalRecon above captures the buttloop's FINAL-iter quant_field
    // (post-internal-AdjustQuantBlockAC). After the buttloop returns, the
    // production path runs `transform_and_quantize_with_source` again, which
    // applies AdjustQuantBlockAC a SECOND time via parallel groups — possibly
    // producing different `quant_adjustments` if `params` drifted, or if the
    // parallel-vs-sequential pattern compounds differently.
    //
    // W44-112's Layer-1.5 test compares INTERNAL quant_field vs PRODUCTION
    // quant_field per-block to discriminate W44-111 candidates 1 (params
    // drift), 2 (sequential vs parallel), and 3 (recon vs decoder).
    // ═════════════════════════════════════════════════════════════════════════

    /// Captured production-path quant_field (post-`transform_and_quantize_with_source`).
    /// Length = `xsize_blocks * ysize_blocks`, row-major.
    #[derive(Clone)]
    pub struct ProductionQf {
        pub xsize_blocks: usize,
        pub ysize_blocks: usize,
        pub quant_field_u8: Vec<u8>,
        /// `DistanceParams.global_scale` used by production transform.
        pub global_scale: i32,
        /// `DistanceParams.scale` used by production transform.
        pub scale: f32,
        /// `DistanceParams.inv_scale` used by production transform.
        pub inv_scale: f32,
    }

    static PROD_QF_CAPTURE_ENABLED: AtomicBool = AtomicBool::new(false);
    static LAST_PROD_QF: Mutex<Option<ProductionQf>> = Mutex::new(None);

    /// Enable or disable production-quant-field capture. Independent from
    /// `set_capture_enabled` (the recon hook) so callers can pay only the
    /// cost of the slot they need.
    pub fn set_production_qf_capture_enabled(enabled: bool) {
        PROD_QF_CAPTURE_ENABLED.store(enabled, Ordering::SeqCst);
    }

    /// Cheap relaxed read for the production-side capture point.
    pub fn production_qf_capture_enabled() -> bool {
        PROD_QF_CAPTURE_ENABLED.load(Ordering::Relaxed)
    }

    /// Store the production-path quant_field. Overwrites any prior capture.
    pub fn store_production_qf(qf: ProductionQf) {
        let mut guard = LAST_PROD_QF.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = Some(qf);
    }

    /// Take (consume) the last captured production quant_field.
    pub fn take_last_production_qf() -> Option<ProductionQf> {
        let mut guard = LAST_PROD_QF.lock().unwrap_or_else(PoisonError::into_inner);
        guard.take()
    }

    // ═════════════════════════════════════════════════════════════════════════
    // W44-116: per-step XYB capture
    //
    // The W44-113 audit ranked 4 candidates for the remaining R/G linear-RGB
    // residual between buttloop's internal recon and jxl-rs decoded output.
    // W44-114 ruled out AFV IDCT bit-parity. W44-115 (per-strategy IDCT
    // precision audit) — assume the IDCTs themselves are at parity. The
    // remaining candidates collapse to "which STEP of the buttloop's
    // recon-pipeline (reconstruct_xyb → gab_smooth → apply_epf → add_patches
    // → add_splines → xyb_to_linear_rgb_planar) is the divergent one?".
    //
    // The trick to identify the divergent step without needing a jxl-rs-side
    // intermediate dump: snapshot the XYB planes AFTER each step, then
    // convert each snapshot to linear-RGB via the SAME xyb_to_linear_rgb_planar
    // (parity-guaranteed). Each snapshot answers "what would the linear-RGB
    // output be if I stopped after step N?". The decoder always runs the
    // full pipeline, so:
    //
    //   step_div(N) = max_abs(linear_rgb_after_step_N, jxl_rs_linear_rgb)
    //
    // If the encoder pipeline is at parity with the decoder, step_div(N)
    // monotonically DECREASES as N advances through the pipeline (each
    // missing step is an error vs the decoder). If some step INCREASES
    // step_div, that step is the divergent one (it's pushing our pipeline
    // AWAY from the decoder's).
    //
    // For a divergent ordering, the FIRST step whose addition fails to
    // monotonically decrease step_div is the bug.
    // ═════════════════════════════════════════════════════════════════════════

    /// XYB planes captured AFTER each reconstruction step. All planes are
    /// `padded_width * padded_height` (not cropped). Use the existing
    /// `xyb_to_linear_rgb_planar` to convert to linear-RGB for comparison.
    ///
    /// Steps applied (in order):
    ///   1. `after_recon_xyb` — output of `reconstruct_xyb` (dequant + CfL +
    ///      LFFromDC + IDCT for all blocks). Always present.
    ///   2. `after_gab` — after `gab_smooth` if `enable_gaborish`; else None.
    ///   3. `after_epf` — after `apply_epf` if `epf_iters > 0`; else None.
    ///   4. `after_patches` — after `add_patches` if `patches_data` is Some;
    ///      else None.
    ///   5. `after_splines` — after `add_splines` if `splines_data` is Some;
    ///      else None.
    ///
    /// Each `Option<Xyb>` is `Some` iff that step was actually applied. The
    /// final `after_splines` (or the last `Some` step in the chain) should
    /// match the existing `InternalRecon::{r,g,b}` after xyb→RGB conversion.
    #[derive(Clone, Default)]
    pub struct Xyb {
        pub x: Vec<f32>,
        pub y: Vec<f32>,
        pub b: Vec<f32>,
    }

    /// W44-116 per-step XYB snapshots. See module docs above.
    #[derive(Clone)]
    pub struct StepXyb {
        pub padded_width: usize,
        pub padded_height: usize,
        pub width: usize,
        pub height: usize,
        /// Always present (first step always runs).
        pub after_recon_xyb: Xyb,
        pub after_gab: Option<Xyb>,
        pub after_epf: Option<Xyb>,
        pub after_patches: Option<Xyb>,
        pub after_splines: Option<Xyb>,
    }

    static STEPS_CAPTURE_ENABLED: AtomicBool = AtomicBool::new(false);
    static LAST_STEPS: Mutex<Option<StepXyb>> = Mutex::new(None);

    /// Enable/disable per-step XYB capture. Independent of the linear-RGB
    /// `set_capture_enabled` hook so callers can pay only the cost they need.
    /// Cost when enabled: 5 × 3 × padded_pixels f32 clones at the FINAL iter
    /// (negligible vs the buttloop itself which clones planes anyway).
    pub fn set_steps_capture_enabled(enabled: bool) {
        STEPS_CAPTURE_ENABLED.store(enabled, Ordering::SeqCst);
    }

    /// Cheap relaxed read for the per-step capture point.
    pub fn steps_capture_enabled() -> bool {
        STEPS_CAPTURE_ENABLED.load(Ordering::Relaxed)
    }

    /// Store the per-step XYB snapshot. Overwrites any prior capture.
    pub fn store_steps(steps: StepXyb) {
        let mut guard = LAST_STEPS.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = Some(steps);
    }

    /// Take (consume) the last per-step XYB snapshot.
    pub fn take_last_steps() -> Option<StepXyb> {
        let mut guard = LAST_STEPS.lock().unwrap_or_else(PoisonError::into_inner);
        guard.take()
    }
}

// ===== Distance-aware buttloop tuning unit tests (W38-2 #3.1) =====
//
// These tests share global atomic state with sweep harnesses. Run
// serially (`cargo test --lib -- --test-threads=1` if interleaved
// flakes appear). They mirror the GPU encoder's
// `forks/butteraugli_loop.rs::resolved_*` tests for parity.
#[cfg(all(test, feature = "butteraugli-loop"))]
mod fixed_point_tests {
    use super::{adjust_late_quant_field, quant_fields_bit_equal};

    #[test]
    fn identity_checks_bits_and_length() {
        assert!(quant_fields_bit_equal(&[0.25, 1.0], &[0.25, 1.0]));
        assert!(!quant_fields_bit_equal(&[0.0], &[-0.0]));
        assert!(!quant_fields_bit_equal(
            &[1.0],
            &[f32::from_bits(1.0f32.to_bits() + 1)]
        ));
        assert!(!quant_fields_bit_equal(&[1.0], &[1.0, 2.0]));
    }

    #[test]
    fn late_transition_saturates_above_target_and_repeats() {
        // The first block is already at its upper bound despite exceeding
        // target. The second reaches it now; the third meets the target.
        let mut q = [2.0, 1.0, 0.5];
        let tile_dist = [4.0, 4.0, 0.5];
        let step = |q: &mut [f32]| {
            adjust_late_quant_field(q, &tile_dist, 1.0, 100.0, 16.0, 0.0625, 0.25, 2.0);
        };
        step(&mut q);
        assert!(quant_fields_bit_equal(&q, &[2.0, 2.0, 0.5]));
        assert!(tile_dist[0] > 1.0 && tile_dist[1] > 1.0);
        let fixed = q;
        // Exercise every remaining adjustment in a 16-iteration schedule.
        for _ in 3..16 {
            step(&mut q);
            assert!(quant_fields_bit_equal(&q, &fixed));
        }
    }

    #[test]
    fn minimum_quantizer_step_prevents_a_false_fixed_point() {
        let mut q = [1.0];
        adjust_late_quant_field(&mut q, &[1.001], 1.0, 100.0, 16.0, 0.0625, 0.25, 2.0);
        assert_eq!(q[0].to_bits(), 1.0625f32.to_bits());
        assert!(!quant_fields_bit_equal(&q, &[1.0]));
    }
}

#[cfg(test)]
mod tuning_tests {
    // Constant-pinning tests deliberately assert relationships between
    // calibrated gate constants (CLAUDE.md "Invariant Preservation");
    // clippy::assertions_on_constants would flag every such pin.
    #![allow(clippy::assertions_on_constants)]

    use super::*;

    fn reset_overrides() {
        CUR_POW_X1000_LOW.store(i32::MIN, Ordering::Relaxed);
        CUR_POW_X1000_HIGH.store(i32::MIN, Ordering::Relaxed);
        LATE_CUR_POW_X1000.store(i32::MIN, Ordering::Relaxed);
        MAX_INCREASE_X1000_LOW.store(i32::MIN, Ordering::Relaxed);
        MAX_INCREASE_X1000_HIGH.store(i32::MIN, Ordering::Relaxed);
        MAX_INCREASE_X1000_HIGH_SCREENSHOT.store(i32::MIN, Ordering::Relaxed);
        DISTANCE_SPLIT_X1000.store(2000, Ordering::Relaxed);
    }

    #[test]
    fn resolved_cur_pow_uses_low_default_below_split() {
        reset_overrides();
        // d=1.0 < 2.0 → LOW regime.
        let v = resolved_cur_pow(0, 1.0);
        assert!(
            (v - DEFAULT_CUR_POW_LOW).abs() < 1e-9,
            "expected DEFAULT_CUR_POW_LOW={DEFAULT_CUR_POW_LOW}, got {v}"
        );
        // iter=1 also LOW regime.
        let v1 = resolved_cur_pow(1, 1.5);
        assert!((v1 - DEFAULT_CUR_POW_LOW).abs() < 1e-9);
    }

    #[test]
    fn resolved_cur_pow_uses_high_default_at_or_above_split() {
        reset_overrides();
        // d=2.0 >= 2.0 → HIGH regime.
        let v = resolved_cur_pow(0, 2.0);
        assert!(
            (v - DEFAULT_CUR_POW_HIGH).abs() < 1e-9,
            "expected DEFAULT_CUR_POW_HIGH={DEFAULT_CUR_POW_HIGH}, got {v}"
        );
        // d=3.0 — RD-pareto target; HIGH.
        let v3 = resolved_cur_pow(0, 3.0);
        assert!((v3 - DEFAULT_CUR_POW_HIGH).abs() < 1e-9);
    }

    #[test]
    fn resolved_cur_pow_zero_at_late_iterations() {
        reset_overrides();
        // iter >= 2 → 0.0 regardless of regime.
        assert_eq!(resolved_cur_pow(2, 1.0), 0.0);
        assert_eq!(resolved_cur_pow(3, 3.0), 0.0);
        assert_eq!(resolved_cur_pow(99, 5.0), 0.0);
    }

    #[test]
    fn resolved_cur_pow_with_strategy_exponent() {
        reset_overrides();
        // The gate's exponent replaces libjxl's at iterations 0 and 1 only.
        // d < split: the HIGH-regime override slot is not read.
        assert!((resolved_cur_pow_with(0, 1.0, Some(ZENJXL_CUR_POW)) - 0.5).abs() < 1e-9);
        assert!((resolved_cur_pow_with(1, 1.0, Some(ZENJXL_CUR_POW)) - 0.5).abs() < 1e-9);
        assert_eq!(resolved_cur_pow_with(2, 1.0, Some(ZENJXL_CUR_POW)), 0.0);
        assert!((resolved_cur_pow_with(0, 1.0, None) - DEFAULT_CUR_POW_LOW).abs() < 1e-9);
    }

    #[test]
    fn zenjxl_good_block_pow_keeps_libjxl_on_flat_colour() {
        use crate::vardct::encoder::ZenanalyzeProxies;
        let with_fcbr = |fcbr| ZenanalyzeProxies {
            m3_colourfulness: 20.0,
            flat_color_block_ratio: fcbr,
            edge_density: 0.1,
            luma_var: 2000.0,
        };
        assert_eq!(zenjxl_good_block_pow(None), ZENJXL_CUR_POW);
        assert_eq!(zenjxl_good_block_pow(Some(&with_fcbr(0.0))), ZENJXL_CUR_POW);
        assert_eq!(
            zenjxl_good_block_pow(Some(&with_fcbr(0.49))),
            ZENJXL_CUR_POW
        );
        assert_eq!(
            zenjxl_good_block_pow(Some(&with_fcbr(0.5))),
            DEFAULT_CUR_POW_LOW
        );
        assert_eq!(
            zenjxl_good_block_pow(Some(&with_fcbr(0.98))),
            DEFAULT_CUR_POW_LOW
        );
    }

    #[test]
    fn resolved_max_increase_picks_per_regime_default() {
        reset_overrides();
        let v_low = resolved_max_increase(1.0);
        assert!((v_low - DEFAULT_MAX_INCREASE_LOW).abs() < 1e-9);
        let v_high = resolved_max_increase(3.0);
        assert!((v_high - DEFAULT_MAX_INCREASE_HIGH).abs() < 1e-9);
        // Edge: exactly at split → HIGH.
        let v_split = resolved_max_increase(2.0);
        assert!((v_split - DEFAULT_MAX_INCREASE_HIGH).abs() < 1e-9);
    }

    #[test]
    fn override_round_trip_x1000() {
        reset_overrides();
        // Confirm the X1000 encoding round-trips through resolve helpers.
        CUR_POW_X1000_HIGH.store(350, Ordering::Relaxed); // 0.350
        let v = resolved_cur_pow(0, 3.0);
        assert!((v - 0.35).abs() < 1e-9, "got {v}");
        MAX_INCREASE_X1000_LOW.store(1500, Ordering::Relaxed); // 1.500
        let m = resolved_max_increase(1.0);
        assert!((m - 1.5).abs() < 1e-9, "got {m}");
        reset_overrides();
    }

    /// Production defaults must match libjxl
    /// `enc_adaptive_quantization.cc:1106` at every regime — both LOW
    /// and HIGH ship libjxl-faithful values until A/B sweeps find
    /// CPU-specific tuning that survives RD-pareto.
    ///
    /// The atomic-override scaffolding is intentional (sweep harnesses
    /// can override LOW), but production CPU encodes are byte-identical
    /// to pre-port behaviour.
    #[test]
    fn production_defaults_are_libjxl_faithful() {
        // libjxl `kPow = {0.2, 0.2, 0, 0, ...}` (one entry per iter).
        assert_eq!(DEFAULT_CUR_POW_LOW, 0.2);
        assert_eq!(DEFAULT_CUR_POW_HIGH, 0.2);
        // libjxl applies no cap to `diff = tile_dist / target_distance`.
        // Encode as 100.0 ("effectively infinite" — block diffs of
        // 100× would already saturate at qf_higher).
        assert_eq!(DEFAULT_MAX_INCREASE_LOW, 100.0);
        assert_eq!(DEFAULT_MAX_INCREASE_HIGH, 100.0);
        assert_eq!(DEFAULT_DISTANCE_SPLIT, 2.0);
    }

    /// W44-105: production seed-scale default for screenshot-class
    /// content at d>=2 in the buttloop. Empirically chosen from a
    /// scale sweep on the terminal e8 d=4 wedge cell (SCALE=4 hits
    /// +3.42 SSIM2 / +31% bytes vs baseline; higher values give bigger
    /// SSIM2 wins but cost more bytes; at SCALE=10 we still ship 14%
    /// fewer bytes than cjxl with matching SSIM2). 4.0 is the
    /// conservative balance — passes the +3 SSIM2 acceptance gate
    /// while staying ~30% smaller than cjxl on the wedge cell.
    ///
    /// Photo-class content is byte-identical to pre-W44-105 (scale=1.0).
    #[test]
    fn w44_105_default_screenshot_seed_scale_is_4() {
        assert_eq!(DEFAULT_BUTTLOOP_SCREENSHOT_QF_SEED_SCALE, 4.0);
        // The constant must be positive and finite — used as a multiplier
        // on the float quant field. Negative or NaN would silently corrupt
        // the loop's starting state.
        assert!(DEFAULT_BUTTLOOP_SCREENSHOT_QF_SEED_SCALE.is_finite());
        assert!(DEFAULT_BUTTLOOP_SCREENSHOT_QF_SEED_SCALE > 0.0);
    }

    /// W44-107: the lower-distance gate on the W44-105 seed-scale fix
    /// is `BUTTLOOP_QF_SEED_SCALE_MIN_DISTANCE = 3.5`. Raised from the
    /// original W44-105 value of 2.0 after the W44-106 ledger refresh
    /// flagged a FIXED→OPEN regression on `codec_wiki.png e8 d=3`.
    ///
    /// The constant MUST be a positive finite f32 — it is compared
    /// directly to `target_distance` (also f32 — `VarDctEncoder.distance`)
    /// so NaN / negative would silently disable the gate. 3.5 sits
    /// between d=3 (the regression cell) and d=4 (the largest W44-105
    /// win cluster), giving codec_wiki d=3 the pre-W44-105 byte-identical
    /// behaviour while preserving every d=4+ win.
    #[test]
    fn w44_107_seed_scale_min_distance_is_3p5() {
        assert_eq!(BUTTLOOP_QF_SEED_SCALE_MIN_DISTANCE, 3.5);
        assert!(BUTTLOOP_QF_SEED_SCALE_MIN_DISTANCE.is_finite());
        assert!(BUTTLOOP_QF_SEED_SCALE_MIN_DISTANCE > 0.0);
        // Must sit strictly between d=3 (the codec_wiki regression cell)
        // and d=4 (the largest W44-105 win cluster) so the gate boundary
        // can never re-engage on d=3 due to a floating-point coercion.
        assert!(BUTTLOOP_QF_SEED_SCALE_MIN_DISTANCE > 3.0);
        assert!(BUTTLOOP_QF_SEED_SCALE_MIN_DISTANCE <= 4.0);
    }

    /// W44-108: the sub-discriminator lower bound (admit d=2..3.5 fire
    /// for low-colour screenshots) MUST be 2.0 — recovers the 8 W44-105
    /// wins W44-107 sacrificed (terminal d=2/2.5/3, imac_g3 d=3,
    /// terminal e9 d=2.5, codec_wiki d=2/2.5 stay rejected via the
    /// `m3` gate).
    #[test]
    fn w44_108_seed_scale_sub_min_distance_is_2p0() {
        assert_eq!(BUTTLOOP_QF_SEED_SCALE_SUB_MIN_DISTANCE, 2.0);
        assert!(BUTTLOOP_QF_SEED_SCALE_SUB_MIN_DISTANCE.is_finite());
        assert!(BUTTLOOP_QF_SEED_SCALE_SUB_MIN_DISTANCE > 0.0);
        // Must be STRICTLY LESS than the W44-107 upper gate so the
        // sub-band is non-empty. Equality would collapse into the
        // W44-107-only gate.
        assert!(BUTTLOOP_QF_SEED_SCALE_SUB_MIN_DISTANCE < BUTTLOOP_QF_SEED_SCALE_MIN_DISTANCE);
    }

    /// W44-108: the colour separator MUST be 24.0 (was 30.0) — splits
    /// the measured sub-band winners (terminal M3 ≈ 14, imac_g3 ≈ 14,
    /// imac_dark ≈ 21 — per `examples/w44_108_proxy_probe.rs`) from
    /// BOTH codec_wiki (≈ 146, the W44-107 regression target) AND the
    /// GOAL_BEAT_CJXL wedge-2 misfire class (imazen-26 ai-products,
    /// M3 = 28.19 — smooth low-colour studio shots that pass every
    /// block-based screenshot proxy and took the lift into a distance-
    /// monotonicity violation at d ≥ 2). 24.0 is the ratio midpoint of
    /// winner-max 20.96 and misfire 28.19; re-bisection
    /// `benchmarks/qfseed_m3_rebisect_2026-06-12.{tsv,meta}` shows
    /// 40/40 gb82-sc protection cells byte-identical. Don't move again
    /// without re-running that A/B.
    #[test]
    fn w44_108_seed_scale_low_colour_m3_max_is_calibrated() {
        assert_eq!(BUTTLOOP_QF_SEED_SCALE_LOW_COLOUR_M3_MAX, 24.0);
        assert!(BUTTLOOP_QF_SEED_SCALE_LOW_COLOUR_M3_MAX.is_finite());
        assert!(BUTTLOOP_QF_SEED_SCALE_LOW_COLOUR_M3_MAX > 0.0);
        // Margin floor: must be > imac_dark's measured M3 = 21 by at
        // least 5× upper-bound headroom for natural variance, and must
        // be < codec_wiki's 146 by at least 4× margin.
        assert!(BUTTLOOP_QF_SEED_SCALE_LOW_COLOUR_M3_MAX > 21.0);
        assert!(BUTTLOOP_QF_SEED_SCALE_LOW_COLOUR_M3_MAX < 100.0);
    }

    #[test]
    fn distance_split_override_shifts_regime() {
        reset_overrides();
        // Lower the split to 1.0 — then d=1.5 is HIGH.
        DISTANCE_SPLIT_X1000.store(1000, Ordering::Relaxed);
        let v = resolved_cur_pow(0, 1.5);
        assert!((v - DEFAULT_CUR_POW_HIGH).abs() < 1e-9, "got {v}");
        reset_overrides();
    }

    // ===== W39-2 (WF3 fix): screenshot-class HIGH-regime cap tests =====

    /// `resolved_max_increase_with_class(d, false)` is byte-identical to
    /// `resolved_max_increase(d)` at every regime — photo class is the
    /// pre-W39-2 path.
    #[test]
    fn class_blind_resolver_byte_identical_to_legacy() {
        reset_overrides();
        for &d in &[0.5_f64, 1.0, 1.5, 1.99, 2.0, 3.0, 4.0, 5.0] {
            let legacy = resolved_max_increase(d);
            let class_blind = resolved_max_increase_with_class(d, false);
            assert!(
                (legacy - class_blind).abs() < 1e-9,
                "d={d}: legacy={legacy} class_blind={class_blind}",
            );
        }
    }

    /// Screenshot class at LOW regime uses LOW slot (the WF3 fix
    /// applies to HIGH only — LOW is W39-1 territory and the literal
    /// GPU LOW tuning regressed CPU; we don't add a screenshot LOW
    /// branch here).
    #[test]
    fn screenshot_class_low_regime_uses_low_default() {
        reset_overrides();
        let v = resolved_max_increase_with_class(1.0, true);
        assert!(
            (v - DEFAULT_MAX_INCREASE_LOW).abs() < 1e-9,
            "screenshot LOW: expected DEFAULT_MAX_INCREASE_LOW={DEFAULT_MAX_INCREASE_LOW}, got {v}"
        );
        // Edge: d just below split → LOW.
        let v2 = resolved_max_increase_with_class(1.99, true);
        assert!((v2 - DEFAULT_MAX_INCREASE_LOW).abs() < 1e-9, "got {v2}");
    }

    /// Screenshot class at HIGH regime, unmodified slot, picks the
    /// screenshot default. With both defaults at `100.0` ("no cap")
    /// the result must equal `100.0` exactly — hash-locks rely on this.
    #[test]
    fn screenshot_class_high_regime_unmodified_picks_screenshot_default() {
        reset_overrides();
        let v = resolved_max_increase_with_class(3.0, true);
        // Both DEFAULT_MAX_INCREASE_HIGH (100.0) and
        // DEFAULT_MAX_INCREASE_HIGH_SCREENSHOT (100.0) are at "no
        // cap"; the .min() picks 100.0 deterministically.
        assert!(
            (v - DEFAULT_MAX_INCREASE_HIGH_SCREENSHOT).abs() < 1e-9,
            "expected DEFAULT_MAX_INCREASE_HIGH_SCREENSHOT={DEFAULT_MAX_INCREASE_HIGH_SCREENSHOT}, got {v}"
        );
        // Edge: exactly at split → HIGH branch fires.
        let v_split = resolved_max_increase_with_class(2.0, true);
        assert!(
            (v_split - DEFAULT_MAX_INCREASE_HIGH_SCREENSHOT).abs() < 1e-9,
            "got {v_split}"
        );
    }

    /// Sweep override on the screenshot slot is honoured only for
    /// screenshot-class HIGH lookups. Photo class (and LOW) stay on
    /// the legacy slots — critical so production photo encodes are
    /// byte-identical to pre-W39-2 when the harness is running.
    #[test]
    fn screenshot_override_only_affects_screenshot_high() {
        reset_overrides();
        // Set screenshot HIGH cap to 1.5.
        MAX_INCREASE_X1000_HIGH_SCREENSHOT.store(1500, Ordering::Relaxed);

        // Screenshot HIGH → reads override.
        let v_s = resolved_max_increase_with_class(3.0, true);
        assert!(
            (v_s - 1.5).abs() < 1e-9,
            "screenshot HIGH: expected 1.5, got {v_s}"
        );

        // Photo HIGH → reads legacy HIGH slot (default 100.0).
        let v_p = resolved_max_increase_with_class(3.0, false);
        assert!(
            (v_p - DEFAULT_MAX_INCREASE_HIGH).abs() < 1e-9,
            "photo HIGH: expected DEFAULT_MAX_INCREASE_HIGH={DEFAULT_MAX_INCREASE_HIGH}, got {v_p}"
        );

        // Screenshot LOW → reads LOW slot (default 100.0), unaffected
        // by the HIGH screenshot override.
        let v_sl = resolved_max_increase_with_class(1.0, true);
        assert!(
            (v_sl - DEFAULT_MAX_INCREASE_LOW).abs() < 1e-9,
            "screenshot LOW: expected DEFAULT_MAX_INCREASE_LOW={DEFAULT_MAX_INCREASE_LOW}, got {v_sl}"
        );

        // Photo LOW → reads LOW slot (default 100.0).
        let v_pl = resolved_max_increase_with_class(1.0, false);
        assert!(
            (v_pl - DEFAULT_MAX_INCREASE_LOW).abs() < 1e-9,
            "photo LOW: expected DEFAULT_MAX_INCREASE_LOW={DEFAULT_MAX_INCREASE_LOW}, got {v_pl}"
        );
        reset_overrides();
    }

    /// When BOTH the shared HIGH slot and the screenshot HIGH slot are
    /// overridden, the screenshot HIGH lookup must pick the
    /// *more-restrictive* (lower) cap. This lets a sweep harness pin
    /// the shared HIGH cap to 1.5 (e.g., for cross-class
    /// experimentation) without losing the screenshot-specific
    /// override of 1.3 if it's also set.
    #[test]
    fn screenshot_high_picks_min_of_shared_and_screenshot_slots() {
        reset_overrides();
        // Shared HIGH = 2.0, screenshot HIGH = 1.3 → expect 1.3.
        MAX_INCREASE_X1000_HIGH.store(2000, Ordering::Relaxed);
        MAX_INCREASE_X1000_HIGH_SCREENSHOT.store(1300, Ordering::Relaxed);
        let v = resolved_max_increase_with_class(3.0, true);
        assert!((v - 1.3).abs() < 1e-9, "expected 1.3, got {v}");

        // Reverse: shared HIGH = 1.3, screenshot HIGH = 2.0 → expect 1.3.
        MAX_INCREASE_X1000_HIGH.store(1300, Ordering::Relaxed);
        MAX_INCREASE_X1000_HIGH_SCREENSHOT.store(2000, Ordering::Relaxed);
        let v = resolved_max_increase_with_class(3.0, true);
        assert!((v - 1.3).abs() < 1e-9, "expected 1.3, got {v}");
        reset_overrides();
    }

    /// W39-2 default-off invariant: the screenshot HIGH default
    /// constant is 100.0 ("no cap"). This guards against accidentally
    /// flipping the default before the sweep has identified a winning
    /// cap value. Once the sweep is analysed and a value chosen, flip
    /// the constant AND update this test.
    #[test]
    fn screenshot_high_default_is_no_cap_until_sweep_lands() {
        // Currently 100.0 (default-off) — pending sweep results from
        // `examples/buttloop_screenshot_cap_sweep.rs`.
        assert_eq!(DEFAULT_MAX_INCREASE_HIGH_SCREENSHOT, 100.0);
        // The classifier threshold reuses the same `95.0` value as
        // splines::looks_like_screenshot / encoder.rs's
        // CONTENT_AWARE_SCREENSHOT_MEDIAN_THRESHOLD so we don't have
        // a third boundary to maintain.
        assert_eq!(SCREENSHOT_MEDIAN_THRESHOLD, 95.0);
    }

    // W44-109: resolved_adaptive_quant_qf_seed_scale tests.

    #[test]
    fn w44_109_high_effort_returns_1_to_avoid_double_scale() {
        // e>=8 → W44-105 buttloop owns the scale. Helper returns 1.0
        // (no double-apply).
        for effort in 8..=12 {
            assert_eq!(
                resolved_adaptive_quant_qf_seed_scale(effort, 2, true, 4.0, Some(14.0)),
                1.0,
                "effort {effort} should return 1.0 (W44-105 buttloop path)"
            );
        }
    }

    #[test]
    fn w44_109_buttloop_iters_gt_0_returns_1() {
        // Even at low effort, if the caller pinned butteraugli_iters,
        // the W44-105 path will run — don't double-apply.
        assert_eq!(
            resolved_adaptive_quant_qf_seed_scale(7, 2, true, 4.0, Some(14.0)),
            1.0
        );
    }

    #[test]
    fn w44_109_non_screenshot_returns_1() {
        // Photo content (mask1x1 median ≤ 95) → is_screenshot=false →
        // helper returns 1.0. Verifies "do not regress photos" guarantee.
        assert_eq!(
            resolved_adaptive_quant_qf_seed_scale(5, 0, false, 4.0, Some(14.0)),
            1.0
        );
        assert_eq!(
            resolved_adaptive_quant_qf_seed_scale(6, 0, false, 4.0, Some(50.0)),
            1.0
        );
    }

    #[test]
    fn w44_109_low_distance_returns_1() {
        // d < SUB_MIN_DISTANCE (=2.0) → never fires regardless of m3.
        assert_eq!(
            resolved_adaptive_quant_qf_seed_scale(5, 0, true, 1.9, Some(14.0)),
            1.0
        );
        // d >= 2.0 but < 3.5 AND m3 missing → W44-108 sub-gate can't fire.
        assert_eq!(
            resolved_adaptive_quant_qf_seed_scale(5, 0, true, 2.5, None),
            1.0
        );
    }

    #[test]
    fn w44_109_high_distance_fires_on_screenshot() {
        // d >= W44-107 threshold (3.5) → fires for is_screenshot
        // regardless of m3 value. Effort-dependent magnitude:
        // e5/e6 = E5_E6 constant; e7 = E7 constant.
        for effort in 5..=6u8 {
            for dist in [3.5_f32, 4.0, 5.0, 6.0].iter() {
                let v = resolved_adaptive_quant_qf_seed_scale(effort, 0, true, *dist, None);
                assert!(
                    (v - DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E5_E6).abs() < 1e-9,
                    "effort {effort} d={dist} m3=None: expected {DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E5_E6}, got {v}"
                );
                let v = resolved_adaptive_quant_qf_seed_scale(effort, 0, true, *dist, Some(14.0));
                assert!(
                    (v - DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E5_E6).abs() < 1e-9,
                    "effort {effort} d={dist} m3=14: expected {DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E5_E6}, got {v}"
                );
            }
        }
        // e7 uses the higher constant.
        for dist in [3.5_f32, 4.0, 5.0, 6.0].iter() {
            let v = resolved_adaptive_quant_qf_seed_scale(7, 0, true, *dist, None);
            assert!(
                (v - DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E7).abs() < 1e-9,
                "e7 d={dist}: expected {DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E7}, got {v}"
            );
        }
    }

    #[test]
    fn w44_109_w44_108_sub_gate_fires_on_low_colour() {
        // d ∈ [2.0, 3.5) AND m3 < 30 → W44-108 sub-discriminator
        // engages (terminal/imac_g3/imac_dark-class). Magnitude follows
        // the same effort split.
        for dist in [2.0_f32, 2.5, 3.0, 3.4].iter() {
            let v = resolved_adaptive_quant_qf_seed_scale(5, 0, true, *dist, Some(14.0));
            assert!(
                (v - DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E5_E6).abs() < 1e-9,
                "e5 d={dist} m3=14: expected {DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E5_E6}, got {v}"
            );
            let v = resolved_adaptive_quant_qf_seed_scale(7, 0, true, *dist, Some(14.0));
            assert!(
                (v - DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E7).abs() < 1e-9,
                "e7 d={dist} m3=14: expected {DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E7}, got {v}"
            );
        }
    }

    #[test]
    fn w44_109_w44_108_sub_gate_skips_on_high_colour() {
        // codec_wiki-class (m3 = 146) at d=3.0 → sub-gate REJECTS,
        // preserves codec_wiki d=3 (W44-107/108 design intent).
        for dist in [2.0_f32, 2.5, 3.0, 3.4].iter() {
            let v = resolved_adaptive_quant_qf_seed_scale(5, 0, true, *dist, Some(146.0));
            assert_eq!(v, 1.0, "d={dist} m3=146 must NOT fire (codec_wiki class)");
        }
    }

    #[test]
    fn w44_109_default_scales_documented_magnitudes() {
        // W44-109 e5/e6 = 2.0, e7 = 3.0 — both LOWER than W44-105's 4.0
        // because there's no buttloop settling. Asserting the
        // documented values so empirical re-tuning lands a code review.
        assert_eq!(DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E5_E6, 2.0);
        assert_eq!(DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E7, 3.0);
        // W44-105 (e>=8 with buttloop) stays at 4.0.
        assert_eq!(DEFAULT_BUTTLOOP_SCREENSHOT_QF_SEED_SCALE, 4.0);
    }

    #[test]
    fn w44_109_default_max_effort_is_7() {
        // Gate fires at e ∈ {5, 6, 7}; e>=8 is owned by W44-105.
        assert_eq!(ADAPTIVE_QUANT_QF_SEED_SCALE_MAX_EFFORT, 7);
    }

    // W44-176: terminal-class exclude sub-discriminator tests.

    /// Helper: construct a `ZenanalyzeProxies` with the W44-176-relevant
    /// fields set. The other proxies (m3, edge_density) are unused by
    /// `w44_176_is_terminal_class` so default to representative values.
    fn proxies(luma_var: f32, fcbr: f32, m3: f32) -> crate::vardct::encoder::ZenanalyzeProxies {
        crate::vardct::encoder::ZenanalyzeProxies {
            m3_colourfulness: m3,
            flat_color_block_ratio: fcbr,
            edge_density: 0.087, // terminal-like default
            luma_var,
        }
    }

    fn proxies_edge(
        luma_var: f32,
        fcbr: f32,
        m3: f32,
        edge_density: f32,
    ) -> crate::vardct::encoder::ZenanalyzeProxies {
        crate::vardct::encoder::ZenanalyzeProxies {
            m3_colourfulness: m3,
            flat_color_block_ratio: fcbr,
            edge_density,
            luma_var,
        }
    }

    /// W44-230 exclude matrix: probe-measured proxies from the
    /// 2026-08-20 imazen-26 train-legal hunt
    /// (`benchmarks/imazen26_hunt_2026-08-20.md`). Sub-band cell
    /// (d=2.0, low-colour, saturated p25) so the W44-108 path admits;
    /// the W44-230 exclude must then fire ONLY on the textured
    /// misfires.
    #[test]
    fn w44_230_excludes_textured_misfires_keeps_ui_winners() {
        let cells = [
            // (name, lv, fcbr, m3, edge, expect_excluded)
            ("8028_product_capture", 3889.0, 0.801, 11.01, 0.099, true),
            ("6006_bilevel_scan", 3245.0, 0.875, 0.0, 0.055, true),
            ("imac_g3", 5244.0, 0.775, 14.29, 0.131, false),
            ("windows", 3434.0, 0.769, 20.04, 0.129, false),
            ("imac_dark", 3303.0, 0.728, 20.96, 0.152, false),
            ("gmessages", 1046.0, 0.899, 10.16, 0.048, false),
            ("gui", 1051.0, 0.858, 10.05, 0.069, false),
            ("graph", 415.0, 0.809, 11.75, 0.079, false),
            ("8106_web_text", 1430.0, 0.738, 19.92, 0.151, false),
        ];
        for (name, lv, fcbr, m3, edge, expect_excluded) in cells {
            let p = proxies_edge(lv, fcbr, m3, edge);
            let scale = resolved_adaptive_quant_qf_seed_scale_with_policy(
                7,
                0,
                true,
                2.0,
                Some(m3),
                Some(99.0), // saturated p25 — the task-12 gate admits
                crate::api::AdaptiveQuantQfSeedPolicy::AutoScalePerEffort,
                Some(&p),
                false, // terminal_class_exclude off — isolate W44-230
                false, // high_colour_class_exclude
                true,  // textured_low_colour_exclude ON (Zenjxl default)
                None,  // learned_subband_bad (W44-231 tests cover)
            );
            if expect_excluded {
                assert_eq!(scale, 1.0, "{name} must be excluded by W44-230");
            } else {
                assert_eq!(
                    scale, DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E7,
                    "{name} must keep the W44-109 lift"
                );
            }
        }
    }

    /// W44-230 off (Libjxl/LeanFaster) preserves pre-W44-230 behaviour
    /// on the misfire proxies.
    #[test]
    fn w44_230_exclude_off_preserves_lift() {
        let p = proxies_edge(3889.0, 0.801, 11.01, 0.099);
        let scale = resolved_adaptive_quant_qf_seed_scale_with_policy(
            7,
            0,
            true,
            2.0,
            Some(11.01),
            Some(99.0),
            crate::api::AdaptiveQuantQfSeedPolicy::AutoScalePerEffort,
            Some(&p),
            false,
            false,
            false, // textured_low_colour_exclude OFF
            None,  // learned_subband_bad
        );
        assert_eq!(scale, DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E7);
    }

    /// W44-230 is scoped to the LOW-COLOUR band: a high-colour cell with
    /// textured proxies is untouched by it (the high-colour main band
    /// stays ledger-#32 territory).
    #[test]
    fn w44_230_high_colour_band_unaffected() {
        let p = proxies_edge(4149.0, 0.780, 43.88, 0.092); // 9016 proxies
        let scale = resolved_adaptive_quant_qf_seed_scale_with_policy(
            7,
            0,
            true,
            4.0, // main band
            Some(43.88),
            None,
            crate::api::AdaptiveQuantQfSeedPolicy::AutoScalePerEffort,
            Some(&p),
            false,
            false,
            true, // W44-230 ON — must not fire outside low-colour
            None, // learned_subband_bad
        );
        assert_eq!(scale, DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E7);
    }

    #[test]
    fn w44_176_is_terminal_class_terminal_fires() {
        // terminal proxies (W44-176 probe): luma_var=1706, fcbr=0.833
        let p = proxies(1706.0, 0.833, 13.85);
        assert!(
            w44_176_is_terminal_class(Some(&p)),
            "terminal proxies must fire the discriminator"
        );
    }

    #[test]
    fn w44_176_is_terminal_class_keep_fire_screens_rejected() {
        // graph: luma_var=415 (BELOW band) → rejected
        assert!(!w44_176_is_terminal_class(Some(&proxies(
            415.0, 0.809, 11.75
        ))));
        // imac_g3: luma_var=5244 (ABOVE band) → rejected
        assert!(!w44_176_is_terminal_class(Some(&proxies(
            5244.0, 0.775, 14.29
        ))));
        // imac_dark: luma_var=3303 (ABOVE band) → rejected
        assert!(!w44_176_is_terminal_class(Some(&proxies(
            3303.0, 0.728, 20.96
        ))));
        // gmessages: luma_var=1046 (BELOW band) → rejected
        assert!(!w44_176_is_terminal_class(Some(&proxies(
            1046.0, 0.899, 10.16
        ))));
        // gui: luma_var=1051 (BELOW band) → rejected
        assert!(!w44_176_is_terminal_class(Some(&proxies(
            1051.0, 0.858, 10.05
        ))));
    }

    #[test]
    fn w44_176_is_terminal_class_photos_rejected() {
        // 1418519: luma_var=1620 in band but fcbr=0.098 ≪ 0.70 → rejected
        assert!(!w44_176_is_terminal_class(Some(&proxies(
            1620.0, 0.098, 36.84
        ))));
        // 1531677: luma_var=2068 in band but fcbr=0.000 → rejected
        assert!(!w44_176_is_terminal_class(Some(&proxies(
            2068.0, 0.000, 12.30
        ))));
        // 1420710: luma_var=2171 in band but fcbr=0.000 → rejected
        assert!(!w44_176_is_terminal_class(Some(&proxies(
            2171.0, 0.000, 32.93
        ))));
        // 2389166: luma_var=1920 in band but fcbr=0.134 → rejected
        assert!(!w44_176_is_terminal_class(Some(&proxies(
            1920.0, 0.134, 48.00
        ))));
    }

    #[test]
    fn w44_176_is_terminal_class_none_proxies_rejected() {
        // No proxies = streaming / animation / non-sRGB-u8 layout → never fire
        assert!(!w44_176_is_terminal_class(None));
    }

    #[test]
    fn w44_176_constants_are_documented_values() {
        // Guard against accidental constant flips; these tie the
        // discriminator to the W44-176 probe corpus measurements.
        assert_eq!(W44_176_TERMINAL_CLASS_LUMA_VAR_MIN, 1500.0);
        assert_eq!(W44_176_TERMINAL_CLASS_LUMA_VAR_MAX, 2200.0);
        assert_eq!(W44_176_TERMINAL_CLASS_FCBR_MIN, 0.70);
    }

    #[test]
    fn w44_176_exclude_suppresses_gate_for_terminal() {
        // With `terminal_class_exclude = true` AND terminal proxies, the
        // W44-109 lift is suppressed (returns 1.0) even when the W44-108
        // sub-gate would fire (d=4, m3=14 low_colour, is_screenshot).
        let p = proxies(1706.0, 0.833, 13.85);
        let scale = resolved_adaptive_quant_qf_seed_scale_with_policy(
            7,
            0,
            true,
            4.0,
            Some(13.85),
            None, // mask1x1_p25 — main band (d=4.0); sub-band p25 gate n/a
            crate::api::AdaptiveQuantQfSeedPolicy::AutoScalePerEffort,
            Some(&p),
            true,  // terminal_class_exclude
            false, // high_colour_class_exclude
            false, // textured_low_colour_exclude (W44-230 has its own tests)
            None,  // learned_subband_bad (W44-231 has its own tests)
        );
        assert_eq!(
            scale, 1.0,
            "W44-176 exclude should suppress the W44-109 lift on terminal proxies"
        );
    }

    #[test]
    fn w44_176_exclude_off_preserves_w44_109_lift_for_terminal() {
        // With `terminal_class_exclude = false`, the W44-109 lift still
        // fires on terminal proxies — Libjxl/LeanFaster strategies must
        // see the same behaviour as pre-W44-176.
        let p = proxies(1706.0, 0.833, 13.85);
        let scale = resolved_adaptive_quant_qf_seed_scale_with_policy(
            7,
            0,
            true,
            4.0,
            Some(13.85),
            None, // mask1x1_p25 — main band (d=4.0); sub-band p25 gate n/a
            crate::api::AdaptiveQuantQfSeedPolicy::AutoScalePerEffort,
            Some(&p),
            false, // terminal_class_exclude OFF
            false, // high_colour_class_exclude
            false, // textured_low_colour_exclude (W44-230 has its own tests)
            None,  // learned_subband_bad (W44-231 has its own tests)
        );
        assert_eq!(
            scale, DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E7,
            "W44-176 exclude OFF must preserve W44-109 lift on terminal"
        );
    }

    #[test]
    fn w44_176_exclude_preserves_lift_for_keep_fire_screens() {
        // graph, imac_g3, imac_dark, gmessages, gui all FAIL the
        // W44-176 discriminator and KEEP the W44-109 lift regardless
        // of `terminal_class_exclude` (Zenjxl default `true`).
        let keep_fire = [
            ("graph", 415.0, 0.809, 11.75),
            ("imac_g3", 5244.0, 0.775, 14.29),
            ("imac_dark", 3303.0, 0.728, 20.96),
            ("gmessages", 1046.0, 0.899, 10.16),
            ("gui", 1051.0, 0.858, 10.05),
        ];
        for (name, lv, fcbr, m3) in keep_fire {
            let p = proxies(lv, fcbr, m3);
            let scale = resolved_adaptive_quant_qf_seed_scale_with_policy(
                7,
                0,
                true,
                4.0,
                Some(m3),
                None, // mask1x1_p25 — main band (d=4.0); sub-band p25 gate n/a
                crate::api::AdaptiveQuantQfSeedPolicy::AutoScalePerEffort,
                Some(&p),
                true,  // terminal_class_exclude ON
                false, // high_colour_class_exclude
                false, // textured_low_colour_exclude (W44-230 has its own tests)
                None,  // learned_subband_bad (W44-231 has its own tests)
            );
            assert_eq!(
                scale, DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E7,
                "{name} must keep W44-109 lift (fails W44-176 discriminator)"
            );
        }
    }

    // W44-145: per-block adaptive qac scaling tests.

    #[test]
    fn w44_145_per_block_scale_collapses_when_full_scale_is_1() {
        // When the outer W44-109 gate doesn't fire, full_scale == 1.0;
        // per-block scale must be exactly 1.0 regardless of mask value
        // (no per-block compute should run, but the helper still
        // short-circuits defensively).
        assert_eq!(w44_145_per_block_qf_scale(0.0, 1.0), 1.0);
        assert_eq!(w44_145_per_block_qf_scale(50.0, 1.0), 1.0);
        assert_eq!(w44_145_per_block_qf_scale(100.0, 1.0), 1.0);
    }

    #[test]
    fn w44_145_per_block_scale_high_mask_returns_1() {
        // Blank background blocks (mask saturates near 100) → return 1.0
        // (no scaling), matching cjxl's qac ≈ 7 in those regions.
        assert_eq!(w44_145_per_block_qf_scale(99.5, 2.0), 1.0);
        assert_eq!(w44_145_per_block_qf_scale(100.0, 2.0), 1.0);
        assert_eq!(w44_145_per_block_qf_scale(150.0, 3.0), 1.0);
    }

    #[test]
    fn w44_145_per_block_scale_low_mask_returns_full() {
        // Text-glyph blocks (mask ≤ LOW threshold) → return full W44-109
        // scale, matching cjxl's qac ≈ 97 in those regions.
        let e5_full = DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E5_E6;
        let e7_full = DEFAULT_ADAPTIVE_QUANT_SCREENSHOT_QF_SEED_SCALE_E7;
        assert_eq!(
            w44_145_per_block_qf_scale(W44_145_PER_BLOCK_MASK_LOW, e5_full),
            e5_full
        );
        assert_eq!(w44_145_per_block_qf_scale(50.0, e5_full), e5_full);
        assert_eq!(w44_145_per_block_qf_scale(20.0, e7_full), e7_full);
        assert_eq!(w44_145_per_block_qf_scale(0.0, e7_full), e7_full);
    }

    #[test]
    fn w44_145_per_block_scale_interpolates_linearly() {
        // Midpoint of [70, 99.5] is 84.75; at full_scale = 2.0 returns
        // 1.0 + 0.5 * (2.0 - 1.0) = 1.5.
        let mid = (W44_145_PER_BLOCK_MASK_LOW + W44_145_PER_BLOCK_MASK_HIGH) * 0.5;
        let v = w44_145_per_block_qf_scale(mid, 2.0);
        assert!(
            (v - 1.5).abs() < 1e-6,
            "midpoint scale: expected 1.5, got {v}"
        );
        // 1/4 from HIGH: t = 0.25 → scale = 1.0 + 0.25 * (3.0 - 1.0) = 1.5
        let quarter_high = W44_145_PER_BLOCK_MASK_HIGH
            - 0.25 * (W44_145_PER_BLOCK_MASK_HIGH - W44_145_PER_BLOCK_MASK_LOW);
        let v = w44_145_per_block_qf_scale(quarter_high, 3.0);
        assert!(
            (v - 1.5).abs() < 1e-5,
            "quarter-from-HIGH e7 scale: expected 1.5, got {v}"
        );
    }

    #[test]
    fn w44_145_per_block_scale_monotonic_in_mask() {
        // As mask drops from HIGH to LOW, scale rises monotonically from
        // 1.0 to full_scale. This invariant catches sign flips or
        // accidental clamping bugs.
        let full = 2.0_f32;
        let mut prev = 1.0_f32;
        let n_steps = 32_usize;
        for i in 0..=n_steps {
            let frac = i as f32 / n_steps as f32;
            let mask = W44_145_PER_BLOCK_MASK_HIGH
                - frac * (W44_145_PER_BLOCK_MASK_HIGH - W44_145_PER_BLOCK_MASK_LOW);
            let v = w44_145_per_block_qf_scale(mask, full);
            assert!(
                v >= prev - 1e-6,
                "monotonicity broken at mask={mask}: scale {v} < prev {prev}"
            );
            prev = v;
        }
        // Endpoints: HIGH → 1.0, LOW → full
        let lo = w44_145_per_block_qf_scale(W44_145_PER_BLOCK_MASK_LOW, full);
        let hi = w44_145_per_block_qf_scale(W44_145_PER_BLOCK_MASK_HIGH, full);
        assert!((lo - full).abs() < 1e-6);
        assert!((hi - 1.0).abs() < 1e-6);
    }

    #[test]
    fn w44_145_per_block_mask_mean_uniform_field() {
        // 2x2 blocks (16x16 padded plane), mask = uniform 100.0 → every
        // block mean = 100.0.
        let xsize_blocks = 2;
        let ysize_blocks = 2;
        let padded_width = xsize_blocks * 8;
        let padded_height = ysize_blocks * 8;
        let mask = vec![100.0_f32; padded_width * padded_height];
        let means = per_block_mask1x1_mean(&mask, padded_width, xsize_blocks, ysize_blocks);
        assert_eq!(means.len(), 4);
        for m in &means {
            assert!((m - 100.0).abs() < 1e-6);
        }
    }

    #[test]
    fn w44_145_per_block_mask_mean_split_field() {
        // Top-left block (8x8) all 100, top-right all 50, bottom-left
        // all 80, bottom-right all 20. Verify the row-major block order
        // and per-block reduction land the right means in the right slots.
        let xsize_blocks = 2;
        let ysize_blocks = 2;
        let padded_width = xsize_blocks * 8;
        let padded_height = ysize_blocks * 8;
        let mut mask = vec![0.0_f32; padded_width * padded_height];
        for by in 0..ysize_blocks {
            for bx in 0..xsize_blocks {
                let val = match (by, bx) {
                    (0, 0) => 100.0,
                    (0, 1) => 50.0,
                    (1, 0) => 80.0,
                    (1, 1) => 20.0,
                    _ => unreachable!(),
                };
                for dy in 0..8 {
                    for dx in 0..8 {
                        mask[(by * 8 + dy) * padded_width + (bx * 8 + dx)] = val;
                    }
                }
            }
        }
        let means = per_block_mask1x1_mean(&mask, padded_width, xsize_blocks, ysize_blocks);
        assert!((means[0] - 100.0).abs() < 1e-6);
        assert!((means[1] - 50.0).abs() < 1e-6);
        assert!((means[2] - 80.0).abs() < 1e-6);
        assert!((means[3] - 20.0).abs() < 1e-6);
    }

    #[test]
    fn w44_142_constants_match_w44_124_split() {
        // The W44-142 EPF seed suppression sub-gate intentionally reuses
        // the exact codec_wiki-vs-other-screens predicate as W44-124's
        // dct32_keep auto-discriminator. If the W44-124 thresholds are
        // tightened/loosened, the W44-142 thresholds should follow (and
        // vice versa). Pin both constants to the same numeric values to
        // catch silent drift in future tunings.
        //
        // (The W44-124 constants live in `vardct/encoder.rs`. If those
        // are renamed or moved, update this test together with both
        // call sites.)
        assert_eq!(
            W44_142_EPF_SEED_SUPPRESS_M3_MIN, 60.0,
            "W44-142 m3 floor must match W44-124's W44_124_DCT32_KEEP_M3_MIN (60.0); \
             both gates discriminate codec_wiki (m3=145.73) from terminal/imac_g3 \
             (m3 ≈ 14..21) and imessage (m3=67.65, blocked by ed)"
        );
        assert_eq!(
            W44_142_EPF_SEED_SUPPRESS_EDGE_DENSITY_MAX, 0.05,
            "W44-142 ed ceiling must match W44-124's W44_124_DCT32_KEEP_EDGE_DENSITY_MAX \
             (0.05); both gates exclude imessage (ed=0.0533) and CID22 photos (ed >= 0.16)"
        );
    }

    #[test]
    fn w44_142_max_distance_equals_w44_140_fade_max() {
        // W44-142 conservative cutoff: only suppress W44-117 inside the
        // W44-140 fade band [W44_120_EPF_SEED_MIN_DISTANCE,
        // W44_140_EPF_SEED_FADE_MAX) = [1.0, 1.5). Above d=1.5 the
        // W44-140 fade is already weight=1.0 (full W44-117 seed), and
        // the W44-141 cluster regressions at d=1.6/1.8 are NOT caused
        // by W44-140 (bytes byte-identical pre/post-W44-140 main at
        // d>=1.5) — they are W44-135 follow-on candidates. Suppressing
        // at d=1.6/1.8 introduces NEW e8 regressions (-1.02 SSIM2 vs
        // W134, worse than the W141 baseline of -0.62) per the
        // W44-142 bisect.
        assert_eq!(
            W44_142_EPF_SEED_SUPPRESS_MAX_DISTANCE, W44_140_EPF_SEED_FADE_MAX,
            "W44-142 cutoff must equal W44-140 fade-band upper edge to keep \
             the suppression strictly INSIDE the W44-140 fade band"
        );
        assert!(
            W44_142_EPF_SEED_SUPPRESS_MAX_DISTANCE > W44_120_EPF_SEED_MIN_DISTANCE,
            "the suppression band must have positive width — must be \
             strictly above W44_120_EPF_SEED_MIN_DISTANCE"
        );
        // Strict 1.5 pick documented in const comment.
        assert_eq!(W44_142_EPF_SEED_SUPPRESS_MAX_DISTANCE, 1.5);
    }

    // ===== W44-RECON-DEEP/A10 tests =====
    //
    // Verifies the butteraugli `intensity_target` dispatch matches libjxl
    // `enc_adaptive_quantization.cc:949-953`:
    //   params.intensity_target =
    //       tf.IsPQ() || tf.IsHLG()
    //           ? frame_header.nonserialized_metadata->m.IntensityTarget()
    //           : 80.f;

    #[test]
    fn w44_recon_a10_intensity_target_pq_uses_metadata() {
        use crate::headers::color_encoding::TransferFunction;
        // PQ: typical HDR metadata intensity_target = 10000 cd/m²
        let v = libjxl_butteraugli_intensity_target(TransferFunction::Pq, 10000.0);
        assert!(
            (v - 10000.0).abs() < 1e-6,
            "PQ should pass metadata intensity_target through, got {v}"
        );
        // PQ with a non-standard metadata value (e.g. 4000 cd/m²)
        let v4k = libjxl_butteraugli_intensity_target(TransferFunction::Pq, 4000.0);
        assert!((v4k - 4000.0).abs() < 1e-6, "PQ @ 4000 → 4000, got {v4k}");
    }

    #[test]
    fn w44_recon_a10_intensity_target_hlg_uses_metadata() {
        use crate::headers::color_encoding::TransferFunction;
        // HLG: typical HDR metadata intensity_target = 1000 cd/m²
        let v = libjxl_butteraugli_intensity_target(TransferFunction::Hlg, 1000.0);
        assert!(
            (v - 1000.0).abs() < 1e-6,
            "HLG should pass metadata intensity_target through, got {v}"
        );
        // HLG with a non-standard metadata value (e.g. 2000 cd/m²)
        let v2k = libjxl_butteraugli_intensity_target(TransferFunction::Hlg, 2000.0);
        assert!((v2k - 2000.0).abs() < 1e-6, "HLG @ 2000 → 2000, got {v2k}");
    }

    #[test]
    fn w44_recon_a10_intensity_target_sdr_returns_80() {
        use crate::headers::color_encoding::TransferFunction;
        // SDR sRGB: 80.0 cd/m² regardless of metadata (the default 255.0
        // metadata value is irrelevant for the butteraugli model on SDR).
        let v_srgb = libjxl_butteraugli_intensity_target(TransferFunction::Srgb, 255.0);
        assert!(
            (v_srgb - 80.0).abs() < 1e-6,
            "Srgb should return 80.0 regardless of metadata, got {v_srgb}"
        );
        // Even if the user mistakenly sets a huge metadata value on sRGB,
        // the butteraugli model still uses 80.0 (libjxl-parity).
        let v_srgb_huge = libjxl_butteraugli_intensity_target(TransferFunction::Srgb, 10000.0);
        assert!(
            (v_srgb_huge - 80.0).abs() < 1e-6,
            "Srgb with metadata=10000 should still return 80.0, got {v_srgb_huge}"
        );
        // Linear sRGB → SDR
        let v_lin = libjxl_butteraugli_intensity_target(TransferFunction::Linear, 255.0);
        assert!((v_lin - 80.0).abs() < 1e-6);
        // BT.709 → SDR
        let v_bt709 = libjxl_butteraugli_intensity_target(TransferFunction::Bt709, 255.0);
        assert!((v_bt709 - 80.0).abs() < 1e-6);
        // DCI gamma → SDR
        let v_dci = libjxl_butteraugli_intensity_target(TransferFunction::Dci, 255.0);
        assert!((v_dci - 80.0).abs() < 1e-6);
        // Unknown TF → SDR (defensive)
        let v_unk = libjxl_butteraugli_intensity_target(TransferFunction::Unknown, 255.0);
        assert!((v_unk - 80.0).abs() < 1e-6);
    }

    #[test]
    fn w44_recon_a10_sdr_constant_matches_libjxl() {
        // libjxl `enc_adaptive_quantization.cc:953` hardcodes `80.f` for
        // SDR. This test makes the constant load-bearing — if anyone
        // changes the SDR value, this test fails and they have to update
        // the LIBJXL_DIVERGENCES.md table.
        assert_eq!(
            LIBJXL_BUTTERAUGLI_SDR_INTENSITY_TARGET, 80.0,
            "SDR intensity_target must match libjxl's hardcoded 80.0 cd/m²"
        );
    }

    // ========================================================================
    // cvvdp-fork Phase 8g (2026-05-25) per-block reducer constants smoke tests
    // ========================================================================
    //
    // Pure-read tests (no env mutation). The env-override tests live in
    // `tests/cvvdp_block_constants_smoke.rs` (integration test) so the
    // `unsafe { env::set_var }` calls don't violate the lib crate's
    // `#![forbid(unsafe_code)]`.

    #[test]
    fn butter_block_constants_match_libjxl_literal() {
        // libjxl TileDistMap: K_TILE_NORM = 1.2. This value must not
        // move without a coordinated re-baseline of butteraugli-loop
        // hash-locks and a libjxl-parity bench. Phase 8g is a cvvdp-only
        // fit; we do not touch this value.
        assert_eq!(
            BUTTER_BLOCK_CONSTANTS.k_tile_norm, 1.2,
            "BUTTER_BLOCK_CONSTANTS.k_tile_norm must stay at libjxl's 1.2"
        );
    }

    #[cfg(feature = "cvvdp-loop")]
    #[test]
    fn cvvdp_block_constants_k_tile_norm_below_butter() {
        // Phase 8g fit (2026-05-25): cvvdp's post-renorm tile_dist
        // distribution requires a SMALLER k_tile_norm than butter's to
        // bring `bad_rate` parity. The exact value may move chunk-to-
        // chunk as we refine the fit, but it must always remain strictly
        // below butter's 1.2 — otherwise Pareto-front-pct regresses
        // toward Phase 8c's 60%.
        assert!(
            CVVDP_BLOCK_CONSTANTS.k_tile_norm < BUTTER_BLOCK_CONSTANTS.k_tile_norm,
            "CVVDP_BLOCK_CONSTANTS.k_tile_norm = {} must be < BUTTER's {} (Phase 8g invariant)",
            CVVDP_BLOCK_CONSTANTS.k_tile_norm,
            BUTTER_BLOCK_CONSTANTS.k_tile_norm
        );
        // Sanity lower bound: too-aggressive scaling (< 0.05) would
        // effectively disable bad-block firing entirely (cvvdp bad_rate
        // ~ 0 always → no refinement work). 0.05 is the conservative
        // lower bound; the production value should be in [0.10, 0.50].
        assert!(
            CVVDP_BLOCK_CONSTANTS.k_tile_norm >= 0.05,
            "CVVDP_BLOCK_CONSTANTS.k_tile_norm = {} too small — bad_rate would saturate at 0",
            CVVDP_BLOCK_CONSTANTS.k_tile_norm
        );
    }

    #[test]
    fn block_reducer_dispatch_butter_path() {
        // When cvvdp is NOT the active backend, we always get the butter
        // constants regardless of env hooks. This is the production-default
        // path; hash-locks depend on byte-identity here.
        let c = block_reducer_constants_for_backend(false);
        assert_eq!(c.k_tile_norm, BUTTER_BLOCK_CONSTANTS.k_tile_norm);
    }

    #[cfg(feature = "cvvdp-loop")]
    #[test]
    fn block_reducer_dispatch_cvvdp_path_no_env() {
        // When cvvdp IS the active backend and no env override is set,
        // we get the cvvdp constants. We only check this if the env
        // var isn't preset — otherwise we'd interfere with another
        // test's setup.
        if std::env::var("JXL_CVVDP_K_TILE_NORM").is_ok() {
            return;
        }
        let c = block_reducer_constants_for_backend(true);
        assert_eq!(c.k_tile_norm, CVVDP_BLOCK_CONSTANTS.k_tile_norm);
    }

    #[cfg(feature = "butteraugli-loop")]
    #[test]
    fn pick_terminal_dc_candidate_selects_better_phase_and_skips_clean_dc() {
        let mut params = DistanceParams::compute(3.5);
        params.global_scale = 1527;
        params.scale = 1527.0 / 65536.0;
        params.inv_scale = 1.0 / params.scale;
        params.quant_dc = 20;
        params.scale_dc = params.quant_dc as f32 * params.scale;

        // Flat pink witness from codec_wiki (XYB DC near half-step at qdc=20).
        let float_dc = [
            alloc::vec![0.026_975f32; 8],
            alloc::vec![0.500_610f32; 8],
            alloc::vec![0.546_037f32; 8],
        ];
        let tile_dist = alloc::vec![5.0f32; 8];
        assert_eq!(
            pick_terminal_dc_candidate(&float_dc, &tile_dist, &params),
            Some(21),
            "pink witness at GS=1527 qdc=20 should prefer finer qdc=21"
        );

        // Minimal perturbation: at GS=1018 qdc=26 (d=4.35), -1 (qdc=25) already
        // clears the 20% drop, so ±1 must win without stepping to ±2 (qdc=28).
        params.global_scale = 1018;
        params.scale = 1018.0 / 65536.0;
        params.inv_scale = 1.0 / params.scale;
        params.quant_dc = 26;
        params.scale_dc = params.quant_dc as f32 * params.scale;
        assert_eq!(
            pick_terminal_dc_candidate(&float_dc, &tile_dist, &params),
            Some(25),
            "when ±1 clears the drop threshold, keep minimal ±1 perturbation"
        );

        // Beat-zone fallback: at scale = 1/32 and fy = 10.02 / 16 (fx = 0,
        // fb = fy so X and B have zero CfL residual), qdc = 25 lands at
        // 250.50 (half-step). Both ±1 stay in the beat zone (ratio 0.852 for
        // +1 and 1.000 for -1, both >= 0.80), so fallback must pick +2 (27,
        // ratio 0.726 < 0.80).
        params.global_scale = 2048;
        params.scale = 2048.0 / 65536.0;
        params.inv_scale = 1.0 / params.scale;
        params.quant_dc = 25;
        params.scale_dc = params.quant_dc as f32 * params.scale;
        let beat_dc = [
            alloc::vec![0.0f32; 4],
            alloc::vec![0.626_25f32; 4],
            alloc::vec![0.626_25f32; 4],
        ];
        let beat_td = alloc::vec![3.25f32; 4];
        assert_eq!(
            pick_terminal_dc_candidate(&beat_dc, &beat_td, &params),
            Some(27),
            "beat-zone witness should fall back to +2 (qdc=27) when ±1 misses 20% drop"
        );

        // Exact DC multiples have zero DC error — prescreen must not trigger.
        let exact_dc = [
            alloc::vec![0.0f32; 8],
            alloc::vec![0.0f32; 8],
            alloc::vec![0.0f32; 8],
        ];
        assert_eq!(
            pick_terminal_dc_candidate(&exact_dc, &tile_dist, &params),
            None
        );

        // Boundary safety: quant_dc at 1<<16 never overflows above 1<<16.
        params.quant_dc = 1 << 16;
        params.scale_dc = params.quant_dc as f32 * params.scale;
        if let Some(cand) = pick_terminal_dc_candidate(&float_dc, &tile_dist, &params) {
            assert!((1..=(1 << 16)).contains(&cand));
        }

        // Empty / invalid scale returns None cleanly.
        params.scale = 0.0;
        assert_eq!(
            pick_terminal_dc_candidate(&float_dc, &tile_dist, &params),
            None
        );
    }
}
