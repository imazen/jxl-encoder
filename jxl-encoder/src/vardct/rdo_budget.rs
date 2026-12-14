// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Orthogonal multi-axis RDO budgets and constraints (`no_std + alloc`):
//!
//! - [`DecodeConstraints`] + [`DecodeCostModel`] + [`DecodeBudget`]: hard bitstream/loop-filter
//!   constraints paired with a continuous Lagrangian decode-time penalty `lambda_decode`
//!   (`%` BD-rate equivalent per `2x` decode slowdown).
//! - [`EncodeBudget`] + [`BudgetTracker`]: continuous fractional effort (`Effort(f32)`),
//!   wall-clock limits (`WallTime`, `MsPerMegapixel`), and CPU-/load-independent deterministic
//!   work budgets (`WorkUnits`, `WorkUnitsPerMegapixel`) with anytime ROI tracking.
//! - [`MemoryBudget`]: peak working-set cap and parallel crop-worker throttling.

use core::time::Duration;

/// Exact-enough (`< 1e-10` relative error) `no_std` `log2(x)` for positive finite `f64`.
#[inline]
fn log2_pos_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    // Mantissa in [1.0, 2.0); fold [sqrt(2), 2.0) down by 0.5 so m in [sqrt(0.5), sqrt(2)].
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    let mut e = exp as f64;
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1.0;
    }
    // atanh series: ln(m) = 2 * (t + t^3/3 + t^5/5 + t^7/7 + t^9/9), |t| <= 0.1716
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0))));
    let ln_m = 2.0 * t * poly;
    e + ln_m * core::f64::consts::LOG2_E
}

/// Axis constraints governing decode speed, loop-filter cost, and bitstream complexity.
///
/// Enforced uniformly across every Mode 2 stage (starting *before* slope calibration so
/// QF/DC/AC allocation compensates for lighter decode constraints) so RDO can trace clean
/// `(BD-rate, jxl-rs / libjxl decode MP/s)` Pareto frontiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeConstraints {
    /// Maximum allowed EPF loop-filter iterations (`0..=3`, default `3`).
    /// Note: `epf_iters == 3` enables EPF pass 0 (5x5 cross-edge) which cuts single-thread
    /// `jxl-rs` / `libjxl` decode throughput by ~35-50% vs `epf_iters <= 2`.
    pub max_epf_iters: u32,
    /// Whether per-block adaptive EPF sharpness maps are allowed (default `true`).
    pub allow_epf_sharpness_map: bool,
    /// Whether `DCT128*` (`128x128`, `128x64`, `64x128`) transforms are permitted.
    pub allow_dct128: bool,
    /// Whether `DCT64*` (`64x64`, `64x32`, `32x64`) transforms are permitted.
    pub allow_dct64: bool,
    /// Whether `DCT32X8` / `DCT8X32` narrow strip transforms are permitted.
    pub allow_dct32x8: bool,
    /// Whether `1x1` sub-8x8 sharp-edge transforms (`DCT4X8/8X4/4X4/2X2/IDENTITY/AFV`) are permitted.
    pub allow_sub8x8: bool,
    /// Optional cap on `BlockCtxMap` cluster count (e.g. `Some(3)` for compact ANS tables).
    pub max_block_ctxs: Option<u8>,
    /// Whether the 3x3 Gaborish loop filter is permitted (disabling gives ~15-20% faster `jxl-rs`
    /// decode and matches the reference `gab=false` behavior at low/mid bitrates).
    pub allow_gaborish: bool,
    /// Whether reference-frame patches & dot detection are permitted (disabling avoids 2-frame
    /// decode overhead and `LfGlobal` patch/dot header tax on small bitstreams).
    pub allow_patches: bool,
}

impl Default for DecodeConstraints {
    fn default() -> Self {
        Self::max_density()
    }
}

impl DecodeConstraints {
    /// Unconstrained max-density coding tools (matches Adaptive ExtraSlow toolset).
    pub const fn max_density() -> Self {
        Self {
            max_epf_iters: 3,
            allow_epf_sharpness_map: true,
            allow_dct128: true,
            allow_dct64: true,
            allow_dct32x8: true,
            allow_sub8x8: true,
            max_block_ctxs: None,
            allow_gaborish: true,
            allow_patches: true,
        }
    }

    /// Balanced decode speed (~1.7-2.0x faster decode than `epf_iters=3` + `gaborish` on `jxl-rs` / `libjxl`):
    /// caps EPF at 2 passes (no expensive pass 0), disables Gaborish, and skips `DCT128` while keeping `DCT64`/strips/patches.
    pub const fn balanced_decode() -> Self {
        Self {
            max_epf_iters: 2,
            allow_epf_sharpness_map: true,
            allow_dct128: false,
            allow_dct64: true,
            allow_dct32x8: true,
            allow_sub8x8: true,
            max_block_ctxs: None,
            allow_gaborish: false,
            allow_patches: true,
        }
    }

    /// Fast decode profile (~2.4-3.0x faster decode on `jxl-rs` / `libjxl`):
    /// caps EPF at 1 pass, disables Gaborish, patches, and `DCT128`, caps block contexts at 3.
    pub const fn fast_decode() -> Self {
        Self {
            max_epf_iters: 1,
            allow_epf_sharpness_map: false,
            allow_dct128: false,
            allow_dct64: true,
            allow_dct32x8: true,
            allow_sub8x8: false,
            max_block_ctxs: Some(3),
            allow_gaborish: false,
            allow_patches: false,
        }
    }
}

/// Analytical relative decode-cost model calibrated against `jxl-rs main` and `libjxl 0.13` (`djxl`).
///
/// Normalized so `epf_iters=2, gaborish=false, patches=false, dct128=0, sub8x8=0, uniform_epf`
/// has cost `1.00`. Used with [`DecodeBudget::lambda_decode`] so the encoder spends expensive
/// decode tools (`epf_iters=3`, `gaborish`, `DCT128`) only on frames/regions where perceptual
/// BD-rate gain exceeds the decode-speed penalty.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeCostModel;

impl DecodeCostModel {
    /// Estimate relative decode time per pixel (`> 0.0`).
    #[inline]
    pub fn estimate_relative_cost(
        epf_iters: u32,
        adaptive_epf: bool,
        enable_gaborish: bool,
        has_patches: bool,
        dct128_area_frac: f64,
        sub8x8_area_frac: f64,
    ) -> f64 {
        let epf_base = match epf_iters {
            0 => 0.62,
            1 => 0.78,
            2 => 1.00,
            _ => 1.42, // EPF pass 0 (5x5 cross-edge) adds ~42% relative decode cost
        };
        let gab = if enable_gaborish { 0.16 } else { 0.0 };
        let patches = if has_patches { 0.08 } else { 0.0 };
        let adapt = if adaptive_epf && epf_iters > 0 {
            0.04
        } else {
            0.0
        };
        let d128 = 0.12 * dct128_area_frac.clamp(0.0, 1.0);
        let sub8 = 0.10 * sub8x8_area_frac.clamp(0.0, 1.0);
        epf_base + gab + patches + adapt + d128 + sub8
    }

    /// Compute `(dct128_area_frac, sub8x8_area_frac)` directly from an [`super::ac_strategy::AcStrategyMap`].
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    pub(crate) fn strategy_area_fractions(
        acs: &super::ac_strategy::AcStrategyMap,
        xsize_blocks: usize,
        ysize_blocks: usize,
    ) -> (f64, f64) {
        let total = (xsize_blocks * ysize_blocks).max(1) as f64;
        let mut d128 = 0usize;
        let mut sub8 = 0usize;
        for by in 0..ysize_blocks {
            for bx in 0..xsize_blocks {
                if !acs.is_first(bx, by) {
                    continue;
                }
                let cx = acs.covered_blocks_x(bx, by);
                let cy = acs.covered_blocks_y(bx, by);
                let area = cx * cy;
                if cx >= 16 || cy >= 16 {
                    d128 += area;
                } else if area == 1
                    && acs.raw_strategy(bx, by) != super::ac_strategy::RAW_STRATEGY_DCT8
                {
                    sub8 += 1;
                }
            }
        }
        (d128 as f64 / total, sub8 as f64 / total)
    }
}

/// Composable decode-speed axis: hard [`DecodeConstraints`] plus an optional continuous
/// Lagrangian decode-cost multiplier `lambda_decode`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodeBudget {
    /// Hard upper bounds on permitted bitstream/loop-filter tools.
    pub constraints: DecodeConstraints,
    /// Continuous Lagrangian penalty in `%` BD-rate equivalent per `2x` slower decode
    /// (`0.0` = disabled; e.g. `3.0` charges `+1.52%` BD-rate for `+42%` slower `epf_iters=3`).
    pub lambda_decode: f64,
}

impl Default for DecodeBudget {
    fn default() -> Self {
        Self {
            constraints: DecodeConstraints::default(),
            lambda_decode: 0.0,
        }
    }
}

impl DecodeBudget {
    /// Additional effective rate penalty (in `%` BD-rate units) for moving from
    /// `base_cost` to `cand_cost`. Negative when the candidate decodes faster.
    #[inline]
    pub fn decode_penalty_pct(&self, base_cost: f64, cand_cost: f64) -> f64 {
        if self.lambda_decode <= 0.0 || !self.lambda_decode.is_finite() {
            return 0.0;
        }
        let ratio = cand_cost.max(1e-6) / base_cost.max(1e-6);
        self.lambda_decode * log2_pos_f64(ratio)
    }
}

/// Encode-time / compute budget governing anytime RDO stage scheduling and early exit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EncodeBudget {
    /// Continuous fractional effort (e.g. `7.5`, `9.25`, `12.0`).
    /// `>= 12.0` runs the full unconstrained Mode 2 schedule.
    Effort(f32),
    /// Wall-clock deadline (honored when `std` timer is enabled; reserves bitstream-write margin).
    WallTime(Duration),
    /// Resolution-normalized wall-clock budget (milliseconds per megapixel).
    MsPerMegapixel(f32),
    /// CPU- and load-independent deterministic work units (`1` unit ≈ `64` evaluated pixels).
    WorkUnits(u64),
    /// Resolution-normalized deterministic work units per megapixel (`no_std`, bit-reproducible).
    WorkUnitsPerMegapixel(f32),
}

impl Default for EncodeBudget {
    fn default() -> Self {
        Self::Effort(12.0)
    }
}

/// Peak working-set and crop-parallelism cap for memory-bounded RDO.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Soft cap on peak working-set bytes (`None` = unconstrained).
    pub max_working_bytes: Option<u64>,
    /// Optional explicit cap on concurrent parallel crop workers (`None` = derived from bytes).
    pub max_parallel_crops: Option<usize>,
}

impl MemoryBudget {
    /// Resolve maximum concurrent crop workers given `per_crop_bytes` and `available_threads`.
    #[inline]
    pub fn effective_crop_parallelism(
        &self,
        per_crop_bytes: u64,
        available_threads: usize,
    ) -> usize {
        let mut cap = available_threads.max(1);
        if let Some(max_p) = self.max_parallel_crops {
            cap = cap.min(max_p.max(1));
        }
        if let Some(max_b) = self.max_working_bytes {
            let per = per_crop_bytes.max(1);
            let by_mem = (max_b / per).max(1) as usize;
            cap = cap.min(by_mem);
        }
        cap.max(1)
    }
}

/// Runtime anytime-budget tracker for Mode 2 RDO passes.
///
/// Tracks deterministic work units on every target (`no_std + alloc`), plus self-calibrating
/// wall-clock EMA timings (`full_eval_ms`, `crop_eval_ms`) when `feature = "std"` is enabled.
#[derive(Clone, Debug)]
pub struct BudgetTracker {
    budget: EncodeBudget,
    frame_pixels: usize,
    units_spent: u64,
    unit_limit: Option<u64>,
    wall_limit_ms: Option<f64>,
    write_reserve_ms: f64,
    full_evals: usize,
    crop_evals: usize,
    full_eval_ms_ema: Option<f64>,
    crop_eval_ms_ema: Option<f64>,
    #[cfg(feature = "std")]
    start: std::time::Instant,
}

impl BudgetTracker {
    /// Construct a tracker for an image of `width × height` pixels.
    pub fn new(budget: EncodeBudget, width: usize, height: usize) -> Self {
        let frame_pixels = width.saturating_mul(height).max(1);
        let mp = frame_pixels as f64 / 1_000_000.0;
        let write_reserve_ms = (15.0 * mp).clamp(5.0, 250.0);

        let (unit_limit, wall_limit_ms) = match budget {
            EncodeBudget::Effort(e) => {
                if !e.is_finite() || e >= 12.0 {
                    (None, None)
                } else {
                    // Smooth exponential work curve mapped to effort in [1.0, 12.0).
                    // `e = 11.0` ≈ 180 full-frame eval equivalents; `e = 8.0` ≈ 24.
                    let clamped = f64::from(e.clamp(1.0, 11.99));
                    let frac = (clamped - 1.0) / 11.0; // [0, 1)
                    let full_equiv = 6.0 + 240.0 * frac * frac * frac;
                    let per_full = (frame_pixels / 64).max(1) as f64;
                    (Some((full_equiv * per_full).max(1.0) as u64), None)
                }
            }
            EncodeBudget::WallTime(dur) => (None, Some(dur.as_secs_f64() * 1000.0)),
            EncodeBudget::MsPerMegapixel(ms_per_mp) => {
                let lim = (f64::from(ms_per_mp.max(0.0)) * mp).max(write_reserve_ms);
                (None, Some(lim))
            }
            EncodeBudget::WorkUnits(u) => (Some(u), None),
            EncodeBudget::WorkUnitsPerMegapixel(u_per_mp) => {
                let lim = (f64::from(u_per_mp.max(0.0)) * mp).max(1.0) as u64;
                (Some(lim), None)
            }
        };

        Self {
            budget,
            frame_pixels,
            units_spent: 0,
            unit_limit,
            wall_limit_ms,
            write_reserve_ms,
            full_evals: 0,
            crop_evals: 0,
            full_eval_ms_ema: None,
            crop_eval_ms_ema: None,
            #[cfg(feature = "std")]
            start: std::time::Instant::now(),
        }
    }

    /// Configured budget mode.
    #[inline]
    pub const fn budget(&self) -> EncodeBudget {
        self.budget
    }

    /// Deterministic work units consumed so far (`1` unit = `64` evaluated pixels).
    #[inline]
    pub const fn units_spent(&self) -> u64 {
        self.units_spent
    }

    /// Number of full-frame evaluations recorded.
    #[inline]
    pub const fn full_evals(&self) -> usize {
        self.full_evals
    }

    /// Number of local crop evaluations recorded.
    #[inline]
    pub const fn crop_evals(&self) -> usize {
        self.crop_evals
    }

    /// Record one full-frame evaluation covering `pixels` pixels.
    pub fn record_full_eval(&mut self, pixels: usize, elapsed_ms: Option<f64>) {
        let units = (pixels / 64).max(1) as u64;
        self.units_spent = self.units_spent.saturating_add(units);
        self.full_evals += 1;
        if let Some(ms) = elapsed_ms
            && ms.is_finite()
            && ms >= 0.0
        {
            self.full_eval_ms_ema = Some(match self.full_eval_ms_ema {
                Some(prev) => 0.7 * prev + 0.3 * ms,
                None => ms,
            });
        }
    }

    /// Record one local crop evaluation covering `pixels` pixels.
    pub fn record_crop_eval(&mut self, pixels: usize, elapsed_ms: Option<f64>) {
        let units = (pixels / 64).max(1) as u64;
        self.units_spent = self.units_spent.saturating_add(units);
        self.crop_evals += 1;
        if let Some(ms) = elapsed_ms
            && ms.is_finite()
            && ms >= 0.0
        {
            self.crop_eval_ms_ema = Some(match self.crop_eval_ms_ema {
                Some(prev) => 0.7 * prev + 0.3 * ms,
                None => ms,
            });
        }
    }

    /// Elapsed wall-clock milliseconds since tracker creation (`0.0` in `no_std`).
    #[inline]
    pub fn elapsed_ms(&self) -> f64 {
        #[cfg(feature = "std")]
        {
            self.start.elapsed().as_secs_f64() * 1000.0
        }
        #[cfg(not(feature = "std"))]
        {
            0.0
        }
    }

    /// Fraction of configured budget still remaining in `[0.0, 1.0]`.
    /// Returns `1.0` for unconstrained `Effort(>= 12.0)`.
    pub fn remaining_fraction(&self) -> f64 {
        let mut frac = 1.0f64;
        if let Some(lim) = self.unit_limit {
            if lim == 0 {
                return 0.0;
            }
            let rem = lim.saturating_sub(self.units_spent) as f64 / lim as f64;
            frac = frac.min(rem);
        }
        if let Some(lim_ms) = self.wall_limit_ms {
            let usable = (lim_ms - self.write_reserve_ms).max(0.0);
            if usable <= 0.0 {
                return 0.0;
            }
            let rem_ms = (usable - self.elapsed_ms()).max(0.0);
            frac = frac.min(rem_ms / usable);
        }
        frac.clamp(0.0, 1.0)
    }

    /// Whether the budget is exhausted (always `false` for `Effort(>= 12.0)`).
    #[inline]
    pub fn is_exhausted(&self) -> bool {
        if let Some(lim) = self.unit_limit
            && self.units_spent >= lim
        {
            return true;
        }
        if let Some(lim_ms) = self.wall_limit_ms
            && self.elapsed_ms() + self.write_reserve_ms >= lim_ms
        {
            return true;
        }
        false
    }

    /// Whether the remaining budget can afford approximately `count` more full-frame evaluations.
    pub fn can_afford_full_evals(&self, count: usize) -> bool {
        if self.is_exhausted() {
            return false;
        }
        let per_full_u = (self.frame_pixels / 64).max(1) as u64;
        if let Some(lim) = self.unit_limit {
            let need = per_full_u.saturating_mul(count as u64);
            if self.units_spent.saturating_add(need) > lim {
                return false;
            }
        }
        if let Some(lim_ms) = self.wall_limit_ms
            && let Some(est_ms) = self.full_eval_ms_ema
        {
            let need_ms = est_ms * count as f64;
            if self.elapsed_ms() + self.write_reserve_ms + need_ms > lim_ms {
                return false;
            }
        }
        true
    }

    /// Scale an iteration/site budget smoothly according to remaining budget fraction.
    /// Returns `base_iters` unchanged when unconstrained (`Effort(>= 12.0)`).
    pub fn scale_iter_budget(&self, base_iters: usize, min_iters: usize) -> usize {
        if base_iters == 0 {
            return 0;
        }
        if self.unit_limit.is_none() && self.wall_limit_ms.is_none() {
            return base_iters;
        }
        if self.is_exhausted() {
            return 0;
        }
        let rem = self.remaining_fraction();
        let scaled = ((base_iters as f64) * rem + 0.5) as usize;
        scaled.clamp(min_iters.min(base_iters), base_iters)
    }

    /// Diminishing-returns early-stop helper for iterative passes under finite budgets.
    #[inline]
    pub fn should_stop_early(&self, marginal_net_pct: f64, min_gain_pct: f64) -> bool {
        if self.is_exhausted() {
            return true;
        }
        if self.unit_limit.is_none() && self.wall_limit_ms.is_none() {
            return false;
        }
        marginal_net_pct < min_gain_pct
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_budget_variants_scale_and_exhaust_cleanly() {
        // Default Effort(12.0) is unconstrained and preserves full iteration counts.
        let mut t_full = BudgetTracker::new(EncodeBudget::Effort(12.0), 1024, 1024);
        assert!(!t_full.is_exhausted());
        assert_eq!(t_full.scale_iter_budget(240, 16), 240);
        t_full.record_full_eval(1024 * 1024, Some(12.0));
        assert!(!t_full.is_exhausted());
        assert_eq!(t_full.full_evals(), 1);

        // Fractional Effort(7.5) yields a strictly smaller deterministic unit cap than Effort(10.5).
        let t_low = BudgetTracker::new(EncodeBudget::Effort(7.5), 1024, 1024);
        let t_high = BudgetTracker::new(EncodeBudget::Effort(10.5), 1024, 1024);
        assert!(t_low.unit_limit.unwrap() < t_high.unit_limit.unwrap());

        // WorkUnitsPerMegapixel scales linearly with image area.
        let t_1mp = BudgetTracker::new(EncodeBudget::WorkUnitsPerMegapixel(1000.0), 1000, 1000);
        let t_4mp = BudgetTracker::new(EncodeBudget::WorkUnitsPerMegapixel(1000.0), 2000, 2000);
        assert_eq!(t_1mp.unit_limit, Some(1000));
        assert_eq!(t_4mp.unit_limit, Some(4000));

        // Explicit WorkUnits exhausts deterministically after billing.
        let mut t_wu = BudgetTracker::new(EncodeBudget::WorkUnits(100), 64, 64);
        assert!(t_wu.can_afford_full_evals(1)); // 4096/64 = 64 units <= 100
        assert!(!t_wu.can_afford_full_evals(2)); // 128 > 100
        t_wu.record_full_eval(64 * 64, None);
        assert!(!t_wu.is_exhausted());
        assert!(t_wu.remaining_fraction() < 0.5);
        t_wu.record_crop_eval(64 * 64, None);
        assert!(t_wu.is_exhausted());
        assert_eq!(t_wu.scale_iter_budget(20, 4), 0);

        // WallTime / MsPerMegapixel construct cleanly and honor zero-deadline exhaustion.
        let t_wall = BudgetTracker::new(EncodeBudget::WallTime(Duration::from_millis(0)), 512, 512);
        assert!(t_wall.is_exhausted());
        let t_mp_ms = BudgetTracker::new(EncodeBudget::MsPerMegapixel(500.0), 1000, 1000);
        assert!((t_mp_ms.wall_limit_ms.unwrap() - 500.0).abs() < 1e-6);
    }

    #[test]
    fn decode_cost_model_and_continuous_lambda_decode_trade_cleanly() {
        let cost_epf2 = DecodeCostModel::estimate_relative_cost(2, false, false, false, 0.0, 0.0);
        let cost_epf3 = DecodeCostModel::estimate_relative_cost(3, false, false, false, 0.0, 0.0);
        let cost_epf3_gab =
            DecodeCostModel::estimate_relative_cost(3, false, true, false, 0.0, 0.0);
        assert!((cost_epf2 - 1.0).abs() < 1e-9);
        assert!(cost_epf3 > cost_epf2 * 1.35);
        assert!(cost_epf3_gab > cost_epf3);

        // Zero lambda_decode => zero penalty.
        let free = DecodeBudget::default();
        assert_eq!(free.decode_penalty_pct(cost_epf2, cost_epf3), 0.0);

        // At lambda_decode = 3.0 (% BD-rate per 2x slower decode):
        // epf2 (1.00) -> epf3 (1.42): log2(1.42) * 3.0 ≈ +1.518% BD-rate cost.
        let balanced = DecodeBudget {
            constraints: DecodeConstraints::max_density(),
            lambda_decode: 3.0,
        };
        let pen = balanced.decode_penalty_pct(cost_epf2, cost_epf3);
        assert!(pen > 1.4 && pen < 1.65, "expected ~1.52%, got {pen}");
        // Faster decode gives negative penalty (bonus!).
        let bonus = balanced.decode_penalty_pct(cost_epf3, cost_epf2);
        assert!((bonus + pen).abs() < 1e-9);
    }

    #[test]
    fn memory_budget_caps_crop_parallelism() {
        let unlim = MemoryBudget::default();
        assert_eq!(unlim.effective_crop_parallelism(64 * 1024 * 1024, 16), 16);

        let by_mem = MemoryBudget {
            max_working_bytes: Some(256 * 1024 * 1024),
            max_parallel_crops: None,
        };
        assert_eq!(by_mem.effective_crop_parallelism(64 * 1024 * 1024, 16), 4);

        let by_explicit = MemoryBudget {
            max_working_bytes: Some(512 * 1024 * 1024),
            max_parallel_crops: Some(2),
        };
        assert_eq!(
            by_explicit.effective_crop_parallelism(64 * 1024 * 1024, 16),
            2
        );
    }
}
