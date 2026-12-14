// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Composable single-IQA and multi-IQA perceptual oracle & exchange-rate arbiter
//! for Mode 1 (analytical adjoint + spatial map steering) and Mode 2 (closed-loop
//! exact-arbitrated quant field, layout, chroma scale, coefficient polish, and DC RDO).
//!
//! All loss scalars are oriented **lower-is-better** (`0.0` = lossless):
//! - JND / distance metrics (`CVVDP` JOD-loss, `Margarine`, `Butteraugli-3norm`): native value `>= 0`.
//! - `[0, 1]` similarity metrics (`HaarPSI`, `FSIM`, `FSIMc`): `1.0 - score`.
//! - `[0, 100]` scores (`SSIMULACRA2`, `ZensimProfile::A/B`): `100.0 - score`.
//!
//! Every active metric calibrates its own frame exchange slope
//! `slope_m = 0.5 * (s_fine + s_coarse)` (loss units per `%` frame rate change)
//! from the same uniform `+1` finer / half-frame `-1` coarser shift. Moves are
//! then evaluated in dimensionless **`%` rate-equivalent units**:
//!
//! `net_m = (L_m(cur) - L_m(cand)) / slope_m - delta_rate_pct`
//!
//! This automatically normalizes heterogeneous metric units (`JND`, `[0,1]`,
//! `[0,100]`, `Butteraugli`), enables clean single-IQA chases, weighted balanced
//! multi-IQA optimization, and Adaptive-style dual/multi-metric Pareto veto guards.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use std::cell::RefCell;
use std::sync::Mutex;

/// Warm per-crop metric evaluator (used inside parallel per-group coefficient /
/// DC polish so each AC group runs on its own `384x384` crop with `O(group)` RAM).
pub trait CropOracle: Send {
    /// Human-readable metric identifier.
    fn name(&self) -> &str;

    /// Score a candidate linear-RGB `[0, 1]` crop against the prepared reference crop.
    /// Lower is better (`0.0` = identical).
    fn score_crop(&mut self, cand_linear: [&[f32]; 3], stride: usize, w: usize, h: usize) -> f64;
}

/// Full-frame perceptual metric oracle supporting scalar loss, 8x8 block spatial
/// distortion maps, and optional parallel per-group crop evaluators.
pub trait RdoOracle: Send + Sync {
    /// Human-readable metric identifier (e.g. `"cvvdp"`, `"margarine"`, `"butteraugli"`).
    fn name(&self) -> &str;

    /// Prepare warm reference state once per frame from linear-RGB `[0, 1]` planes.
    fn prepare_reference(&mut self, ref_linear: [&[f32]; 3], w: usize, h: usize);

    /// Evaluate scalar loss (lower = better) on a full-frame linear-RGB `[0, 1]` candidate.
    fn score(&mut self, cand_linear: [&[f32]; 3], stride: usize, w: usize, h: usize) -> f64;

    /// Evaluate scalar loss AND fill per-8x8-block distortion density (`block_map.len()
    /// == xsize_blocks * ysize_blocks`, non-negative, higher = more distortion).
    fn score_and_block_map(
        &mut self,
        cand_linear: [&[f32]; 3],
        stride: usize,
        w: usize,
        h: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        block_map: &mut [f32],
    ) -> f64;

    /// Prepare a warm per-crop evaluator for parallel AC-group polishing.
    /// Returns `None` if this oracle does not support cropped evaluation.
    fn prepare_crop(
        &self,
        _ref_linear: [&[f32]; 3],
        _w: usize,
        _h: usize,
    ) -> Option<Box<dyn CropOracle>> {
        None
    }

    /// Estimated heap bytes retained by this oracle's prepared full-frame reference
    /// for a `w × h` image (`None` if unknown or negligible).
    ///
    /// Mirrors `zenpsy-api::ReferenceMemory` so memory-bounded RDO stages can shed
    /// heavy oracle references before peak-RAM passes (e.g., dense adjoint polish).
    fn reference_memory_bytes(&self, _w: usize, _h: usize) -> Option<u64> {
        None
    }

    /// Drop any prepared full-frame reference caches to reclaim memory; the next
    /// `prepare_reference` call will lazily rebuild them if needed.
    fn release_reference(&mut self) {}
}

/// Evaluation tier controlling where an [`OracleTerm`] runs.
///
/// Separates fast cheap crop proxies (e.g., `Margarine` as a fast Butteraugli proxy)
/// from exact full-frame ground-truth metrics (e.g., `Butteraugli` 3-norm / max) so
/// cheap proxies never override ground-truth arbitration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EvalTier {
    /// Active in both full-frame arbitration and local crop searches (default).
    #[default]
    Both,
    /// Active in full-frame arbitration, spatial map, and adjoint trust-region only;
    /// skipped in inner crop loops for speed.
    FullFrameOnly,
    /// Active in local crop screening and spatial map only; never governs full-frame
    /// acceptance or ground-truth arbitration.
    CropScreenOnly,
}

/// One metric term inside a composable [`IqaObjective`].
pub struct OracleTerm {
    pub oracle: Box<dyn RdoOracle>,
    /// Weight in the scalar normalized %-rate objective (`>= 0.0`).
    pub weight: f64,
    /// Weight in the combined spatial block-map steering (`>= 0.0`).
    pub map_weight: f32,
    /// If true, acts as a Pareto veto guard: a move is rejected if
    /// `net_m < -veto_tol` (in `%` rate-equivalent units).
    pub veto_guard: bool,
    /// Allowed Pareto slack in `%` rate-equivalent units (`0.0` = strict).
    pub veto_tol: f64,
    /// Calibrated frame slope: loss change per `1%` log-rate change (`> 0` once calibrated).
    pub slope: f64,
    /// Spatial exponent applied to `area_share` when scaling frame slope to crops
    /// (`1.0` for L1/mean metrics; `< 1.0` e.g. `0.70..0.80` for Lp/tail-weighted metrics).
    pub crop_area_exp: f64,
    /// Evaluation tier (`Both`, `FullFrameOnly`, or `CropScreenOnly`).
    pub tier: EvalTier,
}

impl OracleTerm {
    pub fn new(oracle: Box<dyn RdoOracle>, weight: f64, map_weight: f32) -> Self {
        Self {
            oracle,
            weight,
            map_weight,
            veto_guard: false,
            veto_tol: 0.0,
            slope: 0.0,
            crop_area_exp: 1.0,
            tier: EvalTier::Both,
        }
    }

    pub fn with_tier(mut self, tier: EvalTier) -> Self {
        self.tier = tier;
        self
    }

    pub fn with_crop_area_exp(mut self, exp: f64) -> Self {
        self.crop_area_exp = exp.clamp(0.25, 1.0);
        self
    }

    pub fn with_veto(mut self, veto_guard: bool, veto_tol: f64) -> Self {
        self.veto_guard = veto_guard;
        self.veto_tol = veto_tol;
        self
    }
}

pub use super::rdo_budget::{
    BudgetTracker, DecodeBudget, DecodeConstraints, DecodeCostModel, EncodeBudget, MemoryBudget,
};

/// Composable perceptual objective combining internal SSIMULACRA2 (index 0) with
/// zero or more external [`RdoOracle`] terms (indices `1..=terms.len()`).
pub struct IqaObjective {
    /// Label for logging/tracing (e.g. `"ssim2"`, `"ssim2+cvvdp-veto"`).
    pub label: String,
    /// External IQA metric terms.
    pub terms: Vec<OracleTerm>,
    /// Weight of built-in fast SSIM2 in scalar %-rate objective (`0.0` for pure external chase).
    pub ssim2_weight: f64,
    /// Weight of built-in SSIM2 sensitivity in combined spatial block map.
    pub ssim2_map_weight: f32,
    /// Whether built-in SSIM2 acts as a Pareto veto guard.
    pub ssim2_veto: bool,
    /// Pareto veto slack for built-in SSIM2 (`%` rate units).
    pub ssim2_veto_tol: f64,
    /// Calibrated frame slope for built-in SSIM2 (`100 - ssim2` per `%` rate).
    pub ssim2_slope: f64,
    /// How strongly the combined external block map blends into Mode 1's QF RDO
    /// (`0.0` = off, `1.0` = replace SSIM2 map completely).
    pub mode1_qf_map_blend: f32,
    /// How strongly the combined external block map modulates Phase-3 adjoint
    /// per-block pixel gradients AND curvatures (`0.0` = off, e.g. `0.5..1.0`).
    pub mode1_adjoint_map_strength: f32,
    /// Blend weight of calibrated external scalar loss in Phase-3 adjoint
    /// trust-region acceptance (`0.0` = pure SSIM2 verify, `1.0` = pure external verify).
    pub mode1_adjoint_scalar_blend: f32,
    /// When `true` and slopes are calibrated, every continuous adjoint pass/retry and CfL pass
    /// is verified directly by `self.eval_move` (calibrated multi-metric BD-rate + Pareto vetoes).
    pub mode1_adjoint_use_objective: bool,
    /// Symmetric gradient + curvature multiplier for X and B chroma channels inside continuous
    /// adjoint (`1.0` = default SSIM2 balance, `1.6..2.5` = align chroma sensitivity with
    /// Butteraugli / Zensim without causing Newton overshoot).
    pub mode1_adjoint_chroma_boost: f32,
    /// Power exponent applied to normalized spatial map before blending (`1.0` linear).
    pub map_power: f32,
    /// Enable Mode 2 closed-loop exact-arbitrated stages after Phase 1/2 setup.
    pub mode2_enable: bool,
    /// Mode 2: exact-arbitrated tile QF loop iterations (`0` = off).
    pub mode2_qf_iters: usize,
    /// Mode 2: Stage 2.3b compact QF palette / quantile snap race (`4/6/8` levels).
    pub mode2_qf_snap_race: bool,
    /// Mode 2: exact-arbitrated `DCT128` + `DCT64` large-transform loop.
    pub mode2_dct128_loop: bool,
    /// Mode 2: exact-arbitrated `16x16` / `32x32` layout loop.
    pub mode2_layout_loop: bool,
    /// Mode 2: frame-level `(x_qm_scale, b_qm_scale)` + `dc_step` coordinate race.
    pub mode2_chroma_qm_race: bool,
    /// Mode 2: cropped per-group dual-arbiter coefficient polish (revives zeroed coeffs).
    pub mode2_coef_polish: bool,
    /// Mode 2: max candidate moves verified per AC group crop (`default 32`).
    pub mode2_polish_budget: usize,
    /// Mode 2: post-loop EPF parameter race verified directly by `IqaObjective`.
    pub mode2_epf_race: bool,
    /// Mode 2: per-block activity-adaptive EPF sharpness map race (Stage 2.6b).
    pub mode2_epf_map_race: bool,
    /// Mode 2: exact-arbitrated WP predictor-aware DC RDO lambda race (Stage 2.0c).
    pub mode2_dc_rdo_race: bool,
    /// Mode 2: 2-tier fast crop screening (screen multi-term crop moves on the fastest
    /// primary oracle first, skipping slower secondary/veto oracles on clearly losing moves).
    pub mode2_fast_screen: bool,
    /// Mode 2: exchange-rate multiplier (`1.0` = exact frame tangent; `0.90..1.10`).
    pub mode2_slope_scale: f64,
    /// Decode-speed / bitstream complexity axis constraints enforced across all Mode 2 stages.
    pub constraints: DecodeConstraints,
    /// Continuous Lagrangian decode-time penalty (`%` BD-rate equivalent per `2x` slower decode;
    /// `0.0` = disabled, matching hard-constraint-only mode).
    pub lambda_decode: f64,
    /// Encode-time / compute budget governing anytime Mode 2 pass scheduling and early exit.
    pub encode_budget: EncodeBudget,
    /// Peak working-set and crop-parallelism cap for memory-bounded RDO.
    pub memory_budget: MemoryBudget,
    /// Print concise Mode 2 / oracle diagnostics to stderr.
    pub trace_stderr: bool,
    /// Dimensions of the currently prepared warm reference (internal cache).
    pub prepared_dims: (usize, usize),
}

impl Default for IqaObjective {
    fn default() -> Self {
        Self {
            label: String::from("default"),
            terms: Vec::new(),
            ssim2_weight: 1.0,
            ssim2_map_weight: 1.0,
            ssim2_veto: false,
            ssim2_veto_tol: 0.0,
            ssim2_slope: 0.0,
            mode1_qf_map_blend: 0.0,
            mode1_adjoint_map_strength: 0.0,
            mode1_adjoint_scalar_blend: 0.0,
            mode1_adjoint_use_objective: false,
            mode1_adjoint_chroma_boost: 1.0,
            map_power: 1.0,
            mode2_enable: false,
            mode2_qf_iters: 3,
            mode2_qf_snap_race: true,
            mode2_dct128_loop: true,
            mode2_layout_loop: true,
            mode2_chroma_qm_race: true,
            mode2_coef_polish: true,
            mode2_polish_budget: 32,
            mode2_epf_race: true,
            mode2_epf_map_race: true,
            mode2_dc_rdo_race: true,
            mode2_fast_screen: true,
            mode2_slope_scale: 1.0,
            constraints: DecodeConstraints::default(),
            lambda_decode: 0.0,
            encode_budget: EncodeBudget::default(),
            memory_budget: MemoryBudget::default(),
            trace_stderr: false,
            prepared_dims: (0, 0),
        }
    }
}

/// Prepared per-group crop objective for parallel Mode 2 coefficient/DC polish.
pub struct CropObjective {
    pub terms: Vec<(Box<dyn CropOracle>, f64, bool, f64, f64)>,
    pub ssim2_weight: f64,
    pub ssim2_veto: bool,
    pub ssim2_veto_tol: f64,
    pub ssim2_slope: f64,
    pub fast_screen: bool,
}

impl CropObjective {
    /// Score all active crop terms; index 0 is always `ssim2_loss`.
    pub fn score_crop(
        &mut self,
        ssim2_loss: f64,
        cand_linear: [&[f32]; 3],
        stride: usize,
        w: usize,
        h: usize,
    ) -> Vec<f64> {
        let mut out = Vec::with_capacity(1 + self.terms.len());
        out.push(ssim2_loss);
        for (oracle, _, _, _, _) in &mut self.terms {
            out.push(oracle.score_crop(cand_linear, stride, w, h));
        }
        out
    }

    /// 2-tier fast-screened crop evaluation: when `fast_screen` is enabled and `>= 2` terms
    /// are active, evaluates the fastest primary screener first (built-in SSIM2 if active,
    /// else `terms[0]`) and short-circuits immediately when `net_screen < -0.25` (or violates
    /// the screener's own Pareto veto), skipping slower secondary/veto oracles on losing moves.
    /// Every accepted move is 100% evaluated and verified by ALL terms and ALL Pareto vetoes.
    #[allow(clippy::too_many_arguments)]
    pub fn score_and_eval_crop(
        &mut self,
        cur: &[f64],
        ssim2_loss: f64,
        cand_linear: [&[f32]; 3],
        stride: usize,
        w: usize,
        h: usize,
        delta_rate_pct: f64,
    ) -> (bool, f64, Option<Vec<f64>>) {
        let ssim2_active = (self.ssim2_weight > 0.0 || self.ssim2_veto) && self.ssim2_slope > 1e-12;
        let ext_active = self
            .terms
            .iter()
            .filter(|t| t.4 > 1e-12 && (t.1 > 0.0 || t.2))
            .count();

        if self.fast_screen && (usize::from(ssim2_active) + ext_active) >= 2 {
            if ssim2_active {
                let net0 = (cur[0] - ssim2_loss) / self.ssim2_slope - delta_rate_pct;
                if (self.ssim2_veto && net0 < -self.ssim2_veto_tol) || net0 < -0.25 {
                    return (false, net0, None);
                }
            } else if let Some((idx, (oracle, _, veto, tol, slope))) = self
                .terms
                .iter_mut()
                .enumerate()
                .find(|(_, t)| t.4 > 1e-12 && (t.1 > 0.0 || t.2))
            {
                let sc0 = oracle.score_crop(cand_linear, stride, w, h);
                let net0 = (cur[idx + 1] - sc0) / *slope - delta_rate_pct;
                if (*veto && net0 < -*tol) || net0 < -0.25 {
                    return (false, net0, None);
                }
                // Screener passed: evaluate only the remaining terms (don't re-score `idx`!).
                let mut out = Vec::with_capacity(1 + self.terms.len());
                out.push(ssim2_loss);
                for (i, (or, _, _, _, _)) in self.terms.iter_mut().enumerate() {
                    if i == idx {
                        out.push(sc0);
                    } else {
                        out.push(or.score_crop(cand_linear, stride, w, h));
                    }
                }
                let (ok, net) = self.eval_crop_move(cur, &out, delta_rate_pct);
                return (ok, net, Some(out));
            }
        }

        let cand = self.score_crop(ssim2_loss, cand_linear, stride, w, h);
        let (ok, net) = self.eval_crop_move(cur, &cand, delta_rate_pct);
        (ok, net, Some(cand))
    }

    /// Evaluate a candidate crop move (`delta_rate_pct` = `100 * delta_bits / frame_bits`).
    /// Returns `(accepted, weighted_net_pct)`.
    pub fn eval_crop_move(&self, cur: &[f64], cand: &[f64], delta_rate_pct: f64) -> (bool, f64) {
        let mut total_w = 0.0f64;
        let mut weighted_net = 0.0f64;

        if (self.ssim2_weight > 0.0 || self.ssim2_veto) && self.ssim2_slope > 1e-12 {
            let net = (cur[0] - cand[0]) / self.ssim2_slope - delta_rate_pct;
            if self.ssim2_veto && net < -self.ssim2_veto_tol {
                return (false, net);
            }
            if self.ssim2_weight > 0.0 {
                let cnet = if net.is_finite() {
                    net.clamp(-30.0, 30.0)
                } else {
                    0.0
                };
                weighted_net += self.ssim2_weight * cnet;
                total_w += self.ssim2_weight;
            }
        }
        for (i, &(_, w, veto, tol, slope)) in self.terms.iter().enumerate() {
            if slope <= 1e-12 || !(w > 0.0 || veto) {
                continue;
            }
            let net = (cur[i + 1] - cand[i + 1]) / slope - delta_rate_pct;
            if veto && net < -tol {
                return (false, net);
            }
            if w > 0.0 {
                let cnet = if net.is_finite() {
                    net.clamp(-30.0, 30.0)
                } else {
                    0.0
                };
                weighted_net += w * cnet;
                total_w += w;
            }
        }
        if total_w <= 0.0 {
            return (false, 0.0);
        }
        let score = weighted_net / total_w;
        (score > 1e-7, score)
    }
}

impl IqaObjective {
    /// Total number of score slots (`1` for internal SSIM2 + `terms.len()` external).
    pub fn num_slots(&self) -> usize {
        1 + self.terms.len()
    }

    /// Prepare warm references for all external terms once per frame.
    pub fn prepare_reference(&mut self, ref_linear: [&[f32]; 3], w: usize, h: usize) {
        for term in &mut self.terms {
            term.oracle.prepare_reference(ref_linear, w, h);
            term.slope = 0.0;
        }
        self.ssim2_slope = 0.0;
        self.prepared_dims = (w, h);
    }

    /// Prepare warm references only if dimensions changed or reference was not prepared yet,
    /// preserving already-calibrated slopes when called from nested stages or after
    /// [`Self::release_references`].
    pub fn prepare_reference_if_needed(&mut self, ref_linear: [&[f32]; 3], w: usize, h: usize) {
        if self.prepared_dims != (w, h) {
            if self.has_valid_slope() {
                for term in &mut self.terms {
                    term.oracle.prepare_reference(ref_linear, w, h);
                }
                self.prepared_dims = (w, h);
            } else {
                self.prepare_reference(ref_linear, w, h);
            }
        }
    }

    /// Sum of reported reference cache bytes across all external oracle terms.
    pub fn estimated_reference_bytes(&self, w: usize, h: usize) -> u64 {
        self.terms
            .iter()
            .filter_map(|t| t.oracle.reference_memory_bytes(w, h))
            .fold(0u64, u64::saturating_add)
    }

    /// Release cached full-frame references on all external oracle terms while preserving
    /// calibrated exchange slopes; resets `prepared_dims` so [`Self::prepare_reference_if_needed`]
    /// lazily rebuilds references if a later stage evaluates them.
    pub fn release_references(&mut self) {
        for term in &mut self.terms {
            term.oracle.release_reference();
        }
        self.prepared_dims = (0, 0);
    }

    /// Evaluate scalar losses for all terms (index 0 = `ssim2_loss`, `1..` = external).
    pub fn score_all(
        &mut self,
        ssim2_loss: f64,
        cand_linear: [&[f32]; 3],
        stride: usize,
        w: usize,
        h: usize,
    ) -> Vec<f64> {
        let mut out = Vec::with_capacity(1 + self.terms.len());
        out.push(ssim2_loss);
        for term in &mut self.terms {
            if (term.weight > 0.0 || term.veto_guard)
                && (term.tier != EvalTier::CropScreenOnly || term.slope <= 0.0)
            {
                out.push(term.oracle.score(cand_linear, stride, w, h));
            } else {
                out.push(0.0);
            }
        }
        out
    }

    /// Evaluate scalar losses AND build a mean-1.0 normalized combined spatial
    /// per-8x8-block distortion map across all terms with `map_weight > 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn score_all_and_map(
        &mut self,
        ssim2_loss: f64,
        ssim2_block_map: &[f32],
        cand_linear: [&[f32]; 3],
        stride: usize,
        w: usize,
        h: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        combined_block_map: &mut [f32],
    ) -> Vec<f64> {
        let n_blocks = xsize_blocks * ysize_blocks;
        debug_assert_eq!(combined_block_map.len(), n_blocks);
        combined_block_map.fill(0.0);
        let mut total_map_w = 0.0f32;

        if self.ssim2_map_weight > 0.0 && ssim2_block_map.len() == n_blocks {
            accumulate_normalized_map(
                ssim2_block_map,
                self.ssim2_map_weight,
                self.map_power,
                combined_block_map,
            );
            total_map_w += self.ssim2_map_weight;
        }

        let mut tmp_map = vec![0.0f32; n_blocks];
        let mut out = Vec::with_capacity(1 + self.terms.len());
        out.push(ssim2_loss);
        for term in &mut self.terms {
            if term.map_weight > 0.0 {
                tmp_map.fill(0.0);
                let loss = term.oracle.score_and_block_map(
                    cand_linear,
                    stride,
                    w,
                    h,
                    xsize_blocks,
                    ysize_blocks,
                    &mut tmp_map,
                );
                out.push(loss);
                accumulate_normalized_map(
                    &tmp_map,
                    term.map_weight,
                    self.map_power,
                    combined_block_map,
                );
                total_map_w += term.map_weight;
            } else if term.weight > 0.0 || term.veto_guard {
                out.push(term.oracle.score(cand_linear, stride, w, h));
            } else {
                out.push(0.0);
            }
        }
        if total_map_w > 0.0 {
            let inv = 1.0 / total_map_w;
            for v in combined_block_map.iter_mut() {
                *v *= inv;
            }
        }
        out
    }

    /// Calibrate per-metric local exchange slopes `ΔLoss / ΔRate_%` from the
    /// uniform `+1` finer / half-frame `-1` coarser shift triple.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_slopes(
        &mut self,
        plain: &[f64],
        fine: &[f64],
        coarse: &[f64],
        r_plain: f64,
        r_fine: f64,
        r_coarse: f64,
    ) {
        let calc = |lp: f64, lf: f64, lc: f64| -> f64 {
            let dr_f = r_fine - r_plain;
            let dr_c = r_plain - r_coarse;
            let raw_sf = if dr_f >= 0.5 { (lp - lf) / dr_f } else { 0.0 };
            let raw_sc = if dr_c >= 0.5 { (lc - lp) / dr_c } else { 0.0 };
            // Reject a severely asymmetric collapsing opposite chord ONLY when the strong chord
            // already produced a positive slope (so `raw_sf <= 0` jitter can still fall back to `raw_sc`).
            let s_f = if raw_sf > 0.0 && !(raw_sc > 0.0 && dr_c >= 5.0 && dr_f < 0.25 * dr_c) {
                raw_sf
            } else {
                0.0
            };
            let s_c = if raw_sc > 0.0 && !(raw_sf > 0.0 && dr_f >= 5.0 && dr_c < 0.25 * dr_f) {
                raw_sc
            } else {
                0.0
            };
            // Geometric mean with asymmetric collapse & cliff guards:
            // - Never let a collapsed deadzone/EPF fine chord (`s_f << s_c` when `dr_c >= 5%`)
            //   drag a healthy coarse chord down by 10x (which makes `ΔLoss / slope` explode
            //   and causes rate bloat + false vetoes on low-bitrate native frames).
            // - Still cap a steep outlier fine chord at `2.0 * s_c`.
            let s = if s_f > 0.0 && s_c > 0.0 {
                let s_f_floor = if dr_c >= 5.0 { s_f.max(0.5 * s_c) } else { s_f };
                let s_c_clamped = s_c.min(2.0 * s_f_floor);
                let s_f_clamped = s_f_floor.min(2.0 * s_c);
                (s_f_clamped * s_c_clamped).sqrt()
            } else if s_f > 0.0 {
                s_f
            } else if s_c > 0.0 {
                s_c
            } else {
                0.0
            };
            if s.is_finite() && s > 0.0 {
                s * self.mode2_slope_scale
            } else {
                0.0
            }
        };
        self.ssim2_slope = calc(plain[0], fine[0], coarse[0]);
        for (i, term) in self.terms.iter_mut().enumerate() {
            term.slope = calc(plain[i + 1], fine[i + 1], coarse[i + 1]);
        }
    }

    /// Whether at least one primary weighted full-frame term has a valid positive calibrated slope.
    pub fn has_valid_slope(&self) -> bool {
        (self.ssim2_weight > 0.0 && self.ssim2_slope > 1e-12)
            || self
                .terms
                .iter()
                .any(|t| t.tier != EvalTier::CropScreenOnly && t.weight > 0.0 && t.slope > 1e-12)
    }

    /// Evaluate a full-frame candidate move against current losses & `delta_rate_pct`
    /// (`100 * ln(cand_bits / cur_bits)` or `100 * (cand_bits - cur_bits) / ref_bits`).
    /// Returns `(accepted, weighted_net_pct)`.
    pub fn eval_move(&self, cur: &[f64], cand: &[f64], delta_rate_pct: f64) -> (bool, f64) {
        let mut total_w = 0.0f64;
        let mut weighted_net = 0.0f64;

        if (self.ssim2_weight > 0.0 || self.ssim2_veto) && self.ssim2_slope > 1e-12 {
            let net = (cur[0] - cand[0]) / self.ssim2_slope - delta_rate_pct;
            if self.ssim2_veto && net < -self.ssim2_veto_tol {
                return (false, net);
            }
            if self.ssim2_weight > 0.0 {
                let cnet = if net.is_finite() {
                    net.clamp(-30.0, 30.0)
                } else {
                    0.0
                };
                weighted_net += self.ssim2_weight * cnet;
                total_w += self.ssim2_weight;
            }
        }
        for (i, term) in self.terms.iter().enumerate() {
            if term.tier == EvalTier::CropScreenOnly
                || term.slope <= 1e-12
                || !(term.weight > 0.0 || term.veto_guard)
            {
                continue;
            }
            let net = (cur[i + 1] - cand[i + 1]) / term.slope - delta_rate_pct;
            if term.veto_guard && net < -term.veto_tol {
                return (false, net);
            }
            if term.weight > 0.0 {
                let cnet = if net.is_finite() {
                    net.clamp(-30.0, 30.0)
                } else {
                    0.0
                };
                weighted_net += term.weight * cnet;
                total_w += term.weight;
            }
        }
        if total_w <= 0.0 {
            return (false, 0.0);
        }
        let score = weighted_net / total_w;
        (score > 1e-6, score)
    }

    /// Construct the active [`DecodeBudget`] combining hard [`DecodeConstraints`] with
    /// continuous `lambda_decode`.
    #[inline]
    pub const fn decode_budget(&self) -> DecodeBudget {
        DecodeBudget {
            constraints: self.constraints,
            lambda_decode: self.lambda_decode,
        }
    }

    /// Evaluate a full-frame move while charging the continuous decode-cost penalty
    /// `lambda_decode * log2(cand_decode_cost / base_decode_cost)` in `%` BD-rate units.
    /// Identical to [`Self::eval_move`] when `self.lambda_decode <= 0.0`.
    pub fn eval_move_with_decode(
        &self,
        cur: &[f64],
        cand: &[f64],
        delta_rate_pct: f64,
        base_decode_cost: f64,
        cand_decode_cost: f64,
    ) -> (bool, f64) {
        let dec_pen = self
            .decode_budget()
            .decode_penalty_pct(base_decode_cost, cand_decode_cost);
        self.eval_move(cur, cand, delta_rate_pct + dec_pen)
    }

    /// Identify the external full-frame term with the worst net BD-rate (`net_pct`)
    /// for a move, prioritizing any term that actually tripped its `veto_guard`.
    /// Returns `Some((term_idx, net_pct, tripped_veto))`.
    pub fn worst_full_term(
        &self,
        cur: &[f64],
        cand: &[f64],
        delta_rate_pct: f64,
    ) -> Option<(usize, f64, bool)> {
        let mut best_veto: Option<(usize, f64)> = None;
        let mut best_any: Option<(usize, f64)> = None;
        for (i, term) in self.terms.iter().enumerate() {
            if term.tier == EvalTier::CropScreenOnly
                || term.slope <= 1e-12
                || !(term.weight > 0.0 || term.veto_guard)
            {
                continue;
            }
            let net = (cur[i + 1] - cand[i + 1]) / term.slope - delta_rate_pct;
            if !net.is_finite() {
                continue;
            }
            if term.veto_guard && net < -term.veto_tol && best_veto.is_none_or(|(_, v)| net < v) {
                best_veto = Some((i, net));
            }
            if best_any.is_none_or(|(_, v)| net < v) {
                best_any = Some((i, net));
            }
        }
        if let Some((idx, net)) = best_veto {
            Some((idx, net, true))
        } else {
            best_any.map(|(idx, net)| (idx, net, false))
        }
    }

    /// Compute the raw per-8x8-block spatial error map of a single external term
    /// (e.g. `ba3` for surgical `L12` hotspot rollback) without computing other terms.
    #[allow(clippy::too_many_arguments)]
    pub fn score_term_block_map(
        &mut self,
        term_idx: usize,
        cand_linear: [&[f32]; 3],
        stride: usize,
        w: usize,
        h: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        block_map: &mut [f32],
    ) -> f64 {
        let Some(term) = self.terms.get_mut(term_idx) else {
            block_map.fill(0.0);
            return 0.0;
        };
        term.oracle.score_and_block_map(
            cand_linear,
            stride,
            w,
            h,
            xsize_blocks,
            ysize_blocks,
            block_map,
        )
    }

    /// Build a parallel-safe [`CropObjective`] for a crop covering `1 / area_share`
    /// of the frame pixels (so every metric's mean loss change is scaled by
    /// `area_share = frame_px / crop_px`, matching the frame exchange rate).
    pub fn prepare_crop_evaluator(
        &self,
        ref_linear: [&[f32]; 3],
        w: usize,
        h: usize,
        area_share: f64,
    ) -> CropObjective {
        let mut terms = Vec::with_capacity(self.terms.len());
        for term in &self.terms {
            if term.tier != EvalTier::FullFrameOnly
                && term.slope > 1e-12
                && (term.weight > 0.0 || term.veto_guard)
                && let Some(crop_oracle) = term.oracle.prepare_crop(ref_linear, w, h)
            {
                terms.push((
                    crop_oracle,
                    term.weight,
                    term.veto_guard,
                    term.veto_tol,
                    term.slope * area_share.powf(term.crop_area_exp),
                ));
            }
        }
        CropObjective {
            terms,
            ssim2_weight: self.ssim2_weight,
            ssim2_veto: self.ssim2_veto,
            ssim2_veto_tol: self.ssim2_veto_tol,
            ssim2_slope: self.ssim2_slope * area_share,
            fast_screen: self.mode2_fast_screen,
        }
    }
}

fn accumulate_normalized_map(src: &[f32], weight: f32, power: f32, dst: &mut [f32]) {
    let n = src.len();
    if n == 0 || weight <= 0.0 {
        return;
    }
    let mut sum = 0.0f64;
    for &v in src {
        let clamped = if v.is_finite() && v > 0.0 { v } else { 0.0 };
        let shaped = if (power - 1.0).abs() > 1e-4 && clamped > 0.0 {
            clamped.powf(power)
        } else {
            clamped
        };
        sum += f64::from(shaped);
    }
    let mean = (sum / n as f64) as f32;
    if mean <= 1e-12 {
        return;
    }
    let scale = weight / mean;
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        let clamped = if v.is_finite() && v > 0.0 { v } else { 0.0 };
        let shaped = if (power - 1.0).abs() > 1e-4 && clamped > 0.0 {
            clamped.powf(power)
        } else {
            clamped
        };
        *d += shaped * scale;
    }
}

thread_local! {
    static ACTIVE_OBJECTIVE: RefCell<Option<Arc<Mutex<IqaObjective>>>> = const { RefCell::new(None) };
}

/// RAII guard restoring the previous thread-local [`IqaObjective`] on drop.
pub struct RdoObjectiveGuard {
    prev: Option<Arc<Mutex<IqaObjective>>>,
}

impl Drop for RdoObjectiveGuard {
    fn drop(&mut self) {
        ACTIVE_OBJECTIVE.with(|slot| {
            *slot.borrow_mut() = self.prev.take();
        });
    }
}

/// Install a composable [`IqaObjective`] on the current thread for the next encode(s).
pub fn set_rdo_objective(obj: Option<Arc<Mutex<IqaObjective>>>) -> RdoObjectiveGuard {
    let prev = ACTIVE_OBJECTIVE.with(|slot| core::mem::replace(&mut *slot.borrow_mut(), obj));
    RdoObjectiveGuard { prev }
}

/// Fetch the currently installed thread-local [`IqaObjective`], if any.
pub(crate) fn current_rdo_objective() -> Option<Arc<Mutex<IqaObjective>>> {
    ACTIVE_OBJECTIVE.with(|slot| slot.borrow().clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyOracle {
        name: &'static str,
        val: f64,
    }
    impl RdoOracle for DummyOracle {
        fn name(&self) -> &str {
            self.name
        }
        fn prepare_reference(&mut self, _: [&[f32]; 3], _: usize, _: usize) {}
        fn score(&mut self, _: [&[f32]; 3], _: usize, _: usize, _: usize) -> f64 {
            self.val
        }
        fn score_and_block_map(
            &mut self,
            _: [&[f32]; 3],
            _: usize,
            _: usize,
            _: usize,
            xb: usize,
            yb: usize,
            m: &mut [f32],
        ) -> f64 {
            for (i, v) in m.iter_mut().take(xb * yb).enumerate() {
                *v = (i + 1) as f32;
            }
            self.val
        }
    }

    #[test]
    fn calibrated_dual_veto_accepts_only_pareto_moves() {
        let mut obj = IqaObjective {
            label: String::from("test-dual"),
            terms: vec![
                OracleTerm::new(
                    Box::new(DummyOracle {
                        name: "guard",
                        val: 0.0,
                    }),
                    0.5,
                    0.5,
                )
                .with_veto(true, 0.0),
            ],
            ssim2_weight: 0.5,
            ssim2_veto: true,
            ssim2_veto_tol: 0.0,
            ..Default::default()
        };
        // Plain: [20.0, 2.0] @ r=0; Fine: [18.0, 1.8] @ r=+2%; Coarse: [22.0, 2.2] @ r=-2%
        // Slopes should be [1.0, 0.1] per 1% rate.
        obj.calibrate_slopes(&[20.0, 2.0], &[18.0, 1.8], &[22.0, 2.2], 0.0, 2.0, -2.0);
        assert!((obj.ssim2_slope - 1.0).abs() < 1e-9);
        assert!((obj.terms[0].slope - 0.1).abs() < 1e-9);

        // Move 1: both gain +1.5% quality for +1.0% rate -> net +0.5% on both -> ACCEPT
        let (ok, net) = obj.eval_move(&[20.0, 2.0], &[18.5, 1.85], 1.0);
        assert!(ok && (net - 0.5).abs() < 1e-9);

        // Move 2: SSIM2 gains +3.0% for +1.0% rate (net +2%), guard loses (net -0.5%) -> VETO!
        let (ok2, _) = obj.eval_move(&[20.0, 2.0], &[17.0, 1.95], 1.0);
        assert!(!ok2);
    }

    #[test]
    fn outlier_term_clamp_blocks_slope_collapse_hijack_without_muting_veto() {
        let mut obj = IqaObjective {
            label: String::from("test-clamp"),
            terms: vec![
                OracleTerm::new(
                    Box::new(DummyOracle {
                        name: "noisy",
                        val: 0.0,
                    }),
                    0.05,
                    0.0,
                )
                .with_veto(true, 1.0),
            ],
            ssim2_weight: 0.95,
            ssim2_veto: false,
            ssim2_slope: 1.0,
            ..Default::default()
        };
        obj.terms[0].slope = 0.01;

        // Primary SSIM2 loses -3.0% net, noisy term claims +120% net -> clamped to +30%:
        // weighted = 0.95*(-3.0) + 0.05*(+30.0) = -2.85 + 1.50 = -1.35% -> REJECT!
        let (ok, score) = obj.eval_move(&[20.0, 2.0], &[22.0, 0.79], 1.0);
        assert!(
            !ok,
            "noisy +120% spike must not hijack weighted move (score={score})"
        );
        assert!((score - (-1.35)).abs() < 1e-6, "got {score}");

        // Veto remains un-clamped: if noisy drops -50%, it still vetoes with full -50% reported.
        let (ok_veto, veto_net) = obj.eval_move(&[20.0, 2.0], &[18.0, 2.49], 1.0);
        assert!(!ok_veto);
        assert!((veto_net - (-50.0)).abs() < 1e-6, "got {veto_net}");
    }

    #[test]
    fn calibrate_slopes_guards_against_collapsed_fine_chord() {
        let mut obj = IqaObjective::default();
        obj.terms.push(
            OracleTerm::new(
                Box::new(DummyOracle {
                    name: "ba3",
                    val: 0.0,
                }),
                0.35,
                0.45,
            )
            .with_veto(true, 1.0)
            .with_tier(EvalTier::FullFrameOnly),
        );
        // Reproduces 11554-native d=14.0 (`ba3` fine chord collapses to 0.0009 while healthy
        // coarse chord over -12.95% rate is 0.015) and 11552-native d=25.0 (`s2` fine chord
        // collapses to 0.009 while healthy coarse chord over -12.95% rate is 0.25).
        let plain = [20.0, 1.50];
        let fine = [20.0 - 0.009 * 13.0, 1.50 - 0.0009 * 13.0];
        let coarse = [20.0 + 0.25 * 13.0, 1.50 + 0.015 * 13.0];
        obj.calibrate_slopes(&plain, &fine, &coarse, 0.0, 13.0, -13.0);
        assert!(
            obj.ssim2_slope > 0.15 && obj.ssim2_slope <= 0.25,
            "s2_slope must not collapse 14x: got {}",
            obj.ssim2_slope
        );
        assert!(
            obj.terms[0].slope > 0.010 && obj.terms[0].slope <= 0.015,
            "ba3_slope must not collapse 10x: got {}",
            obj.terms[0].slope
        );
    }

    #[test]
    fn worst_full_term_identifies_vetoing_term() {
        let mut obj = IqaObjective {
            label: String::from("test-worst"),
            terms: vec![
                OracleTerm::new(
                    Box::new(DummyOracle {
                        name: "ba3",
                        val: 0.0,
                    }),
                    0.35,
                    0.45,
                )
                .with_veto(true, 1.0)
                .with_tier(EvalTier::FullFrameOnly),
                OracleTerm::new(
                    Box::new(DummyOracle {
                        name: "marg",
                        val: 0.0,
                    }),
                    0.35,
                    0.0,
                )
                .with_tier(EvalTier::CropScreenOnly),
                OracleTerm::new(
                    Box::new(DummyOracle {
                        name: "za",
                        val: 0.0,
                    }),
                    0.15,
                    0.25,
                )
                .with_veto(true, 1.0),
            ],
            ssim2_weight: 0.45,
            ssim2_slope: 0.5,
            ..Default::default()
        };
        obj.terms[0].slope = 0.02;
        obj.terms[1].slope = 0.02;
        obj.terms[2].slope = 0.40;
        // ba3 jumps +0.60 -> net = -0.60/0.02 - (-1.0) = -29.0% (veto!); za improves +4%.
        let res = obj.worst_full_term(&[20.0, 3.0, 0.0, 30.0], &[18.0, 3.60, 0.0, 28.4], -1.0);
        let (idx, net, tripped) = res.expect("must identify ba3");
        assert_eq!(idx, 0);
        assert!(tripped);
        assert!((net - (-29.0)).abs() < 1e-6, "got {net}");
    }

    #[test]
    fn eval_move_with_decode_trades_decode_speed_against_bd_rate() {
        let mut obj = IqaObjective {
            label: String::from("test-dec-lag"),
            ssim2_weight: 1.0,
            ssim2_slope: 1.0,
            lambda_decode: 4.0, // 4% BD-rate per 2x slower decode
            ..Default::default()
        };
        let epf2 = DecodeCostModel::estimate_relative_cost(2, false, false, false, 0.0, 0.0);
        let epf3 = DecodeCostModel::estimate_relative_cost(3, false, false, false, 0.0, 0.0);
        // +42% slower decode => log2(1.42) * 4.0 ≈ +2.02% BD-rate penalty.
        // Small perceptual gain (+1.0% net at 0 rate change) is REJECTED:
        let (ok_small, net_small) = obj.eval_move_with_decode(&[20.0], &[19.0], 0.0, epf2, epf3);
        assert!(
            !ok_small && net_small < -0.9,
            "expected reject, got {net_small}"
        );
        // Large perceptual gain (+4.5% net at 0 rate change) is ACCEPTED:
        let (ok_big, net_big) = obj.eval_move_with_decode(&[20.0], &[15.5], 0.0, epf2, epf3);
        assert!(ok_big && net_big > 2.0, "expected accept, got {net_big}");
        // With lambda_decode == 0.0, behaves identically to eval_move:
        obj.lambda_decode = 0.0;
        let (ok_free, net_free) = obj.eval_move_with_decode(&[20.0], &[19.0], 0.0, epf2, epf3);
        assert!(ok_free && (net_free - 1.0).abs() < 1e-9);
    }

    #[test]
    fn libjxl_exact_compat_ignores_active_rdo_objective() {
        use crate::api::EncoderStrategy;
        use crate::{LossyConfig, PixelLayout};

        let (w, h) = (32u32, 32u32);
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 3;
                rgb[i] = ((x * 7 + y * 3) % 256) as u8;
                rgb[i + 1] = ((x * 5 + y * 11) % 256) as u8;
                rgb[i + 2] = ((x * 13 + y * 2) % 256) as u8;
            }
        }

        let jxl_plain = LossyConfig::new(2.0)
            .with_effort(7)
            .with_strategy(EncoderStrategy::Libjxl)
            .encode_request(w, h, PixelLayout::Rgb8)
            .encode(&rgb)
            .expect("libjxl compat encode without objective");

        // Install an aggressive thread-local Mode 2 objective with fast_decode constraints.
        let obj = Arc::new(Mutex::new(IqaObjective {
            label: String::from("must-be-ignored-in-libjxl-compat"),
            mode2_enable: true,
            constraints: DecodeConstraints::fast_decode(),
            ..Default::default()
        }));
        let _guard = set_rdo_objective(Some(obj));

        let jxl_with_obj = LossyConfig::new(2.0)
            .with_effort(7)
            .with_strategy(EncoderStrategy::Libjxl)
            .encode_request(w, h, PixelLayout::Rgb8)
            .encode(&rgb)
            .expect("libjxl compat encode with active objective");

        assert_eq!(
            jxl_plain, jxl_with_obj,
            "EncoderStrategy::Libjxl must produce byte-identical output even when a thread-local IqaObjective is set"
        );
    }

    #[test]
    fn oracle_reference_lifecycle_reports_bytes_and_preserves_slopes_on_reprepare() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct MemCountingOracle {
            prepares: Arc<AtomicUsize>,
            releases: Arc<AtomicUsize>,
            bytes_per_px: u64,
        }
        impl RdoOracle for MemCountingOracle {
            fn name(&self) -> &str {
                "mem-count"
            }
            fn prepare_reference(&mut self, _: [&[f32]; 3], _: usize, _: usize) {
                self.prepares.fetch_add(1, Ordering::Relaxed);
            }
            fn score(&mut self, _: [&[f32]; 3], _: usize, _: usize, _: usize) -> f64 {
                0.0
            }
            fn score_and_block_map(
                &mut self,
                _: [&[f32]; 3],
                _: usize,
                _: usize,
                _: usize,
                _: usize,
                _: usize,
                block_map: &mut [f32],
            ) -> f64 {
                block_map.fill(1.0);
                0.0
            }
            fn reference_memory_bytes(&self, w: usize, h: usize) -> Option<u64> {
                Some((w as u64) * (h as u64) * self.bytes_per_px)
            }
            fn release_reference(&mut self) {
                self.releases.fetch_add(1, Ordering::Relaxed);
            }
        }

        let prepares = Arc::new(AtomicUsize::new(0));
        let releases = Arc::new(AtomicUsize::new(0));
        let mut obj = IqaObjective {
            label: String::from("test-ref-mem"),
            terms: vec![OracleTerm::new(
                Box::new(MemCountingOracle {
                    prepares: prepares.clone(),
                    releases: releases.clone(),
                    bytes_per_px: 48,
                }),
                1.0,
                0.0,
            )],
            ssim2_weight: 1.0,
            ..Default::default()
        };
        assert_eq!(obj.estimated_reference_bytes(100, 50), 100 * 50 * 48);

        let plane = vec![0.5f32; 64];
        obj.prepare_reference([&plane, &plane, &plane], 8, 8);
        assert_eq!(obj.prepared_dims, (8, 8));
        assert_eq!(prepares.load(Ordering::Relaxed), 1);

        obj.ssim2_slope = 0.75;
        obj.terms[0].slope = 1.25;
        obj.release_references();
        assert_eq!(obj.prepared_dims, (0, 0));
        assert_eq!(releases.load(Ordering::Relaxed), 1);
        assert!((obj.ssim2_slope - 0.75).abs() < 1e-12);
        assert!((obj.terms[0].slope - 1.25).abs() < 1e-12);

        obj.prepare_reference_if_needed([&plane, &plane, &plane], 8, 8);
        assert_eq!(obj.prepared_dims, (8, 8));
        assert_eq!(prepares.load(Ordering::Relaxed), 2);
        assert!((obj.ssim2_slope - 0.75).abs() < 1e-12);
        assert!((obj.terms[0].slope - 1.25).abs() < 1e-12);
    }
}
