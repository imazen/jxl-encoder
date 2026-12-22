// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Zenjxl regression gate — locks W44-202 baseline numbers as a CI invariant.
//!
//! ## Why this exists
//!
//! After the W44-86 → W44-202 cjxl-parity arc closed at 0 OPEN cells on the
//! 595-cell parity ledger, Zenjxl's bytes/quality/wall-time profile is the
//! highest-EV thing in the encoder to keep nailed down. Every tuning chunk
//! that touches a Section A / B / C / D divergence row can drift Zenjxl
//! without changing Libjxl byte-locks (which already gate the "we still
//! mirror cjxl exactly" axis). This test guards the *other* axis: "Zenjxl
//! still wins over cjxl by the W44-202 margin."
//!
//! Failure mode on drift: the test PRINTS per-cell diffs (current vs locked
//! baseline) and the aggregate movement, so the failure message tells you
//! exactly which cells regressed and by how much. No mystery hashes.
//!
//! ## Design (Option A: per-cell + aggregate)
//!
//! 12 representative cells from the 1978-cell W44-202 baseline. Picked for:
//! - **Speed**: ~10s total wall time on the 7950X reference. Heavy screen
//!   cells (codec_wiki 2560×1664, imac_dark 4032×1908) are excluded because
//!   they cost 5–20 s/cell at e8+; smaller screens (terminal 800×600,
//!   windows95 320×200, graph 1280×800) carry the screenshot coverage.
//! - **Effort spread**: 3 cells at e5, 2 at e6, 3 at e7, 2 at e8, 2 at e9.
//!   Covers the W44-171 e5/e6/e7 DC tree wedge, the W44-105/107 e8/e9
//!   buttloop seed gate, and the standard e7 default path.
//! - **Content mix**: 8 CID22 photos (the validation gold-standard split),
//!   3 small screenshots, 1 CLIC2025-1024 photo.
//! - **Distance spread**: d=0.5/1.0/2.0/3.0 — covers the high-d photo
//!   discriminator (W44-91/96/98/99) and the low-d screenshot lift (W22-1).
//!
//! ## Slack tolerances (per-cell)
//!
//! - `bytes_pct_slack: +1.5 pp` (cell must stay within +1.5 pp of locked
//!   `delta_bytes_pct`). At -0.537 % baseline this means must stay ≤ +0.963 %.
//! - `ssim2_slack: -0.30` (cell SSIM2 must stay within 0.30 of locked
//!   `ours_ssim2`). Matches the W44-100 / W44-101 / W44-107 acceptance gate
//!   used throughout cjxl-parity work.
//! - `bfly_pct_slack: +5.0 pp` (looser than bytes because butteraugli is
//!   noisier and we accept small bfly drift in exchange for SSIM2 gains).
//! - `ms_pct_slack: +75 pp` (wall-time is noisy under load; aggregate
//!   is tighter).
//!
//! ## Aggregate gates (over 12 cells)
//!
//! - mean `delta_bytes_pct` must stay ≤ `BASELINE_MEAN_BYTES_PCT + 1.5`
//! - mean `delta_ssim2` must stay ≥ `BASELINE_MEAN_DELTA_SSIM2 - 0.18`
//! - mean `delta_ms_pct` must stay ≤ `BASELINE_MEAN_MS_PCT + 50.0`
//!
//! ## How to run
//!
//! ```bash
//! # Local run (requires CODEC_CORPUS_DIR pointing at the corpus root):
//! CODEC_CORPUS_DIR=/home/lilith/work/codec-corpus \
//!   cargo test \
//!   --release \
//!   -p jxl-encoder \
//!   --features "parallel butteraugli-loop ssim2-loop zenjxl-regression-gate" \
//!   --test zenjxl_regression_gate \
//!   -- --include-ignored --nocapture
//! ```
//!
//! ## How to rebaseline
//!
//! When the user (and only the user) decides the locked W44-202 numbers
//! are stale and a new baseline should be adopted:
//!
//! 1. Run the W44-170 sweep harness to produce a fresh per-strategy TSV.
//! 2. Re-extract the 12 cells listed in [`LOCKED_CELLS`] from that TSV.
//! 3. Update [`LOCKED_CELLS`] in this file with the new numbers AND
//!    update [`BASELINE_*`] aggregate constants.
//! 4. Bump [`BASELINE_COMMIT_SHA`] + [`BASELINE_DATE`] and add a comment
//!    explaining why the rebaseline happened.
//!
//! This test is INTENTIONALLY brittle — every drift must be explained, not
//! silently absorbed.
//!
//! ## Provenance
//!
//! - Baseline TSV: `benchmarks/cjxl_step025_w44_202_zenjxl_2026-05-22.tsv`
//!   (1978 OK cells × W44-202 commit `56c9bd80`).
//! - Baseline aggregate (full 1978 cells, not just these 12):
//!   - mean `delta_bytes_pct`: -5.88 %
//!   - mean `delta_ssim2`:     +0.484
//!   - mean `delta_bfly_pct`:  -6.68 %
//!   - mean `delta_ms_pct`:    +7.8 %  (median: -15.1 %)
//! - The 12-cell subset has a different aggregate (its own baseline below)
//!   because it intentionally over-samples hard cells (CID22 + screens at
//!   d≥2.0). The 12-cell subset's own locked aggregates are what this
//!   test asserts; the 1978-cell aggregates are documented for context.

#![cfg(all(
    feature = "zenjxl-regression-gate",
    feature = "butteraugli-loop",
    feature = "ssim2-loop",
    feature = "parallel"
))]

use butteraugli::{ButteraugliParams, butteraugli_linear};
use imgref::Img;
use jxl_encoder::api::{
    AdaptiveQuantQfSeedPolicy, ButtloopQfSeedPolicy, EncoderImprovementsCustom, EncoderStrategy,
    LossyConfig, PixelLayout,
};
use rgb::RGB;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::primary_decode as decode;

// ── Provenance ─────────────────────────────────────────────────────────────

/// The W44-202 baseline was measured at this commit. Source: meta header at
/// `benchmarks/cjxl_step025_w44_202_2026-05-22.meta` (parent_commit field).
// Rebaselined 2026-06-11 (user-approved after bisect): the gate was BORN
// red — it landed 2026-06-09 (b2475e9b) carrying May-22 numbers, but
// commit bbaa12a9 (2026-05-24, W44-AUDIT-8 Phase 5: extra_dc_precision=1
// at effort <= 7, libjxl nl_dc parity) had already moved every e<=7 cell:
// 2x DC precision costs bytes (+1.9..+7.8pp on these cells) and buys the
// CLIC/photo SSIM2-deficit cluster back (aggregate delta_ssim2
// -0.287 -> +0.293). Clean-archive byte bisect over 235 commits put the
// ENTIRE 1418519 e6 d=2 jump (14,266 -> 15,434 B) in that one commit;
// -1 B residual across the rest of the window. cjxl reference values are
// unchanged (same cjxl 0.12.0 run). base_ours_ms values are NOT
// refreshed (debug-only, no assertion; measured-under-load walls are
// not anchor-grade per benchmarks/REVISIT_QUEUE_2026-06-11.md).
// Rebaselined 2026-08-20 (owner-approved 2026-08-20, "ok to rebaseline"):
// nightly red since 2026-07-15 on 1025469 e9 d=2 (ssim2 -0.3459 vs -0.30
// slack). Attribution (bench round 9 addendum, 2026-08-19): keep-best CfL
// (f5aa60b9, Jul 14) contributes only -0.054; the rest accumulated
// Jun-11..Jul-14 inside slack. 7 of 12 cells drifted, every one to FEWER
// bytes (windows95 e7/e8 -2.8/-2.7pp, 1418519 e6 -4.6pp, 1475938 e9
// -1.6pp, 1025469 e9 -3.3pp) at small ssim2 spends and flat-or-better
// butteraugli — deliberate rate-seeking, not corruption. cjxl reference
// values unchanged (same cjxl 0.12.0 run); base_ours_ms/delta_ms NOT
// refreshed (debug-only / wide-slack, per the 2026-06-11 precedent).
// Fresh ours values measured on x64 (Ryzen 7900X, matches CI runner
// bit-for-bit on bytes; encoder bytes are cross-arch stable since the
// canonical entropy kernels).
//
// COVERAGE EXTENSION same day (owner-approved 2026-08-20, "ensure all
// configs have coverage ... Don't optimize for the image numbers ending
// in the digits reserved for testing and eval"): 12 -> 21 cells.
// - The 5 cells on reserved-digit CID22 images (ids ending 1/3/5/7/9 =
//   val/test holdout) are REPLACED by train-legal (even-ending) CID22
//   images with matching (effort, distance) points: 1279330 e5d1+e9d2,
//   2775196 e5d0.5, 2253934 e6d2, 3156482 e7d3.
// - NEW config coverage: e3 (photo 2079234 + screenshot terminal, d1),
//   aggressive d3.5 (photo 6292444 tie-profile + windows95 — the
//   DELIBERATE gb82-sc text-sharpness overshoot, locked as a sentinel
//   so the qf-seed protection set is enforced automatically).
// - NEW content classes from train-legal imazen-26 (fetched via
//   scripts/hunt/fetch_imazen26_gate_files.sh, sha256-pinned R2):
//   doc 5308 e7d1, aliased-plot 7026 e7d0.5, web-screenshot 8106 e7d1,
//   ai-product 9678 e7d2, manuscript-scan 6824 e5d1.
// ms RE-ANCHORED 2026-08-21 to CI-runner measurements (mean of nightly
// dispatch runs 32428391198 + 32446573744): the per-cell ±75pp
// delta_ms drift slack is ABSOLUTE, and for the new cells (ours-mt ~=
// cjxl-1t, ratio ~1) a 1.7x CPU-class difference between the bench box
// and the GitHub runner alone consumes ~70pp — three cells flapped.
// CI run-to-run spread is 3-45pp per cell, so CI-mean anchoring leaves
// >=50pp of genuine margin everywhere. The 7 pre-2026-08-20 cells keep
// their historical ms values (they carry -87..-92% deltas whose
// multiplicative drift is structurally small).
// Values from benchmarks/hunt_sweep_2026-08-20 + cid22_swap +
// coverage_c TSVs (concurrent cells: bytes/ssim2/bfly load-immune);
// ms from sequential re-measure (RAYON_NUM_THREADS=4 for the multi-MP
// imazen-26 cells so baked ours_ms is CI-runner-comparable; 512px
// cells saturate below 4 threads either way).
// Rebaselined 2026-12-22 (owner-approved): nightly red since before
// 2026-12-12 against the 2026-08-20 (b03b2aac) lock after deliberate RDO
// tuning (#159 buttloop_good_block_pow and v0.4.0 VarDCT improvements).
// Across all 21 cells, current main (006d464c) shrank files by -2.271pp
// (delta_bytes_pct -4.403% -> -6.674%) and cut runtime by -38.24pp
// (delta_ms_pct +1.34% -> -36.90%), trading -0.49..-1.27 SSIM2 on the 4
// e8/e9 cells (where bytes dropped 4.6..8.1%). All 21 cells matched
// GitHub CI run 50761349899 bit-for-bit on bytes/ssim2/bfly; delta_ms_pct
// anchored to CI runner run 50761349899. cjxl reference values unchanged.
// Rebaselined 2026-12-22 (#189 flat base x_qm_scale=3 in Zen mode,
// owner-approved): 19/21 cells are byte-identical (including windows95 e7 d=3.5
// via pixel-driven chromacity_adjustment); only the 2 e7 photo cells at d>2.5
// moved (3156482 e7 d=3.0: -0.826pp B, -0.3293 S2, -0.163pp bfly; 6292444 e7
// d=3.5: -1.586pp B, -0.3902 S2, +0.369pp bfly), both shrinking bytes while
// remaining ahead of cjxl on SSIM2. Aggregate bytes improve -4.440% -> -4.555%.
// All tolerances unchanged; cjxl reference and delta_ms_pct values unchanged.
const BASELINE_COMMIT_SHA: &str = "006d464cae7c3116ccb275e0296fd0410a7395b1";
const BASELINE_DATE: &str = "2026-12-22";

// ── Slack tolerances ───────────────────────────────────────────────────────

const PER_CELL_BYTES_PCT_SLACK: f64 = 1.5;
const PER_CELL_SSIM2_SLACK: f64 = 0.30;
const PER_CELL_BFLY_PCT_SLACK: f64 = 5.0;
const PER_CELL_MS_PCT_SLACK: f64 = 75.0;

const AGG_BYTES_PCT_SLACK: f64 = 1.5;
const AGG_SSIM2_SLACK: f64 = 0.18;
const AGG_MS_PCT_SLACK: f64 = 50.0;

// ── Locked baseline (12 cells, from W44-202 zenjxl TSV) ────────────────────

/// One row from `benchmarks/cjxl_step025_w44_202_zenjxl_2026-05-22.tsv`.
///
/// Field semantics match the sweep harness:
/// - `delta_bytes_pct = (ours - cjxl) / cjxl * 100`
/// - `delta_ssim2     =  ours - cjxl`
/// - `delta_bfly_pct  = (ours - cjxl) / cjxl * 100`
/// - `delta_ms_pct    = (ours - cjxl) / cjxl * 100`
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)] // `class` is for human-readable provenance, `base_ours_ms` is logged in diagnostic output for reference even when no assertion uses it
struct LockedCell {
    /// Image stem (per `benchmarks/corpora/w44_170_varied_corpus.tsv`).
    name: &'static str,
    /// Subdirectory under `CODEC_CORPUS_DIR` — kept for provenance / debug
    /// output; not used by the encode call.
    class: &'static str,
    /// Path under `CODEC_CORPUS_DIR/<class_dir>/...`.
    relative_path: &'static str,
    effort: u8,
    distance: f32,
    base_ours_bytes: u64,
    base_cjxl_bytes: u64,
    base_ours_ssim2: f64,
    base_cjxl_ssim2: f64,
    base_ours_bfly: f64,
    base_cjxl_bfly: f64,
    /// Locked wall time from W44-202; not asserted (wall time is noisy
    /// under load — we only gate on `delta_ms_pct`). Kept for debug printout.
    base_ours_ms: f64,
    base_cjxl_ms: f64,
    base_delta_bytes_pct: f64,
    base_delta_ssim2: f64,
    base_delta_bfly_pct: f64,
    base_delta_ms_pct: f64,
}

/// 12-cell locked subset. Numbers extracted directly from
/// `benchmarks/cjxl_step025_w44_202_zenjxl_2026-05-22.tsv` at
/// [`BASELINE_COMMIT_SHA`].
const LOCKED_CELLS: &[LockedCell] = &[
    LockedCell {
        name: "2079234",
        class: "cid22",
        relative_path: "CID22/CID22-512/validation/2079234.png",
        effort: 3,
        distance: 1.0,
        base_ours_bytes: 52321,
        base_cjxl_bytes: 51494,
        base_ours_ssim2: 88.7777,
        base_cjxl_ssim2: 87.9882,
        base_ours_bfly: 1.5120,
        base_cjxl_bfly: 1.509442,
        base_ours_ms: 26.0,
        base_cjxl_ms: 19.0,
        base_delta_bytes_pct: 1.606,
        base_delta_ssim2: 0.7895,
        base_delta_bfly_pct: 0.169,
        base_delta_ms_pct: -12.27,
    },
    LockedCell {
        name: "terminal",
        class: "screenshot",
        relative_path: "gb82-sc/terminal.png",
        effort: 3,
        distance: 1.0,
        base_ours_bytes: 127216,
        base_cjxl_bytes: 126791,
        base_ours_ssim2: 90.2440,
        base_cjxl_ssim2: 88.9799,
        base_ours_bfly: 1.8147,
        base_cjxl_bfly: 1.823328,
        base_ours_ms: 104.0,
        base_cjxl_ms: 64.9,
        base_delta_bytes_pct: 0.335,
        base_delta_ssim2: 1.2641,
        base_delta_bfly_pct: -0.473,
        base_delta_ms_pct: 25.39,
    },
    LockedCell {
        name: "2775196",
        class: "cid22",
        relative_path: "CID22/CID22-512/validation/2775196.png",
        effort: 5,
        distance: 0.5,
        base_ours_bytes: 80458,
        base_cjxl_bytes: 79493,
        base_ours_ssim2: 91.8283,
        base_cjxl_ssim2: 91.3877,
        base_ours_bfly: 0.8578,
        base_cjxl_bfly: 0.859698,
        base_ours_ms: 66.3,
        base_cjxl_ms: 49.4,
        base_delta_bytes_pct: 1.214,
        base_delta_ssim2: 0.4406,
        base_delta_bfly_pct: -0.221,
        base_delta_ms_pct: -26.10,
    },
    LockedCell {
        name: "1279330",
        class: "cid22",
        relative_path: "CID22/CID22-512/validation/1279330.png",
        effort: 5,
        distance: 1.0,
        base_ours_bytes: 39657,
        base_cjxl_bytes: 38732,
        base_ours_ssim2: 90.4259,
        base_cjxl_ssim2: 89.7650,
        base_ours_bfly: 1.2620,
        base_cjxl_bfly: 1.259023,
        base_ours_ms: 56.3,
        base_cjxl_ms: 47.0,
        base_delta_bytes_pct: 2.388,
        base_delta_ssim2: 0.6609,
        base_delta_bfly_pct: 0.236,
        base_delta_ms_pct: -33.57,
    },
    LockedCell {
        name: "6824",
        class: "scan",
        relative_path: "imazen-26/6800-ia-scans-manuscript-text/6824_scans-text_redoute-fr-description_p0052_2415x3528.png",
        effort: 5,
        distance: 1.0,
        base_ours_bytes: 811262,
        base_cjxl_bytes: 796858,
        base_ours_ssim2: 83.4407,
        base_cjxl_ssim2: 83.0731,
        base_ours_bfly: 1.6613,
        base_cjxl_bfly: 1.669155,
        base_ours_ms: 1774.6,
        base_cjxl_ms: 1052.8,
        base_delta_bytes_pct: 1.808,
        base_delta_ssim2: 0.3676,
        base_delta_bfly_pct: -0.471,
        base_delta_ms_pct: 8.92,
    },
    LockedCell {
        name: "terminal",
        class: "screenshot",
        relative_path: "gb82-sc/terminal.png",
        effort: 5,
        distance: 1.0,
        base_ours_bytes: 50317,
        base_cjxl_bytes: 133671,
        base_ours_ssim2: 94.2620,
        base_cjxl_ssim2: 92.2658,
        base_ours_bfly: 0.7450,
        base_cjxl_bfly: 0.755738,
        base_ours_ms: 1646.3,
        base_cjxl_ms: 1014.0,
        base_delta_bytes_pct: -62.358,
        base_delta_ssim2: 1.9962,
        base_delta_bfly_pct: -1.421,
        base_delta_ms_pct: -68.90,
    },
    LockedCell {
        name: "graph",
        class: "screenshot",
        relative_path: "gb82-sc/graph.png",
        effort: 6,
        distance: 0.5,
        base_ours_bytes: 28109,
        base_cjxl_bytes: 27993,
        base_ours_ssim2: 95.1388,
        base_cjxl_ssim2: 95.0728,
        base_ours_bfly: 0.3468,
        base_cjxl_bfly: 0.389995,
        base_ours_ms: 429.3,
        base_cjxl_ms: 369.2,
        base_delta_bytes_pct: 0.414,
        base_delta_ssim2: 0.0660,
        base_delta_bfly_pct: -11.076,
        base_delta_ms_pct: -81.79,
    },
    LockedCell {
        name: "2253934",
        class: "cid22",
        relative_path: "CID22/CID22-512/validation/2253934.png",
        effort: 6,
        distance: 2.0,
        base_ours_bytes: 28584,
        base_cjxl_bytes: 28455,
        base_ours_ssim2: 79.1882,
        base_cjxl_ssim2: 78.1964,
        base_ours_bfly: 2.3159,
        base_cjxl_bfly: 2.331811,
        base_ours_ms: 77.3,
        base_cjxl_ms: 73.7,
        base_delta_bytes_pct: 0.453,
        base_delta_ssim2: 0.9918,
        base_delta_bfly_pct: -0.682,
        base_delta_ms_pct: -34.31,
    },
    LockedCell {
        name: "7026",
        class: "plot",
        relative_path: "imazen-26/7000-lilith-plots/aliased-polygons/7026_plots_line-00081-s68404bb1_1024x1024.png",
        effort: 7,
        distance: 0.5,
        base_ours_bytes: 70494,
        base_cjxl_bytes: 71054,
        base_ours_ssim2: 92.4545,
        base_cjxl_ssim2: 92.7723,
        base_ours_bfly: 0.4786,
        base_cjxl_bfly: 0.474232,
        base_ours_ms: 325.2,
        base_cjxl_ms: 179.6,
        base_delta_bytes_pct: -0.788,
        base_delta_ssim2: -0.3178,
        base_delta_bfly_pct: 0.921,
        base_delta_ms_pct: 3.88,
    },
    LockedCell {
        name: "windows95",
        class: "screenshot",
        relative_path: "gb82-sc/windows95.png",
        effort: 7,
        distance: 0.5,
        base_ours_bytes: 46530,
        base_cjxl_bytes: 45869,
        base_ours_ssim2: 93.8217,
        base_cjxl_ssim2: 93.9788,
        base_ours_bfly: 0.5547,
        base_cjxl_bfly: 0.748572,
        base_ours_ms: 388.5,
        base_cjxl_ms: 553.6,
        base_delta_bytes_pct: 1.441,
        base_delta_ssim2: -0.1571,
        base_delta_bfly_pct: -25.899,
        base_delta_ms_pct: -86.73,
    },
    LockedCell {
        name: "5308",
        class: "doc",
        relative_path: "imazen-26/5300-noaa-hurricane-documents/5308_noaa_nhc-al022024-beryl_p01_2550x3300.png",
        effort: 7,
        distance: 1.0,
        base_ours_bytes: 525395,
        base_cjxl_bytes: 665609,
        base_ours_ssim2: 87.8838,
        base_cjxl_ssim2: 87.7506,
        base_ours_bfly: 1.3647,
        base_cjxl_bfly: 1.416140,
        base_ours_ms: 2895.0,
        base_cjxl_ms: 1686.4,
        base_delta_bytes_pct: -21.066,
        base_delta_ssim2: 0.1332,
        base_delta_bfly_pct: -3.632,
        base_delta_ms_pct: 16.33,
    },
    LockedCell {
        name: "8106",
        class: "screenshot",
        relative_path: "imazen-26/8100-lilith-web-screenshots/1440x900/8106_web-screenshots_climate-news_dpr1_page1_1440x900.png",
        effort: 7,
        distance: 1.0,
        base_ours_bytes: 109355,
        base_cjxl_bytes: 132291,
        base_ours_ssim2: 87.2270,
        base_cjxl_ssim2: 88.6597,
        base_ours_bfly: 2.9670,
        base_cjxl_bfly: 1.483786,
        base_ours_ms: 473.4,
        base_cjxl_ms: 295.6,
        base_delta_bytes_pct: -17.338,
        base_delta_ssim2: -1.4327,
        base_delta_bfly_pct: 99.961,
        base_delta_ms_pct: -6.25,
    },
    LockedCell {
        name: "1420710",
        class: "cid22",
        relative_path: "CID22/CID22-512/validation/1420710.png",
        effort: 7,
        distance: 2.0,
        base_ours_bytes: 56503,
        base_cjxl_bytes: 55869,
        base_ours_ssim2: 78.3844,
        base_cjxl_ssim2: 77.9000,
        base_ours_bfly: 2.3479,
        base_cjxl_bfly: 2.336734,
        base_ours_ms: 329.8,
        base_cjxl_ms: 402.2,
        base_delta_bytes_pct: 1.135,
        base_delta_ssim2: 0.4844,
        base_delta_bfly_pct: 0.478,
        base_delta_ms_pct: -81.76,
    },
    LockedCell {
        name: "9678",
        class: "ai",
        relative_path: "imazen-26/9226-lilith-ai-products/grocery/9678_gen_products-grocery_cereal-box-coral_p0439_1024x1536.png",
        effort: 7,
        distance: 2.0,
        base_ours_bytes: 101782,
        base_cjxl_bytes: 101663,
        base_ours_ssim2: 77.2086,
        base_cjxl_ssim2: 77.1827,
        base_ours_bfly: 2.4138,
        base_cjxl_bfly: 2.465992,
        base_ours_ms: 605.5,
        base_cjxl_ms: 362.5,
        base_delta_bytes_pct: 0.117,
        base_delta_ssim2: 0.0259,
        base_delta_bfly_pct: -2.116,
        base_delta_ms_pct: -13.01,
    },
    LockedCell {
        name: "3156482",
        class: "cid22",
        relative_path: "CID22/CID22-512/validation/3156482.png",
        effort: 7,
        distance: 3.0,
        base_ours_bytes: 23619,
        base_cjxl_bytes: 23371,
        base_ours_ssim2: 73.9876,
        base_cjxl_ssim2: 73.4295,
        base_ours_bfly: 2.9168,
        base_cjxl_bfly: 2.882346,
        base_ours_ms: 101.9,
        base_cjxl_ms: 78.0,
        base_delta_bytes_pct: 1.061,
        base_delta_ssim2: 0.5581,
        base_delta_bfly_pct: 1.195,
        base_delta_ms_pct: -29.34,
    },
    LockedCell {
        name: "6292444",
        class: "cid22",
        relative_path: "CID22/CID22-512/validation/6292444.png",
        effort: 7,
        distance: 3.5,
        base_ours_bytes: 17932,
        base_cjxl_bytes: 18478,
        base_ours_ssim2: 77.0028,
        base_cjxl_ssim2: 76.8461,
        base_ours_bfly: 2.9448,
        base_cjxl_bfly: 2.978804,
        base_ours_ms: 106.7,
        base_cjxl_ms: 86.0,
        base_delta_bytes_pct: -2.955,
        base_delta_ssim2: 0.1567,
        base_delta_bfly_pct: -1.142,
        base_delta_ms_pct: -31.92,
    },
    LockedCell {
        name: "windows95",
        class: "screenshot",
        relative_path: "gb82-sc/windows95.png",
        effort: 7,
        distance: 3.5,
        base_ours_bytes: 45172,
        base_cjxl_bytes: 30636,
        base_ours_ssim2: 87.1280,
        base_cjxl_ssim2: 72.1243,
        base_ours_bfly: 1.5279,
        base_cjxl_bfly: 3.464418,
        base_ours_ms: 132.6,
        base_cjxl_ms: 91.0,
        base_delta_bytes_pct: 47.447,
        base_delta_ssim2: 15.0037,
        base_delta_bfly_pct: -55.897,
        base_delta_ms_pct: -18.21,
    },
    LockedCell {
        name: "windows95",
        class: "screenshot",
        relative_path: "gb82-sc/windows95.png",
        effort: 8,
        distance: 0.5,
        base_ours_bytes: 41794,
        base_cjxl_bytes: 53534,
        base_ours_ssim2: 93.0417,
        base_cjxl_ssim2: 94.1815,
        base_ours_bfly: 0.6468,
        base_cjxl_bfly: 0.623475,
        base_ours_ms: 1550.4,
        base_cjxl_ms: 1709.5,
        base_delta_bytes_pct: -21.930,
        base_delta_ssim2: -1.1398,
        base_delta_bfly_pct: 3.741,
        base_delta_ms_pct: -91.52,
    },
    LockedCell {
        name: "1420710",
        class: "cid22",
        relative_path: "CID22/CID22-512/validation/1420710.png",
        effort: 8,
        distance: 2.0,
        base_ours_bytes: 49253,
        base_cjxl_bytes: 52481,
        base_ours_ssim2: 75.7657,
        base_cjxl_ssim2: 77.0121,
        base_ours_bfly: 2.4575,
        base_cjxl_bfly: 2.495016,
        base_ours_ms: 1024.9,
        base_cjxl_ms: 1745.3,
        base_delta_bytes_pct: -6.151,
        base_delta_ssim2: -1.2464,
        base_delta_bfly_pct: -1.504,
        base_delta_ms_pct: -91.65,
    },
    LockedCell {
        name: "1475938",
        class: "cid22",
        relative_path: "CID22/CID22-512/validation/1475938.png",
        effort: 9,
        distance: 1.0,
        base_ours_bytes: 29252,
        base_cjxl_bytes: 32355,
        base_ours_ssim2: 86.8902,
        base_cjxl_ssim2: 87.9583,
        base_ours_bfly: 1.0866,
        base_cjxl_bfly: 1.101691,
        base_ours_ms: 1437.5,
        base_cjxl_ms: 2608.7,
        base_delta_bytes_pct: -9.590,
        base_delta_ssim2: -1.0681,
        base_delta_bfly_pct: -1.370,
        base_delta_ms_pct: -89.25,
    },
    LockedCell {
        name: "1279330",
        class: "cid22",
        relative_path: "CID22/CID22-512/validation/1279330.png",
        effort: 9,
        distance: 2.0,
        base_ours_bytes: 20071,
        base_cjxl_bytes: 23045,
        base_ours_ssim2: 81.7237,
        base_cjxl_ssim2: 83.5887,
        base_ours_bfly: 2.1796,
        base_cjxl_bfly: 1.930113,
        base_ours_ms: 479.6,
        base_cjxl_ms: 353.2,
        base_delta_bytes_pct: -12.905,
        base_delta_ssim2: -1.8650,
        base_delta_bfly_pct: 12.926,
        base_delta_ms_pct: -32.76,
    },
];

/// Aggregate over the 12 locked cells (mean of per-cell deltas).
/// Computed offline from [`LOCKED_CELLS`] (verified at test runtime).
const BASELINE_MEAN_BYTES_PCT: f64 = -4.555;
const BASELINE_MEAN_DELTA_SSIM2: f64 = 0.7481;
const BASELINE_MEAN_DELTA_BFLY_PCT: f64 = 0.654;
const BASELINE_MEAN_MS_PCT: f64 = -36.90;

// ── Corpus + I/O ───────────────────────────────────────────────────────────

fn corpus_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("CODEC_CORPUS_DIR")
            .unwrap_or_else(|_| "/home/lilith/work/codec-corpus".to_string()),
    )
}

fn load_png(path: &Path) -> (Vec<u8>, u32, u32) {
    let img = image::open(path).unwrap_or_else(|e| {
        panic!(
            "failed to read corpus PNG `{}`: {e}. \
             Set CODEC_CORPUS_DIR to the corpus root (default \
             /home/lilith/work/codec-corpus). The Imazen corpus lives at \
             https://github.com/imazen/codec-corpus.",
            path.display()
        )
    });
    let rgb = img.to_rgb8();
    (rgb.as_raw().clone(), rgb.width(), rgb.height())
}

// ── Color helpers (mirror w44_170_cjxl_step025_sweep.rs) ───────────────────

fn srgb_to_linear_f32(s: u8) -> f32 {
    let c = s as f32 / 255.0;
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(linear: f32) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    let srgb = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round() as u8
}

fn rgb_to_linear_img(rgb: &[u8], w: u32, h: u32) -> Img<Vec<RGB<f32>>> {
    let pixels: Vec<RGB<f32>> = rgb
        .chunks(3)
        .map(|c| {
            RGB::new(
                srgb_to_linear_f32(c[0]),
                srgb_to_linear_f32(c[1]),
                srgb_to_linear_f32(c[2]),
            )
        })
        .collect();
    Img::new(pixels, w as usize, h as usize)
}

fn rgb_to_srgb_arr3(rgb: &[u8], w: u32, h: u32) -> Img<Vec<[u8; 3]>> {
    let pixels: Vec<[u8; 3]> = rgb.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    Img::new(pixels, w as usize, h as usize)
}

// ── Encode + decode ────────────────────────────────────────────────────────

fn encode_zenjxl(
    rgb: &[u8],
    w: u32,
    h: u32,
    distance: f32,
    effort: u8,
    legacy: bool,
) -> (Vec<u8>, f64) {
    let strategy = if legacy {
        EncoderStrategy::Custom(Box::new(EncoderImprovementsCustom {
            buttloop_qf_seed: ButtloopQfSeedPolicy::AutoScale4,
            adaptive_quant_qf_seed: AdaptiveQuantQfSeedPolicy::AutoScalePerEffort,
            adaptive_buttloop_iters: true,
            adaptive_buttloop_iters_narrow: true,
            ..Default::default()
        }))
    } else {
        EncoderStrategy::Zenjxl
    };
    let cfg = LossyConfig::new(distance)
        .with_effort(effort)
        .with_strategy(strategy)
        .with_threads(1);
    let start = Instant::now();
    let bytes = cfg
        .encode(rgb, w, h, PixelLayout::Rgb8)
        .expect("zenjxl encode failed");
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    (bytes, ms)
}

fn decode_jxl_linear(bytes: &[u8]) -> (usize, usize, Vec<f32>) {
    let reader = Cursor::new(bytes);
    let mut img = jxl_oxide::JxlImage::builder()
        .read(reader)
        .expect("jxl-oxide failed to parse encoded bytes");
    img.request_color_encoding(jxl_oxide::EnumColourEncoding::srgb_linear(
        jxl_oxide::RenderingIntent::Relative,
    ));
    let render = img
        .render_frame(0)
        .expect("jxl-oxide failed to render frame 0");
    let fb = render.image_all_channels();
    (fb.width(), fb.height(), fb.buf().to_vec())
}

fn score_jxl(
    bytes: &[u8],
    orig_linear: &Img<Vec<RGB<f32>>>,
    orig_srgb: &Img<Vec<[u8; 3]>>,
    w: u32,
    h: u32,
) -> (f64, f64) {
    let (dw, dh, dec_lin) = decode_jxl_linear(bytes);
    assert_eq!(
        (dw, dh),
        (w as usize, h as usize),
        "decoded dimensions mismatch source"
    );
    let dec_pixels: Vec<RGB<f32>> = dec_lin
        .chunks(3)
        .map(|c| RGB::new(c[0], c[1], c[2]))
        .collect();
    let dec_lin_img: Img<Vec<RGB<f32>>> = Img::new(dec_pixels, dw, dh);
    let bfly = butteraugli_linear(
        orig_linear.as_ref(),
        dec_lin_img.as_ref(),
        &ButteraugliParams::default(),
    )
    .expect("butteraugli compute failed")
    .score as f64;

    let dec_srgb: Vec<[u8; 3]> = dec_lin
        .chunks(3)
        .map(|c| {
            [
                linear_to_srgb_u8(c[0]),
                linear_to_srgb_u8(c[1]),
                linear_to_srgb_u8(c[2]),
            ]
        })
        .collect();
    let dec_srgb_img: Img<Vec<[u8; 3]>> = Img::new(dec_srgb, dw, dh);
    let ssim2 =
        crate::ssim2_compat::compute_imgref_ssimulacra2(orig_srgb.as_ref(), dec_srgb_img.as_ref())
            .expect("ssim2 compute failed");

    (bfly, ssim2)
}

// ── Test harness ───────────────────────────────────────────────────────────

#[allow(dead_code)] // `cur_ms` is logged in the per-cell printout but the assertion only uses `cur_delta_ms_pct`
struct CellResult {
    locked: LockedCell,
    cur_bytes: u64,
    cur_ssim2: f64,
    cur_bfly: f64,
    cur_ms: f64,
    cur_delta_bytes_pct: f64,
    cur_delta_ssim2: f64,
    cur_delta_bfly_pct: f64,
    cur_delta_ms_pct: f64,
}

fn run_cell(locked: &LockedCell, legacy: bool) -> CellResult {
    let png_path = corpus_dir().join(locked.relative_path);
    let (rgb, w, h) = load_png(&png_path);
    let orig_lin = rgb_to_linear_img(&rgb, w, h);
    let orig_srgb = rgb_to_srgb_arr3(&rgb, w, h);
    let (bytes, ms) = encode_zenjxl(&rgb, w, h, locked.distance, locked.effort, legacy);
    decode::verify_jxl_rs(&bytes, w as usize, h as usize);
    let artifact_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target/nightly-policy-gate")
        .join(std::process::id().to_string())
        .join(if legacy { "legacy" } else { "default" });
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let path = artifact_dir.join(format!(
        "{}-e{}-d{}.jxl",
        locked.name, locked.effort, locked.distance
    ));
    std::fs::write(&path, &bytes).unwrap();
    let output = std::process::Command::new(jxl_encoder::test_helpers::djxl_path())
        .arg(&path)
        .args(["--disable_output", "--num_threads=1"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "djxl v0.12: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let (bfly, ssim2) = score_jxl(&bytes, &orig_lin, &orig_srgb, w, h);
    let cur_bytes = bytes.len() as u64;
    let cjxl_b = locked.base_cjxl_bytes as f64;
    let cjxl_s = locked.base_cjxl_ssim2;
    let cjxl_bf = locked.base_cjxl_bfly;
    let cjxl_ms = locked.base_cjxl_ms;
    CellResult {
        locked: *locked,
        cur_bytes,
        cur_ssim2: ssim2,
        cur_bfly: bfly,
        cur_ms: ms,
        cur_delta_bytes_pct: (cur_bytes as f64 - cjxl_b) / cjxl_b * 100.0,
        cur_delta_ssim2: ssim2 - cjxl_s,
        cur_delta_bfly_pct: (bfly - cjxl_bf) / cjxl_bf * 100.0,
        cur_delta_ms_pct: (ms - cjxl_ms) / cjxl_ms * 100.0,
    }
}

fn format_cell_diff(r: &CellResult) -> String {
    let l = &r.locked;
    let cell_tag = format!("{} e{} d={}", l.name, l.effort, l.distance);
    format!(
        "  {cell_tag}\n\
         {:<8}lock cur diff   slack\n\
         {:<8}{} {} {:+}\n\
         {:<8}{:.4} {:.4} {:+.4}     ±{}\n\
         {:<8}{:.4} {:.4} {:+.4}\n\
         {:<8}{:+.3}% {:+.3}% {:+.3}pp      ±{}pp\n\
         {:<8}{:+.4} {:+.4} {:+.4}    ±{}\n\
         {:<8}{:+.3}% {:+.3}% {:+.3}pp      ±{}pp\n\
         {:<8}{:+.2}% {:+.2}% {:+.2}pp       ±{}pp",
        "",
        "bytes:",
        l.base_ours_bytes,
        r.cur_bytes,
        (r.cur_bytes as i64) - (l.base_ours_bytes as i64),
        "ssim2:",
        l.base_ours_ssim2,
        r.cur_ssim2,
        r.cur_ssim2 - l.base_ours_ssim2,
        PER_CELL_SSIM2_SLACK,
        "bfly:",
        l.base_ours_bfly,
        r.cur_bfly,
        r.cur_bfly - l.base_ours_bfly,
        "Δbytes:",
        l.base_delta_bytes_pct,
        r.cur_delta_bytes_pct,
        r.cur_delta_bytes_pct - l.base_delta_bytes_pct,
        PER_CELL_BYTES_PCT_SLACK,
        "Δssim2:",
        l.base_delta_ssim2,
        r.cur_delta_ssim2,
        r.cur_delta_ssim2 - l.base_delta_ssim2,
        PER_CELL_SSIM2_SLACK,
        "Δbfly:",
        l.base_delta_bfly_pct,
        r.cur_delta_bfly_pct,
        r.cur_delta_bfly_pct - l.base_delta_bfly_pct,
        PER_CELL_BFLY_PCT_SLACK,
        "Δms:",
        l.base_delta_ms_pct,
        r.cur_delta_ms_pct,
        r.cur_delta_ms_pct - l.base_delta_ms_pct,
        PER_CELL_MS_PCT_SLACK,
    )
}

#[test]
#[ignore = "regression gate; run via --include-ignored when CODEC_CORPUS_DIR is set"]
fn zenjxl_regression_gate_w44_202_baseline() {
    run_policy_gate(false);
    run_policy_gate(true);
}

// Owner directive: correct expectations where libjxl is clearly correct.
// #103 removed preset seed lifts. Only windows95 e7/d3.5 changes its lock:
// the old 1.533821 Butteraugli overshoot is not the d3.5 reference behavior.
// Fresh v0.12: 3.4644; default: 3.3934; legacy: 1.5338. Full persisted probe:
// benchmarks/windows95_reference_baseline_2026-09-08.tsv.
// All old locks remain binding on the explicit legacy policy, and every
// tolerance is unchanged. The default aggregate follows its changed cell.
fn policy_cells(legacy: bool) -> Vec<LockedCell> {
    LOCKED_CELLS
        .iter()
        .copied()
        .map(|mut cell| {
            if !legacy && cell.name == "windows95" && cell.effort == 7 && cell.distance == 3.5 {
                cell.base_ours_bytes = 30803;
                cell.base_ours_ssim2 = 73.7545;
                cell.base_ours_bfly = 3.3934;
                cell.base_delta_bytes_pct =
                    (cell.base_ours_bytes as f64 / cell.base_cjxl_bytes as f64 - 1.0) * 100.0;
                cell.base_delta_ssim2 = cell.base_ours_ssim2 - cell.base_cjxl_ssim2;
                cell.base_delta_bfly_pct =
                    (cell.base_ours_bfly / cell.base_cjxl_bfly - 1.0) * 100.0;
            }
            cell
        })
        .collect()
}

fn run_policy_gate(legacy: bool) {
    let cells = policy_cells(legacy);
    let n = cells.len() as f64;
    let baseline_bytes = cells.iter().map(|c| c.base_delta_bytes_pct).sum::<f64>() / n;
    let baseline_ssim2 = cells.iter().map(|c| c.base_delta_ssim2).sum::<f64>() / n;
    let baseline_bfly = cells.iter().map(|c| c.base_delta_bfly_pct).sum::<f64>() / n;
    eprintln!(
        "Policy: {}",
        if legacy {
            "explicit legacy"
        } else {
            "Zenjxl, #103 correction at b7458106 (2026-09-08)"
        }
    );
    eprintln!(
        "Zenjxl regression gate — baseline {} (commit {}…), {} cells\n",
        BASELINE_DATE,
        &BASELINE_COMMIT_SHA[..8],
        LOCKED_CELLS.len()
    );

    let mut results: Vec<CellResult> = Vec::with_capacity(LOCKED_CELLS.len());
    let mut per_cell_failures: Vec<(LockedCell, Vec<String>)> = Vec::new();

    let total_start = Instant::now();
    for cell in &cells {
        let r = run_cell(cell, legacy);
        let mut failures: Vec<String> = Vec::new();

        let bytes_drift = r.cur_delta_bytes_pct - cell.base_delta_bytes_pct;
        if bytes_drift > PER_CELL_BYTES_PCT_SLACK {
            failures.push(format!(
                "delta_bytes_pct drifted +{:.3}pp (slack +{:.3}pp)",
                bytes_drift, PER_CELL_BYTES_PCT_SLACK
            ));
        }

        let ssim2_drift = r.cur_ssim2 - cell.base_ours_ssim2;
        if ssim2_drift < -PER_CELL_SSIM2_SLACK {
            failures.push(format!(
                "ours_ssim2 dropped {:+.4} (slack -{:.3})",
                ssim2_drift, PER_CELL_SSIM2_SLACK
            ));
        }

        let bfly_drift = r.cur_delta_bfly_pct - cell.base_delta_bfly_pct;
        if bfly_drift > PER_CELL_BFLY_PCT_SLACK {
            failures.push(format!(
                "delta_bfly_pct drifted +{:.3}pp (slack +{:.3}pp)",
                bfly_drift, PER_CELL_BFLY_PCT_SLACK
            ));
        }

        let ms_drift = r.cur_delta_ms_pct - cell.base_delta_ms_pct;
        if ms_drift > PER_CELL_MS_PCT_SLACK {
            failures.push(format!(
                "delta_ms_pct drifted +{:.3}pp (slack +{:.3}pp)",
                ms_drift, PER_CELL_MS_PCT_SLACK
            ));
        }

        eprintln!("{}", format_cell_diff(&r));
        if !failures.is_empty() {
            eprintln!("    !! FAILURES: {}", failures.join("; "));
            per_cell_failures.push((*cell, failures));
        }
        eprintln!();
        results.push(r);
    }

    let total_secs = total_start.elapsed().as_secs_f64();
    eprintln!("Total cell runtime: {:.1}s\n", total_secs);

    // Aggregate stats
    let n = results.len() as f64;
    let mean_bytes_pct: f64 = results.iter().map(|r| r.cur_delta_bytes_pct).sum::<f64>() / n;
    let mean_ssim2: f64 = results.iter().map(|r| r.cur_delta_ssim2).sum::<f64>() / n;
    let mean_bfly_pct: f64 = results.iter().map(|r| r.cur_delta_bfly_pct).sum::<f64>() / n;
    let mean_ms_pct: f64 = results.iter().map(|r| r.cur_delta_ms_pct).sum::<f64>() / n;

    eprintln!(
        "Aggregate over {} cells:\n  delta_bytes_pct: locked={:+.3}, current={:+.3}, drift={:+.3}pp (slack +{}pp)\n  delta_ssim2:     locked={:+.4}, current={:+.4}, drift={:+.4} (slack -{})\n  delta_bfly_pct:  locked={:+.3}, current={:+.3}, drift={:+.3}pp (no aggregate gate)\n  delta_ms_pct:    locked={:+.2}, current={:+.2}, drift={:+.2}pp (slack +{}pp)\n",
        results.len(),
        baseline_bytes,
        mean_bytes_pct,
        mean_bytes_pct - baseline_bytes,
        AGG_BYTES_PCT_SLACK,
        baseline_ssim2,
        mean_ssim2,
        mean_ssim2 - baseline_ssim2,
        AGG_SSIM2_SLACK,
        baseline_bfly,
        mean_bfly_pct,
        mean_bfly_pct - baseline_bfly,
        BASELINE_MEAN_MS_PCT,
        mean_ms_pct,
        mean_ms_pct - BASELINE_MEAN_MS_PCT,
        AGG_MS_PCT_SLACK,
    );

    // Aggregate gates
    let mut agg_failures: Vec<String> = Vec::new();
    if mean_bytes_pct - baseline_bytes > AGG_BYTES_PCT_SLACK {
        agg_failures.push(format!(
            "mean delta_bytes_pct drifted +{:.3}pp (slack +{:.1}pp)",
            mean_bytes_pct - baseline_bytes,
            AGG_BYTES_PCT_SLACK
        ));
    }
    if mean_ssim2 - baseline_ssim2 < -AGG_SSIM2_SLACK {
        agg_failures.push(format!(
            "mean delta_ssim2 dropped {:+.4} (slack -{:.3})",
            mean_ssim2 - baseline_ssim2,
            AGG_SSIM2_SLACK
        ));
    }
    if mean_ms_pct - BASELINE_MEAN_MS_PCT > AGG_MS_PCT_SLACK {
        agg_failures.push(format!(
            "mean delta_ms_pct drifted +{:.3}pp (slack +{:.1}pp)",
            mean_ms_pct - BASELINE_MEAN_MS_PCT,
            AGG_MS_PCT_SLACK
        ));
    }

    if !per_cell_failures.is_empty() || !agg_failures.is_empty() {
        eprintln!("=== ZENJXL REGRESSION GATE FAILED ===");
        for (cell, fails) in &per_cell_failures {
            eprintln!(
                "  cell {} e{} d={}: {}",
                cell.name,
                cell.effort,
                cell.distance,
                fails.join("; ")
            );
        }
        for fail in &agg_failures {
            eprintln!("  AGG: {}", fail);
        }
        panic!(
            "Zenjxl regression gate failed: {} per-cell + {} aggregate violations.\n\
             Locked baseline: {} (commit {}…).\n\
             If the regression is INTENTIONAL, update LOCKED_CELLS + BASELINE_* constants \
             AND bump BASELINE_COMMIT_SHA/BASELINE_DATE. See module doc for rebaseline steps.",
            per_cell_failures.len(),
            agg_failures.len(),
            BASELINE_DATE,
            &BASELINE_COMMIT_SHA[..8],
        );
    }

    eprintln!("=== ZENJXL REGRESSION GATE PASSED ({:.1}s) ===", total_secs);
}

// ── Sanity test: locked aggregate constants stay in sync with LOCKED_CELLS ─

/// Recomputes the BASELINE_MEAN_* constants from LOCKED_CELLS and asserts
/// they match. This is the test that catches "someone added a cell but
/// forgot to update the aggregate" — runs cheaply with `cargo test`
/// (no encode/decode work).
#[test]
fn locked_aggregate_constants_match_cells() {
    let n = LOCKED_CELLS.len() as f64;
    let mean_bytes_pct: f64 = LOCKED_CELLS
        .iter()
        .map(|c| c.base_delta_bytes_pct)
        .sum::<f64>()
        / n;
    let mean_ssim2: f64 = LOCKED_CELLS.iter().map(|c| c.base_delta_ssim2).sum::<f64>() / n;
    let mean_bfly_pct: f64 = LOCKED_CELLS
        .iter()
        .map(|c| c.base_delta_bfly_pct)
        .sum::<f64>()
        / n;
    let mean_ms_pct: f64 = LOCKED_CELLS
        .iter()
        .map(|c| c.base_delta_ms_pct)
        .sum::<f64>()
        / n;

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() < eps
    }

    assert!(
        approx_eq(mean_bytes_pct, BASELINE_MEAN_BYTES_PCT, 0.01),
        "BASELINE_MEAN_BYTES_PCT={:.3} but LOCKED_CELLS mean is {:.3}",
        BASELINE_MEAN_BYTES_PCT,
        mean_bytes_pct
    );
    assert!(
        approx_eq(mean_ssim2, BASELINE_MEAN_DELTA_SSIM2, 0.001),
        "BASELINE_MEAN_DELTA_SSIM2={:.4} but LOCKED_CELLS mean is {:.4}",
        BASELINE_MEAN_DELTA_SSIM2,
        mean_ssim2
    );
    assert!(
        approx_eq(mean_bfly_pct, BASELINE_MEAN_DELTA_BFLY_PCT, 0.01),
        "BASELINE_MEAN_DELTA_BFLY_PCT={:.3} but LOCKED_CELLS mean is {:.3}",
        BASELINE_MEAN_DELTA_BFLY_PCT,
        mean_bfly_pct
    );
    assert!(
        approx_eq(mean_ms_pct, BASELINE_MEAN_MS_PCT, 0.01),
        "BASELINE_MEAN_MS_PCT={:.3} but LOCKED_CELLS mean is {:.3}",
        BASELINE_MEAN_MS_PCT,
        mean_ms_pct
    );
}
