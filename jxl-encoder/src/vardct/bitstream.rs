// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Bitstream writing: file/frame headers, DC/AC group encoding, two-pass orchestrator.

use super::ac_context::BlockCtxMap;
use super::ac_group::{
    collect_ac_coefficients_into, predict_from_top_and_left, tokenize_ac_coefficients,
};
use super::ac_strategy::AcStrategyMap;
#[cfg(feature = "adaptive-rdo")]
use super::adaptive_rdo::study_arm;
use super::chroma_from_luma::CflMap;
use super::common::*;
use super::dc_coding::collect_ac_metadata_tokens_region;
use super::encoder::{BuiltEntropyCode, FrameBytes, VarDctEncoder};
use super::frame::{DistanceParams, write_quant_scales, write_toc};
use super::noise::{NoiseParams, write_noise_params};
#[cfg(all(
    feature = "std",
    feature = "ssim2-loop",
    feature = "__internal_recon_hook"
))]
use super::transform::DcLevels;
use crate::api::ProgressiveMode;
use crate::bit_writer::BitWriter;
#[cfg(feature = "debug-tokens")]
use crate::debug_log;

use crate::entropy_coding::token::Token;
use crate::error::Result;
use crate::headers::color_encoding::{ColorEncoding, ColorSpace, RenderingIntent};
use crate::headers::extra_channels::ExtraChannelInfo;
use crate::headers::file_header::{BitDepth, FileHeader, ImageMetadata};
use crate::headers::frame_header::{BlendMode, FrameHeader, FrameOptions};

// The final decision inputs shared by encoder-side reconstruction and the
// two-pass writer. Borrowing keeps the original coefficient allocations
// and couples the block layout, quantizers and filter inputs at the call site.
pub(super) struct PreparedVarDctFrame<'a> {
    pub width: usize,
    pub height: usize,
    pub xsize_blocks: usize,
    pub ysize_blocks: usize,
    pub xsize_groups: usize,
    pub ysize_groups: usize,
    pub xsize_dc_groups: usize,
    pub num_groups: usize,
    pub num_dc_groups: usize,
    pub params: &'a DistanceParams,
    pub quant_dc: &'a [Vec<Vec<i32>>; 3],
    pub quant_ac: &'a [Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    pub nzeros: &'a [Vec<Vec<u8>>; 3],
    pub raw_nzeros: &'a [Vec<Vec<u16>>; 3],
    pub quant_field: &'a [u8],
    pub cfl_map: &'a CflMap,
    pub ac_strategy: &'a AcStrategyMap,
    pub noise_params: &'a Option<NoiseParams>,
    pub sharpness_map: Option<&'a [u8]>,
    /// Packed linear RGB reference at the frame's visible dimensions.
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    pub linear_rgb: Option<&'a [[f32; 3]]>,
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    pub dc_pipeline: Option<super::dc_pipeline::Trial>,
    #[cfg(feature = "adaptive-rdo-polish")]
    pub dc_polish_source: Option<super::mode2_loop::dc_spatial::source::Input<'a>>,
}

/// Decoder-visible LF state. The caller already owns the input levels, so
/// only a writer-side replacement needs to be transferred.
#[derive(Default)]
pub(super) struct WrittenDc {
    pub weights: Option<[f32; 3]>,
    #[cfg(all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    ))]
    pub levels: Option<DcLevels>,
}

// Private fixed-coefficient trial. At Reference E8, ordinary AC tokens
// normally use one fixed HybridUint config. The existing kFast chooser can
// reprice those same tokens without changing their values or contexts.
#[cfg(feature = "__external_metric")]
fn photo_ac_uint_trial(
    profile: &crate::effort::EffortProfile,
    num_passes: usize,
    has_lz77: bool,
    arm: Option<&std::ffi::OsStr>,
) -> bool {
    arm == Some(std::ffi::OsStr::new("ac-uint-fast-v1"))
        && profile.effort == 8
        && profile.decoding_speed_tier == 0
        && !profile.entropy_codes_libjxl_parity
        && !profile.enhanced_clustering_vardct
        && !profile.optimize_uint_configs_vardct
        && num_passes == 1
        && !has_lz77
}

/// Minimum effort at which the DC stream's Variable-predictor tree learner
/// is trial-built and compared against the predefined `kWPFixedDC` BSP tree
/// (W44-57 per-stream override). Below this effort, the encoder skips the
/// Variable trial entirely and emits `kWPFixedDC` directly — matching libjxl's
/// `enc_modular.cc:1591-1597` dispatch where `tree_kind = kLearn` is gated on
/// `speed_tier < kSquirrel` (≡ `effort >= 8`).
///
/// History (W44-171, 2026-05-21): the prior threshold was `effort >= 4`, set
/// in W44-54 (`d53519d4`) based on a misread of `enc_modular.cc:1166` — that
/// line dispatches on whatever `tree_kind` was already set, and the DC
/// stream's `tree_kind` is only set to `kLearn` at lines 1591-1597 under
/// `speed_tier < kSquirrel`. The misgate ran the (expensive)
/// `learn_dc_tree_variable_with_set` pass at every effort 4-7, costing 78 % of CPU on
/// 5+ MP screenshots at e5 d=1.0 (`imac_dark`: 65× cjxl wall ratio in the
/// W44-170 sweep). Restoring the libjxl-parity gate at `effort >= 8`
/// recovers ~3-4× wall-time on the W44-170 perf-wedge cluster while losing
/// ~0.4 % average bytes at e5-e7 (per the W44-54-era sweep TSV).
///
/// Callers wanting Variable-mode DC tree at lower effort can opt in via
/// `EncoderStrategy::Aggressive` — see future W44-172+ if a sweep-driven
/// content discriminator surfaces cells where Variable continues to win.
///
/// **Bench-only escape hatch**: setting the
/// `JXL_W44_171_FORCE_TRIAL_ALL_EFFORTS` environment variable forces the
/// trial-and-pick path to fire at every effort >= 4 (the pre-W44-171
/// behaviour). Used by `examples/w44_171_dc_tree_gate_perf_ab.rs` to
/// reproduce the BEFORE state for like-for-like A/B measurement.
/// Production behaviour with the env unset is the libjxl-parity gate.
pub(crate) const DC_TREE_VARIABLE_TRIAL_MIN_EFFORT: u8 = 8;

/// W44-172 (2026-05-21): minimum effort to use the all-14 `Predictor::Variable`
/// DC tree learner. At effort 8 (= libjxl `speed_tier == kKitten`) libjxl
/// uses `Predictor::Best` — `enc_modular.cc:1593-1594`:
///   `(cparams_.speed_tier < SpeedTier::kKitten ? Predictor::Variable : Predictor::Best)`
/// `Predictor::Best` evaluates only `{Weighted, Gradient}` (`enc_ma.cc:549`),
/// 7× less work per candidate split than `Predictor::Variable`. At effort >= 9
/// (= libjxl `speed_tier <= kTortoise`) the full 14-predictor Variable mode
/// fires to recover the W44-56 photo wins.
///
/// W44-171 hit the wedge from "we run kLearn at all" — that's now correctly
/// gated at `DC_TREE_VARIABLE_TRIAL_MIN_EFFORT = 8` and matches libjxl. W44-172
/// hits the residual wedge from "when we do run kLearn at e8, we run the
/// expensive Variable trial instead of the cheap Best trial".
///
/// Production source: dispatch picks `PredictorSet::Best` at effort 8,
/// `PredictorSet::Variable` at effort >= 9, both via
/// `learn_dc_tree_variable_with_set`.
pub(crate) const DC_TREE_VARIABLE_PREDICTOR_FULL_MIN_EFFORT: u8 = 9;

/// Internal coefficient split strategy for [`ProgressivePassConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassSplitKind {
    /// Right-shift precision split (`ProgressiveMode::QuantizedAcFullAc` / `Quantized3Pass`).
    PrecisionShifts,
    /// True 3-pass ISO/IEC 18181-1 frequency-band split:
    /// Pass 0 = 2x2-equiv VLF (`ds=4`), Pass 1 = 4x4-equiv LF (`ds=2`), Pass 2 = HF (`ds=1`).
    Spectral3,
    /// Spatially-disjoint 3-pass Spectral + Salient-vs-Background split:
    /// Pass 0 = global 4x4-equiv VLF+LF (`ds=2`), Pass 1 = salient HF, Pass 2 = background HF.
    SalienceSpectral3,
}

/// Progressive pass configuration computed from `ProgressiveMode`.
#[derive(Clone, Debug)]
pub(super) struct ProgressivePassConfig {
    /// Number of passes (1 for Single mode).
    pub(super) num_passes: u32,
    /// Shift per pass (num_passes - 1 elements). Last pass has implicit shift=0.
    /// The encoder right-shifts coefficients by this amount before encoding;
    /// the decoder left-shifts before accumulating.
    shifts: Vec<u32>,
    /// Number of downsampling brackets.
    num_ds: u32,
    /// Downsample factors per bracket (1, 2, 4, or 8).
    ds_downsample: Vec<u32>,
    /// Last pass index per bracket.
    ds_last_pass: Vec<u32>,
    /// Coefficient splitting rule across passes.
    split_kind: PassSplitKind,
}

impl ProgressivePassConfig {
    pub(super) fn from_mode(mode: ProgressiveMode) -> Self {
        match mode {
            ProgressiveMode::Single => Self {
                num_passes: 1,
                shifts: Vec::new(),
                num_ds: 0,
                ds_downsample: Vec::new(),
                ds_last_pass: Vec::new(),
                split_kind: PassSplitKind::PrecisionShifts,
            },
            ProgressiveMode::Spectral => Self::spectral_3(),
            ProgressiveMode::SalienceSpectral => Self::salience_spectral_3(),
            ProgressiveMode::QuantizedAcFullAc => Self {
                // 2-pass: coarse (shift=1) → refinement (shift=0)
                num_passes: 2,
                shifts: vec![1],
                num_ds: 1,
                ds_downsample: vec![2],
                ds_last_pass: vec![0],
                split_kind: PassSplitKind::PrecisionShifts,
            },
            ProgressiveMode::Quantized3Pass => Self {
                // 3-pass: very coarse (shift=2) → medium (shift=0) → final (shift=0)
                // Existing precision-split preset. Native v0.12's CLI
                // progressive preset instead splits coefficient frequencies
                // with downsampling brackets 4/2; do not claim preset parity.
                num_passes: 3,
                shifts: vec![2, 0],
                num_ds: 2,
                ds_downsample: vec![8, 4],
                ds_last_pass: vec![0, 1],
                split_kind: PassSplitKind::PrecisionShifts,
            },
        }
    }

    pub(super) fn spectral_3() -> Self {
        Self {
            num_passes: 3,
            shifts: vec![0, 0],
            num_ds: 2,
            ds_downsample: vec![4, 2],
            ds_last_pass: vec![0, 1],
            split_kind: PassSplitKind::Spectral3,
        }
    }

    pub(super) fn salience_spectral_3() -> Self {
        Self {
            num_passes: 3,
            shifts: vec![0, 0],
            num_ds: 1,
            ds_downsample: vec![2],
            ds_last_pass: vec![0],
            split_kind: PassSplitKind::SalienceSpectral3,
        }
    }

    fn is_progressive(&self) -> bool {
        self.num_passes > 1
    }

    fn shift_for_pass(&self, pass: usize) -> u32 {
        if pass < self.shifts.len() {
            self.shifts[pass]
        } else {
            0
        }
    }

    /// Modular channel shifts carried by this pass (upper bound exclusive).
    /// The final downsample-one bracket is implicit in the frame header.
    fn modular_shift_range(&self, pass: usize) -> core::ops::Range<u32> {
        debug_assert!(pass < self.num_passes as usize);
        let mut minimum = 3;
        let mut maximum = 3;
        for current in 0..=pass {
            maximum = minimum;
            for (&downsample, &last_pass) in self.ds_downsample.iter().zip(&self.ds_last_pass) {
                if current == last_pass as usize {
                    minimum = downsample.ilog2();
                }
            }
            if current + 1 == self.num_passes as usize {
                minimum = 0;
            }
        }
        minimum..maximum
    }
}

/// Right-shift with symmetric nearest rounding (the existing precision policy).
/// Native v0.12's progressive splitter truncates toward zero; this helper does
/// not establish per-pass byte parity with that splitter.
/// The encoder right-shifts before encoding; the decoder left-shifts on decode.
fn shift_right_round(v: i32, shift: u32) -> i32 {
    if shift == 0 {
        return v;
    }
    let s = 1i32 << shift;
    if v >= 0 {
        (v + (s >> 1)) >> shift
    } else {
        -((-v + (s >> 1)) >> shift)
    }
}

/// Split a quantized normalized coefficient block into per-pass blocks.
///
/// Normalized block geometry: `(cx, cy) = (covered_x.max(covered_y), covered_x.min(covered_y))`,
/// `stride = cx * 8`, `height = cy * 8`, with LLF rectangle `[0..cx) × [0..cy)`.
///
/// For all split modes, `sum_p (per_pass[p][i] << shift[p]) == coefficients[i]`
/// holds for every AC coefficient position `(x, y)` outside LLF.
fn split_coefficients_into_passes(
    coefficients: &[i32],
    cx: usize,
    cy: usize,
    is_salient: bool,
    pass_config: &ProgressivePassConfig,
) -> Vec<Vec<i32>> {
    let num_passes = pass_config.num_passes as usize;
    let size = coefficients.len();

    match pass_config.split_kind {
        PassSplitKind::PrecisionShifts => {
            let mut per_pass: Vec<Vec<i32>> = Vec::with_capacity(num_passes);
            let mut residual: Vec<i32> = coefficients.to_vec();

            for pass in 0..num_passes {
                let shift = pass_config.shift_for_pass(pass);
                let mut pass_coeffs = vec![0i32; size];

                for (i, r) in residual.iter_mut().enumerate() {
                    let encoded = shift_right_round(*r, shift);
                    pass_coeffs[i] = encoded;
                    let decoded = encoded << shift;
                    *r -= decoded;
                }

                per_pass.push(pass_coeffs);
            }

            per_pass
        }
        PassSplitKind::Spectral3 => {
            debug_assert_eq!(num_passes, 3);
            let stride = cx * BLOCK_DIM;
            let height = cy * BLOCK_DIM;
            debug_assert_eq!(stride * height, size);
            let vlf_x = 2 * cx;
            let vlf_y = 2 * cy;
            let lf_x = 4 * cx;
            let lf_y = 4 * cy;
            let mut per_pass = vec![vec![0i32; size]; 3];
            for y in 0..height {
                let row = y * stride;
                for x in 0..stride {
                    if x < cx && y < cy {
                        continue;
                    }
                    let v = coefficients[row + x];
                    if v == 0 {
                        continue;
                    }
                    let pass = if x < vlf_x && y < vlf_y {
                        0
                    } else if x < lf_x && y < lf_y {
                        1
                    } else {
                        2
                    };
                    per_pass[pass][row + x] = v;
                }
            }
            per_pass
        }
        PassSplitKind::SalienceSpectral3 => {
            debug_assert_eq!(num_passes, 3);
            let stride = cx * BLOCK_DIM;
            let height = cy * BLOCK_DIM;
            debug_assert_eq!(stride * height, size);
            let lf_x = 4 * cx;
            let lf_y = 4 * cy;
            let hf_pass = if is_salient { 1 } else { 2 };
            let mut per_pass = vec![vec![0i32; size]; 3];
            for y in 0..height {
                let row = y * stride;
                for x in 0..stride {
                    if x < cx && y < cy {
                        continue;
                    }
                    let v = coefficients[row + x];
                    if v == 0 {
                        continue;
                    }
                    let pass = if x < lf_x && y < lf_y { 0 } else { hf_pass };
                    per_pass[pass][row + x] = v;
                }
            }
            per_pass
        }
    }
}

impl VarDctEncoder {
    /// Resolve the active [`ProgressivePassConfig`] from `self.progressive`
    /// and optional `self.salience_progressive`:
    /// - `SalienceSpectral` (or `Single` promoted by `split_hf_passes() == true`)
    ///   selects `SalienceSpectral3` (`ds = [2]`, `shifts = [0, 0]`) when a
    ///   disjoint salient/background mask was built, falling back to `Spectral3`
    ///   (`ds = [4, 2]`, `shifts = [0, 0]`) on flat/uniform or mapless inputs.
    /// - Any other [`ProgressiveMode`] uses its own pass schedule directly,
    ///   while `SalienceProgressiveConfig::toc_only()` orders TOC groups within
    ///   every pass.
    pub(super) fn resolved_pass_config(&self) -> ProgressivePassConfig {
        let effective_mode = if self.progressive == ProgressiveMode::Single
            && self
                .salience_progressive
                .is_some_and(|c| c.split_hf_passes())
        {
            ProgressiveMode::SalienceSpectral
        } else {
            self.progressive
        };
        match effective_mode {
            ProgressiveMode::SalienceSpectral => {
                if self
                    .salience_prog_plan
                    .as_ref()
                    .is_some_and(|p| p.has_disjoint_split)
                {
                    ProgressivePassConfig::salience_spectral_3()
                } else {
                    ProgressivePassConfig::spectral_3()
                }
            }
            other => ProgressivePassConfig::from_mode(other),
        }
    }

    /// Returns `true` when the resolved pass schedule emits more than one AC pass.
    pub(crate) fn has_progressive_ac(&self) -> bool {
        self.resolved_pass_config().num_passes > 1
    }
}

// ── Extracted per-group functions for parallel dispatch ──

/// Tokenize a single DC group (LfFrame mode: AC metadata only, no DC tokens).
#[allow(clippy::too_many_arguments)]
fn tokenize_dc_group_lf_frame(
    dc_group_idx: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    xsize_dc_groups: usize,
    quant_field: &[u8],
    cfl_map: &CflMap,
    ac_strategy: &AcStrategyMap,
    sharpness_map: Option<&[u8]>,
    ac_meta_ctx_map: &[u32],
    ac_meta_kind: super::dc_tree_learn::AcMetaTreeKind,
) -> crate::error::Result<(Vec<Token>, Vec<Token>)> {
    let dc_gx = dc_group_idx % xsize_dc_groups;
    let dc_gy = dc_group_idx / xsize_dc_groups;
    let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
    let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
    let end_bx = (start_bx + DC_GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
    let end_by = (start_by + DC_GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
    let region_xsize = end_bx - start_bx;
    let region_ysize = end_by - start_by;

    let dc_tokens = Vec::new(); // no DC tokens in LfFrame mode

    let md_tokens = collect_ac_metadata_tokens_region(
        region_xsize,
        region_ysize,
        quant_field,
        xsize_blocks,
        start_bx,
        start_by,
        cfl_map,
        ac_strategy,
        sharpness_map,
        ac_meta_kind,
    );
    let md_tokens: Vec<Token> = md_tokens
        .into_iter()
        .map(|mut t| {
            debug_assert_ne!(ac_meta_ctx_map[t.context() as usize], u32::MAX);
            t.set_context(ac_meta_ctx_map[t.context() as usize]);
            t
        })
        .collect();

    Ok((dc_tokens, md_tokens))
}

/// Tokenize a single DC group (WP DC mode: both DC and AC metadata tokens).
#[allow(clippy::too_many_arguments)]
fn tokenize_dc_group_wp(
    dc_group_idx: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    xsize_dc_groups: usize,
    quant_dc: &[Vec<Vec<i32>>; 3],
    quant_field: &[u8],
    cfl_map: &CflMap,
    ac_strategy: &AcStrategyMap,
    sharpness_map: Option<&[u8]>,
    wp_dc_tree: &super::dc_tree_learn::DcTree,
    dc_ctx_remap: &[u32],
    ac_meta_ctx_map: &[u32],
    ac_meta_kind: super::dc_tree_learn::AcMetaTreeKind,
    budget: Option<&alloc::sync::Arc<crate::budget::MemoryBudget>>,
) -> crate::error::Result<(Vec<Token>, Vec<Token>)> {
    let dc_gx = dc_group_idx % xsize_dc_groups;
    let dc_gy = dc_group_idx / xsize_dc_groups;
    let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
    let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
    let end_bx = (start_bx + DC_GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
    let end_by = (start_by + DC_GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
    let region_xsize = end_bx - start_bx;
    let region_ysize = end_by - start_by;

    // Collect DC tokens using Weighted Predictor + kWPFixedDC tree.
    // Route through the budget-aware variant so the region-driven token buffer
    // honors the runtime fallible-alloc policy; byte-identical when infallible.
    let dc_tokens = super::dc_coding::collect_dc_tokens_wp_with_budget(
        quant_dc, wp_dc_tree, start_bx, start_by, end_bx, end_by, budget,
    )?;
    let md_tokens = collect_ac_metadata_tokens_region(
        region_xsize,
        region_ysize,
        quant_field,
        xsize_blocks,
        start_bx,
        start_by,
        cfl_map,
        ac_strategy,
        sharpness_map,
        ac_meta_kind,
    );
    // Remap DC token contexts to match BFS ordering of merged tree.
    let dc_tokens: Vec<Token> = dc_tokens
        .into_iter()
        .map(|mut t| {
            t.set_context(dc_ctx_remap[t.context() as usize]);
            t
        })
        .collect();

    let md_tokens: Vec<Token> = md_tokens
        .into_iter()
        .map(|mut t| {
            debug_assert_ne!(ac_meta_ctx_map[t.context() as usize], u32::MAX);
            t.set_context(ac_meta_ctx_map[t.context() as usize]);
            t
        })
        .collect();

    Ok((dc_tokens, md_tokens))
}

/// Tokenize a single DC group (LearnTree DC mode: both DC and AC metadata tokens).
///
/// Mirrors `tokenize_dc_group_wp` but uses a data-adaptive context tree
/// produced by [`super::dc_tree_learn::learn_dc_tree_variable_with_set`]
/// (Variable-mode: each leaf carries its own concrete predictor `0..13`).
/// Active when the trial-and-pick DC-tree path fires — effort >=
/// [`DC_TREE_VARIABLE_TRIAL_MIN_EFFORT`] (the W44-171 libjxl-parity gate).
/// The tokenizer reads each leaf's chosen predictor and runs the WP state
/// in parallel so property 15 (`wp_max_error`) stays consistent with the
/// decoder (see the Stage 7c note in the body).
#[allow(clippy::too_many_arguments)]
fn tokenize_dc_group_learned(
    dc_group_idx: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    xsize_dc_groups: usize,
    quant_dc: &[Vec<Vec<i32>>; 3],
    quant_field: &[u8],
    cfl_map: &CflMap,
    ac_strategy: &AcStrategyMap,
    sharpness_map: Option<&[u8]>,
    learned_dc_tree: &super::dc_tree_learn::DcTree,
    dc_ctx_remap: &[u32],
    ac_meta_ctx_map: &[u32],
    ac_meta_kind: super::dc_tree_learn::AcMetaTreeKind,
    budget: Option<&alloc::sync::Arc<crate::budget::MemoryBudget>>,
) -> crate::error::Result<(Vec<Token>, Vec<Token>)> {
    let dc_gx = dc_group_idx % xsize_dc_groups;
    let dc_gy = dc_group_idx / xsize_dc_groups;
    let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
    let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
    let end_bx = (start_bx + DC_GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
    let end_by = (start_by + DC_GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
    let region_xsize = end_bx - start_bx;
    let region_ysize = end_by - start_by;

    // Stage 7c (W44-56): use Variable-mode tokenizer that reads each leaf's
    // chosen predictor from the learned tree and runs WP state in parallel
    // (always, for property 15 + decoder-state consistency). Per-leaf
    // predictor is what libjxl `Predictor::Variable` produces after
    // `FindBestSplit` (`enc_ma.cc:1044` asserts `tree[cur].predictor <
    // Predictor::Best` — i.e. concrete simple predictor 0..13).
    let dc_tokens = super::dc_tree_learn::collect_dc_tokens_with_tree_variable(
        quant_dc,
        learned_dc_tree,
        start_bx,
        start_by,
        end_bx,
        end_by,
        budget,
    )?;
    let md_tokens = collect_ac_metadata_tokens_region(
        region_xsize,
        region_ysize,
        quant_field,
        xsize_blocks,
        start_bx,
        start_by,
        cfl_map,
        ac_strategy,
        sharpness_map,
        ac_meta_kind,
    );
    // Remap DC token contexts to match BFS ordering of merged tree.
    let dc_tokens: Vec<Token> = dc_tokens
        .into_iter()
        .map(|mut t| {
            t.set_context(dc_ctx_remap[t.context() as usize]);
            t
        })
        .collect();

    let md_tokens: Vec<Token> = md_tokens
        .into_iter()
        .map(|mut t| {
            debug_assert_ne!(ac_meta_ctx_map[t.context() as usize], u32::MAX);
            t.set_context(ac_meta_ctx_map[t.context() as usize]);
            t
        })
        .collect();

    Ok((dc_tokens, md_tokens))
}

/// Build the libjxl `AddVarDCTDC` stream image for one DC group
/// (`enc_modular.cc:1608-1738`, Is444 + `nl_dc=false` path): three
/// channels in stream order `[Y, X, B]` — i.e. `quant_dc` components
/// `[1, 0, 2]` — restricted to the group's block rect.
///
/// Tree learning and final-tree rounding use the same group samples
/// and channel order as the DC token writer.
pub(super) fn build_vardct_dc_stream_image(
    quant_dc: &[Vec<Vec<i32>>; 3],
    dc_group_idx: usize,
    xsize_dc_groups: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
) -> Result<crate::modular::channel::ModularImage> {
    let dc_gx = dc_group_idx % xsize_dc_groups;
    let dc_gy = dc_group_idx / xsize_dc_groups;
    let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
    let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
    let end_bx = (start_bx + DC_GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
    let end_by = (start_by + DC_GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
    let w = end_bx - start_bx;
    let h = end_by - start_by;

    // Stream channel order is `channel[c < 2 ? c ^ 1 : c]` for
    // c in {1, 0, 2}: ch0 = Y (quant_dc[1]), ch1 = X (quant_dc[0]),
    // ch2 = B (quant_dc[2]).
    let mut channels = Vec::with_capacity(3);
    for &c in &[1usize, 0, 2] {
        let plane = &quant_dc[c];
        let mut data = Vec::with_capacity(w * h);
        for row in plane.iter().take(end_by).skip(start_by) {
            data.extend_from_slice(&row[start_bx..end_bx]);
        }
        channels.push(crate::modular::channel::Channel::from_vec(data, w, h)?);
    }
    Ok(crate::modular::channel::ModularImage {
        channels,
        bit_depth: 8,
        is_grayscale: false,
        has_alpha: false,
    })
}

/// Build the libjxl `AddACMetadata` stream image for one DC group
/// (`enc_modular.cc:1740-1816`, non-transcode path): four channels —
///   ch0: YtoX CfL map at 8×8-block tiles (w = ceil(rw/8), h = ceil(rh/8))
///   ch1: YtoB CfL map, same dims
///   ch2: ACS + QF interleaved channel — `num_first_blocks × 2`,
///        row 0 = raw strategy at first blocks (raster order),
///        row 1 = quant_field − 1 at first blocks
///   ch3: EPF sharpness at full block res (rw × rh)
pub(super) fn build_ac_metadata_stream_image(
    dc_group_idx: usize,
    xsize_dc_groups: usize,
    (xsize_blocks, ysize_blocks): (usize, usize),
    quant_field: &[u8],
    cfl_map: &CflMap,
    ac_strategy: &AcStrategyMap,
    sharpness_map: Option<&[u8]>,
) -> Result<crate::modular::channel::ModularImage> {
    const COLOR_TILE_DIM_IN_BLOCKS: usize = 8;
    let dc_gx = dc_group_idx % xsize_dc_groups;
    let dc_gy = dc_group_idx / xsize_dc_groups;
    let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
    let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
    let end_bx = (start_bx + DC_GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
    let end_by = (start_by + DC_GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
    let rw = end_bx - start_bx;
    let rh = end_by - start_by;

    // `Rect cr(r.x0() >> 3, r.y0() >> 3, (r.xsize + 7) >> 3, (r.ysize + 7) >> 3)`
    let cfl_w = rw.div_ceil(COLOR_TILE_DIM_IN_BLOCKS);
    let cfl_h = rh.div_ceil(COLOR_TILE_DIM_IN_BLOCKS);
    let tile_x0 = start_bx / COLOR_TILE_DIM_IN_BLOCKS;
    let tile_y0 = start_by / COLOR_TILE_DIM_IN_BLOCKS;

    let mut ch0 = Vec::with_capacity(cfl_w * cfl_h);
    let mut ch1 = Vec::with_capacity(cfl_w * cfl_h);
    for ty in 0..cfl_h {
        for tx in 0..cfl_w {
            ch0.push(cfl_map.ytox_at(tile_x0 + tx, tile_y0 + ty) as i32);
            ch1.push(cfl_map.ytob_at(tile_x0 + tx, tile_y0 + ty) as i32);
        }
    }

    // ch2: first-block ACS (row 0) and QF-1 (row 1), packed to `num`.
    let mut acs_row = Vec::new();
    let mut qf_row = Vec::new();
    for by in start_by..end_by {
        for bx in start_bx..end_bx {
            if !ac_strategy.is_first(bx, by) {
                continue;
            }
            // `out_acs[num] = row_acs[x].RawStrategy()` — the spec-order
            // strategy code (`strategy_code`, not our internal order).
            acs_row.push(ac_strategy.strategy_code(bx, by) as i32);
            qf_row.push(quant_field[by * xsize_blocks + bx] as i32 - 1);
        }
    }
    let num = acs_row.len();
    let mut ch2 = Vec::with_capacity(num * 2);
    ch2.extend_from_slice(&acs_row);
    ch2.extend_from_slice(&qf_row);

    let mut ch3 = Vec::with_capacity(rw * rh);
    for by in start_by..end_by {
        for bx in start_bx..end_bx {
            let sharp = match sharpness_map {
                Some(sm) => sm[by * xsize_blocks + bx] as i32,
                None => 4, // libjxl default EPF sharpness
            };
            ch3.push(sharp);
        }
    }

    Ok(crate::modular::channel::ModularImage {
        channels: vec![
            crate::modular::channel::Channel::from_vec(ch0, cfl_w, cfl_h)?,
            crate::modular::channel::Channel::from_vec(ch1, cfl_w, cfl_h)?,
            crate::modular::channel::Channel::from_vec(ch2, num.max(1), 2)?,
            crate::modular::channel::Channel::from_vec(ch3, rw, rh)?,
        ],
        bit_depth: 8,
        is_grayscale: false,
        has_alpha: false,
    })
}

/// Tokenize one DC group through the merged libjxl MA tree
/// (`EncoderStrategy::Libjxl` effort ≥ 8 path).
///
/// Equivalent to libjxl's `EncodeStream(VarDCTDC(g))` +
/// `EncodeStream(ACMetadata(g))`: each stream image's channels are walked
/// with the merged tree, `group_id` = the stream id (property 1), channel
/// index (property 0) is the index within the stream image. Leaf context
/// ids are the merged tree's BFS leaf ids — no remap table is needed.
fn tokenize_dc_group_libjxl(
    dc_group_idx: usize,
    num_dc_groups: usize,
    stream_images: &[crate::modular::channel::ModularImage],
    merged_tree: &crate::modular::tree::Tree,
    budget: Option<&alloc::sync::Arc<crate::budget::MemoryBudget>>,
) -> Result<(Vec<Token>, Vec<Token>)> {
    let wp_params = crate::modular::predictor::WeightedPredictorParams::default();
    let dc_stream_id = 1 + dc_group_idx;
    let ac_meta_stream_id = 1 + 2 * num_dc_groups + dc_group_idx;
    let dc_tokens = crate::modular::tree_learn::collect_residuals_with_tree_offset_with_budget_wp(
        &stream_images[dc_stream_id],
        merged_tree,
        dc_stream_id as u32,
        0,
        &wp_params,
        budget,
        crate::modular::tree_learn::WpCacheMode::Off,
        None,
    )?;
    #[cfg(feature = "debug-dc")]
    eprintln!(
        "merged dc_tokens[0..8]: {:?}",
        dc_tokens
            .iter()
            .take(8)
            .map(|t| (t.context(), t.value))
            .collect::<Vec<_>>()
    );
    let md_tokens = crate::modular::tree_learn::collect_residuals_with_tree_offset_with_budget_wp(
        &stream_images[ac_meta_stream_id],
        merged_tree,
        ac_meta_stream_id as u32,
        0,
        &wp_params,
        budget,
        crate::modular::tree_learn::WpCacheMode::Off,
        None,
    )?;
    Ok((dc_tokens, md_tokens))
}

/// Tokenize a single AC group, returning per-pass token Vecs.
///
/// Scratch buffers are allocated locally (per-call, not shared).
/// For progressive mode, a local nzeros grid covering only this group's blocks
/// is allocated and used for neighbor prediction.
#[allow(clippy::too_many_arguments, dead_code)]
pub(super) fn tokenize_ac_group(
    group_idx: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    xsize_groups: usize,
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    nzeros: &[Vec<Vec<u8>>; 3],
    raw_nzeros: &[Vec<Vec<u16>>; 3],
    quant_field: &[u8],
    ac_strategy: &AcStrategyMap,
    block_ctx_map: &BlockCtxMap,
    custom_order_map: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    pass_config: &ProgressivePassConfig,
) -> Vec<Vec<Token>> {
    tokenize_ac_group_with_salience(
        group_idx,
        xsize_blocks,
        ysize_blocks,
        xsize_groups,
        quant_ac,
        nzeros,
        raw_nzeros,
        quant_field,
        ac_strategy,
        block_ctx_map,
        custom_order_map,
        used_orders,
        pass_config,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tokenize_ac_group_with_salience(
    group_idx: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    xsize_groups: usize,
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    nzeros: &[Vec<Vec<u8>>; 3],
    raw_nzeros: &[Vec<Vec<u16>>; 3],
    quant_field: &[u8],
    ac_strategy: &AcStrategyMap,
    block_ctx_map: &BlockCtxMap,
    custom_order_map: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    pass_config: &ProgressivePassConfig,
    salience_plan: Option<&crate::api::SalienceProgressivePlan>,
) -> Vec<Vec<Token>> {
    tokenize_ac_group_impl::<true>(
        group_idx,
        xsize_blocks,
        ysize_blocks,
        xsize_groups,
        |c, y| &quant_ac[c][y],
        |c, y| &nzeros[c][y],
        |c, y| &raw_nzeros[c][y],
        quant_field,
        ac_strategy,
        block_ctx_map,
        custom_order_map,
        used_orders,
        pass_config,
        salience_plan,
        &[1, 0, 2],
        AC_GROUP_INITIAL_NONZEROS,
        |_, _| true,
        |_, _, _| {},
    )
}

/// Decoder nonzero prediction for the first transform owner in an AC group.
pub(super) const AC_GROUP_INITIAL_NONZEROS: i32 = 32;

/// Report the single-pass token span of each complete transform in coding order.
#[allow(clippy::too_many_arguments, dead_code)]
pub(super) fn tokenize_ac_group_observed(
    group_idx: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    xsize_groups: usize,
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    nzeros: &[Vec<Vec<u8>>; 3],
    raw_nzeros: &[Vec<Vec<u16>>; 3],
    quant_field: &[u8],
    ac_strategy: &AcStrategyMap,
    block_ctx_map: &BlockCtxMap,
    custom_order_map: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    pass_config: &ProgressivePassConfig,
    channels: &[usize],
    observe: impl FnMut(usize, usize, &[Token]),
) -> Vec<Vec<Token>> {
    tokenize_ac_group_impl::<true>(
        group_idx,
        xsize_blocks,
        ysize_blocks,
        xsize_groups,
        |c, y| &quant_ac[c][y],
        |c, y| &nzeros[c][y],
        |c, y| &raw_nzeros[c][y],
        quant_field,
        ac_strategy,
        block_ctx_map,
        custom_order_map,
        used_orders,
        pass_config,
        None,
        channels,
        AC_GROUP_INITIAL_NONZEROS,
        |_, _| true,
        observe,
    )
}

/// Tokenize only selected transform owners of a single-pass AC group.
#[allow(clippy::too_many_arguments)]
#[cfg(any(
    test,
    all(
        feature = "std",
        feature = "ssim2-loop",
        feature = "__internal_recon_hook"
    )
))]
pub(super) fn tokenize_ac_group_selected<'a>(
    width: usize,
    height: usize,
    quant_ac: impl Fn(usize, usize) -> &'a [[i32; DCT_BLOCK_SIZE]],
    nzeros: impl Fn(usize, usize) -> &'a [u8],
    raw_nzeros: impl Fn(usize, usize) -> &'a [u16],
    quant_field: &[u8],
    ac_strategy: &AcStrategyMap,
    block_ctx_map: &BlockCtxMap,
    custom_order_map: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    include: impl Fn(usize, usize) -> bool,
    observe: impl FnMut(usize, usize, &[Token]),
) -> Vec<Token> {
    tokenize_ac_group_impl::<false>(
        0,
        width,
        height,
        1,
        quant_ac,
        nzeros,
        raw_nzeros,
        quant_field,
        ac_strategy,
        block_ctx_map,
        custom_order_map,
        used_orders,
        &ProgressivePassConfig::from_mode(ProgressiveMode::Single),
        None,
        &[1, 0, 2],
        AC_GROUP_INITIAL_NONZEROS,
        include,
        observe,
    )
    .pop()
    .expect("single AC pass")
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tokenize_ac_group_for_model(
    group_idx: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    xsize_groups: usize,
    quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
    nzeros: &[Vec<Vec<u8>>; 3],
    raw_nzeros: &[Vec<Vec<u16>>; 3],
    quant_field: &[u8],
    ac_strategy: &AcStrategyMap,
    block_ctx_map: &BlockCtxMap,
    custom_order_map: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    first_prediction: i32,
) -> Vec<Token> {
    let config = ProgressivePassConfig::from_mode(ProgressiveMode::Single);
    tokenize_ac_group_impl::<false>(
        group_idx,
        xsize_blocks,
        ysize_blocks,
        xsize_groups,
        |c, y| &quant_ac[c][y],
        |c, y| &nzeros[c][y],
        |c, y| &raw_nzeros[c][y],
        quant_field,
        ac_strategy,
        block_ctx_map,
        custom_order_map,
        used_orders,
        &config,
        None,
        &[1, 0, 2],
        first_prediction,
        |_, _| true,
        |_, _, _| {},
    )
    .pop()
    .expect("single AC pass")
}

#[allow(clippy::too_many_arguments)]
fn tokenize_ac_group_impl<'a, const DIAGNOSTICS: bool>(
    group_idx: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    xsize_groups: usize,
    quant_ac: impl Fn(usize, usize) -> &'a [[i32; DCT_BLOCK_SIZE]],
    nzeros: impl Fn(usize, usize) -> &'a [u8],
    raw_nzeros: impl Fn(usize, usize) -> &'a [u16],
    quant_field: &[u8],
    ac_strategy: &AcStrategyMap,
    block_ctx_map: &BlockCtxMap,
    custom_order_map: Option<&[Vec<Vec<u32>>]>,
    used_orders: u32,
    pass_config: &ProgressivePassConfig,
    salience_plan: Option<&crate::api::SalienceProgressivePlan>,
    channels: &[usize],
    first_prediction: i32,
    include: impl Fn(usize, usize) -> bool,
    mut observe: impl FnMut(usize, usize, &[Token]),
) -> Vec<Vec<Token>> {
    let group_x = group_idx % xsize_groups;
    let group_y = group_idx / xsize_groups;
    let start_bx = group_x * GROUP_DIM_IN_BLOCKS;
    let start_by = group_y * GROUP_DIM_IN_BLOCKS;
    let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
    let end_by = (start_by + GROUP_DIM_IN_BLOCKS).min(ysize_blocks);

    let region_blocks = (end_bx - start_bx) * (end_by - start_by);
    let num_passes = pass_config.num_passes as usize;

    // Per-call scratch buffers (max DCT128x128 = 16384)
    const MAX_BLOCK_SIZE: usize = 16384;
    let mut full_block_scratch = vec![0i32; MAX_BLOCK_SIZE];
    let mut pass_block_scratch = vec![0i32; MAX_BLOCK_SIZE];

    // Initialize per-pass token vecs for this group.
    //
    // The reservation used to be `region_blocks * 64 * 3` — one token per
    // coefficient per channel, i.e. the theoretical maximum, which only occurs
    // if every coefficient in the group is nonzero. Lossy AC is overwhelmingly
    // zeros, so that over-reserved by ~9x: measured at 3840x2160 e7 d1.25, the
    // 135 groups reserved 190 MiB and used 20 MiB (fill 0.108), wasting 169 MiB
    // — about a third of the whole lossy encode's peak live bytes.
    //
    // `raw_nzeros` already carries the per-block nonzero count per channel, so
    // a real bound is available for free: each block contributes at most its
    // nonzero count plus one nzero-count token. `TOKEN_RESERVE_SLACK` covers
    // the run/LZ77 tokens that bound does not model; if it is ever exceeded the
    // Vec simply grows, so the slack is a performance knob, not a correctness
    // one. Bounded by the old theoretical maximum so this can never reserve
    // MORE than before.
    let token_upper_bound = {
        let mut n = 0usize;
        for by in start_by..end_by {
            for bx in start_bx..end_bx {
                if !ac_strategy.is_first(bx, by) || !include(bx, by) {
                    continue;
                }
                for &c in channels {
                    n += raw_nzeros(c, by)[bx] as usize + 1;
                }
            }
        }
        const TOKEN_RESERVE_SLACK: usize = 5; // /4 => +25 %
        let padded = n + n / 4 + TOKEN_RESERVE_SLACK * 64;
        padded.min(region_blocks * 64 * 3)
    };
    let mut pass_tokens: Vec<Vec<Token>> = (0..num_passes)
        .map(|_| Vec::with_capacity(token_upper_bound.div_ceil(num_passes)))
        .collect();

    // For progressive encoding, allocate per-group local nzeros grids
    // sized strictly to this group (`<= 32×32` blocks, indexed by local coords).
    let group_w = end_bx - start_bx;
    let group_h = end_by - start_by;
    let mut pass_nzeros_grids: Vec<[Vec<Vec<u8>>; 3]> = if pass_config.is_progressive() {
        (0..num_passes)
            .map(|_| core::array::from_fn(|_| vec![vec![0u8; group_w]; group_h]))
            .collect()
    } else {
        Vec::new()
    };

    for by in start_by..end_by {
        for bx in start_bx..end_bx {
            if !ac_strategy.is_first(bx, by) || !include(bx, by) {
                continue;
            }
            let covered_x = ac_strategy.covered_blocks_x(bx, by);
            let covered_y = ac_strategy.covered_blocks_y(bx, by);
            let covered_blocks = covered_x * covered_y;
            let size = covered_blocks * DCT_BLOCK_SIZE;
            let raw_strategy = ac_strategy.raw_strategy(bx, by);
            let strategy_code = ac_strategy.strategy_code(bx, by);
            let first_token = pass_tokens[0].len();

            for &c in channels {
                // Get custom order for this (bucket, channel) if available
                let custom_ord = custom_order_map.and_then(|orders| {
                    super::coeff_order::get_custom_order(orders, used_orders, strategy_code, c)
                });

                let qf_val = quant_field[by * xsize_blocks + bx] as u32;
                let block_ctx = block_ctx_map.block_context(c, strategy_code, qf_val);

                // W44-76: env-var-gated per-block dump (zero overhead when env unset).
                if DIAGNOSTICS {
                    let nz_for_dump = raw_nzeros(c, by)[bx];
                    super::w44_76_dump::dump_block(
                        bx,
                        by,
                        raw_strategy,
                        c,
                        nz_for_dump,
                        qf_val.min(255) as u8,
                    );
                }

                // Assemble the full coefficient block
                let full_block: &[i32] = if covered_blocks == 1 {
                    &quant_ac(c, by)[bx]
                } else {
                    let (cx, cy) = if covered_y > covered_x {
                        (covered_y, covered_x)
                    } else {
                        (covered_x, covered_y)
                    };
                    let transpose_slots = covered_y > covered_x;
                    let stride = cx * BLOCK_DIM;
                    let fb = &mut full_block_scratch[..size];
                    // Nested loops eliminate per-element integer divisions
                    // (y/stride, x%stride, y/BLOCK_DIM, x/BLOCK_DIM, y%BLOCK_DIM, x%BLOCK_DIM)
                    for coef_slot_y in 0..cy {
                        for pos_y in 0..BLOCK_DIM {
                            let y = coef_slot_y * BLOCK_DIM + pos_y;
                            for coef_slot_x in 0..cx {
                                let (phys_row_off, phys_col_off) = if transpose_slots {
                                    (coef_slot_x, coef_slot_y)
                                } else {
                                    (coef_slot_y, coef_slot_x)
                                };
                                let row = &quant_ac(c, by + phys_row_off)[bx + phys_col_off];
                                for pos_x in 0..BLOCK_DIM {
                                    let x = coef_slot_x * BLOCK_DIM + pos_x;
                                    fb[y * stride + x] = row[pos_y * BLOCK_DIM + pos_x];
                                }
                            }
                        }
                    }
                    &full_block_scratch[..size]
                };

                // W44-201: env-gated per-position coefficient dump (zero
                // overhead when JXL_W44_201_COEFFS_DUMP unset). Localizes
                // the W44-200 DCT32x32 Y scan-order divergence by capturing
                // which positions hold non-zero values per first-block.
                if DIAGNOSTICS {
                    super::w44_76_dump::dump_coeffs(bx, by, raw_strategy, c, full_block);
                }

                if !pass_config.is_progressive() {
                    // Single-pass: use original nzeros and collect directly
                    let nz = raw_nzeros(c, by)[bx];
                    let local_bx = bx - start_bx;
                    let row_top = if by > start_by {
                        Some(nzeros(c, by - 1))
                    } else {
                        None
                    };
                    let predicted_nz = if local_bx == 0 {
                        match row_top {
                            Some(top) => top[bx] as i32,
                            None => first_prediction,
                        }
                    } else {
                        predict_from_top_and_left(row_top, nzeros(c, by), bx, first_prediction)
                    };

                    collect_ac_coefficients_into(
                        &mut pass_tokens[0],
                        full_block,
                        raw_strategy,
                        nz,
                        predicted_nz,
                        block_ctx,
                        block_ctx_map.num_ctxs,
                        custom_ord,
                    );
                } else {
                    // Multi-pass: split coefficients and tokenize per-pass
                    let cx = covered_x.max(covered_y);
                    let cy = covered_x.min(covered_y);
                    let is_salient = salience_plan
                        .is_some_and(|p| p.is_transform_salient(bx, by, covered_x, covered_y));
                    let pass_blocks =
                        split_coefficients_into_passes(full_block, cx, cy, is_salient, pass_config);
                    let local_bx = bx - start_bx;
                    let local_by = by - start_by;

                    for (pass, pass_coeffs) in pass_blocks.iter().enumerate() {
                        // LLF is a rectangle in normalized coefficient storage,
                        // not the first covered_blocks flat positions. Use the
                        // same count as original transform quantization.
                        let pass_nz =
                            super::ac_group::count_nonzero_except_llf(cx, cy, pass_coeffs);

                        // Compute shifted nzeros for prediction context
                        let log2_cb = covered_blocks.ilog2() as usize;
                        let shifted_nz = (pass_nz as usize + covered_blocks - 1) >> log2_cb;
                        let shifted_nz_u8 = shifted_nz.min(255) as u8;

                        // Store per-pass nzeros for neighbor prediction
                        for dy in 0..covered_y {
                            let ly = local_by + dy;
                            if ly < group_h {
                                for dx in 0..covered_x {
                                    let lx = local_bx + dx;
                                    if lx < group_w {
                                        pass_nzeros_grids[pass][c][ly][lx] = shifted_nz_u8;
                                    }
                                }
                            }
                        }

                        // Predict nzeros from neighbors in this pass's local grid
                        let row_top = if local_by > 0 {
                            Some(pass_nzeros_grids[pass][c][local_by - 1].as_slice())
                        } else {
                            None
                        };
                        let predicted_nz = if local_bx == 0 {
                            match row_top {
                                Some(top) => top[local_bx] as i32,
                                None => 32,
                            }
                        } else {
                            predict_from_top_and_left(
                                row_top,
                                &pass_nzeros_grids[pass][c][local_by],
                                local_bx,
                                32,
                            )
                        };

                        // Tokenize this pass's coefficients
                        let pb = &mut pass_block_scratch[..size];
                        pb.copy_from_slice(pass_coeffs);
                        collect_ac_coefficients_into(
                            &mut pass_tokens[pass],
                            pb,
                            raw_strategy,
                            pass_nz,
                            predicted_nz,
                            block_ctx,
                            block_ctx_map.num_ctxs,
                            custom_ord,
                        );
                    }
                }
            }
            if !pass_config.is_progressive() {
                observe(bx, by, &pass_tokens[0][first_token..]);
            }
        }
    }

    if std::env::var_os("JXL_TOKEN_FILL_STATS").is_some() {
        for (i, v) in pass_tokens.iter().enumerate() {
            eprintln!(
                "[token-fill] group={group_idx} pass={i} len={} cap={} fill={:.3}",
                v.len(),
                v.capacity(),
                v.len() as f64 / v.capacity().max(1) as f64
            );
        }
    }
    pass_tokens
}

/// Encode a single DC group section to bytes.
#[allow(clippy::too_many_arguments)]
fn encode_dc_group_section(
    enc: &VarDctEncoder,
    dc_group_idx: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    xsize_dc_groups: usize,
    dc_tokens: &[Token],
    ac_metadata_tokens: &[Token],
    ac_strategy: &AcStrategyMap,
    dc_built_code: &BuiltEntropyCode<'_>,
    dc_lz77_params: Option<&crate::entropy_coding::lz77::Lz77Params>,
    dc_wp_params: &crate::modular::predictor::WeightedPredictorParams,
    modular_dc_extras: Option<(
        &super::extras::AlphaSqueezePipeline,
        &super::extras::AlphaSqueezePartition,
    )>,
) -> Result<Vec<u8>> {
    let blocks_per_dc_group = (256 / 8) * (256 / 8);
    let mut dc_group = BitWriter::with_capacity(blocks_per_dc_group * 10);
    enc.write_dc_group_from_tokens_inner(
        dc_group_idx,
        xsize_blocks,
        ysize_blocks,
        xsize_dc_groups,
        dc_tokens,
        ac_metadata_tokens,
        ac_strategy,
        dc_built_code,
        dc_lz77_params,
        dc_wp_params,
        modular_dc_extras,
        None,
        &mut dc_group,
    )?;
    dc_group.zero_pad_to_byte();
    Ok(dc_group.finish())
}

fn write_frame_block_ctx_map(map: &BlockCtxMap, writer: &mut BitWriter) -> Result<()> {
    write_frame_block_ctx_map_with_spec_default(map, false, writer)
}

fn write_frame_block_ctx_map_with_spec_default(
    map: &BlockCtxMap,
    allow_spec_default: bool,
    writer: &mut BitWriter,
) -> Result<()> {
    if allow_spec_default && map.is_spec_default() {
        // The baseline 15-context map is the JPEG XL spec's `all_default = 1`
        // BlockCtxMap: one bit instead of an explicit context-map header.
        writer.write(1, 1)?;
        return Ok(());
    }
    if map.is_compact_default() {
        writer.write(1, 0)?;
        writer.write(16, 0)?;
        super::context_tree::write_block_context_map(writer)
    } else {
        super::context_tree::write_block_ctx_map_adaptive(map, writer)
    }
}

/// Write optional modular extras for one AC group section and byte-align.
#[allow(clippy::too_many_arguments)]
fn finish_ac_group_section(
    mut ac_group_writer: BitWriter,
    extras: &[super::extras::VardctExtra<'_>],
    is_last_pass: bool,
    group_idx: usize,
    xsize_groups: usize,
    width: usize,
    height: usize,
    extras_quantizers: &[u32],
    modular_hf_extras: Option<(&super::extras::AlphaSqueezePipeline, &[usize])>,
) -> Result<Vec<u8>> {
    if !extras.is_empty() {
        let group_x = group_idx % xsize_groups;
        let group_y = group_idx / xsize_groups;
        if let Some((pipeline, indices)) = modular_hf_extras {
            VarDctEncoder::write_modular_extras_alpha_squeezed_hf_group(
                pipeline,
                indices,
                group_x,
                group_y,
                &mut ac_group_writer,
            )?;
        } else if is_last_pass {
            let x0 = group_x * GROUP_DIM;
            let y0 = group_y * GROUP_DIM;
            let gw = GROUP_DIM.min(width - x0);
            let gh = GROUP_DIM.min(height - y0);
            VarDctEncoder::write_modular_extras_group_with_quant(
                extras,
                width,
                height,
                x0,
                y0,
                gw,
                gh,
                extras_quantizers,
                &mut ac_group_writer,
            )?;
        }
    }
    ac_group_writer.zero_pad_to_byte();
    Ok(ac_group_writer.finish())
}

/// Encode a single AC group section to bytes (for a specific pass).
#[allow(clippy::too_many_arguments)]
fn encode_ac_group_section(
    ac_tokens: &[Token],
    ac_built_code: &BuiltEntropyCode<'_>,
    ac_lz77_params: Option<&crate::entropy_coding::lz77::Lz77Params>,
    // Raw extras travel in the last pass; squeezed extras follow the
    // signaled modular channel-shift brackets.
    extras: &[super::extras::VardctExtra<'_>],
    is_last_pass: bool,
    group_idx: usize,
    xsize_groups: usize,
    width: usize,
    height: usize,
    // Per-channel lossy quantizers (all-1 = lossless byte-identical
    // path). Length must equal `extras.len()` when non-empty; the
    // empty-extras path ignores this slice.
    extras_quantizers: &[u32],
    // Chunk-2.b alpha-squeeze override: when `Some`, the HF group
    // emits only this pass's selected HF band indices, cropped to GROUP_DIM,
    // instead of calling the raw-pixel extras writer.
    // The decoder reads exactly one modular sub-bitstream per HF group
    // — same wire-slot, different content.
    modular_hf_extras: Option<(&super::extras::AlphaSqueezePipeline, &[usize])>,
) -> Result<Vec<u8>> {
    let blocks_per_ac_group = (256 / 8) * (256 / 8);
    let mut ac_group_writer = BitWriter::with_capacity(blocks_per_ac_group * 100);
    ac_built_code.write_tokens(ac_tokens, ac_lz77_params, &mut ac_group_writer)?;
    finish_ac_group_section(
        ac_group_writer,
        extras,
        is_last_pass,
        group_idx,
        xsize_groups,
        width,
        height,
        extras_quantizers,
        modular_hf_extras,
    )
}

/// Output of [`encode_dc_group`] — the per-DC-group section bytes that
/// `encode_two_pass_to_writer` would have produced inline.
///
/// Mirrors libjxl's `group_codes` shape from `OutputGroups` /
/// `EncodeFrameStreaming` (`enc_frame.cc:2042-2200`, post-`acc28c0`),
/// minus the dc_global / ac_global slots since those are global to the
/// whole frame (not per-DC-group) in our two-pass writer.
///
/// At this chunk (#11 chunk 4), `encode_dc_group` is called inline from
/// the existing loop driver in `encode_two_pass_to_writer` and the
/// caller reassembles sections in the existing natural order
/// (`[dc_global, dc_groups..., ac_global, ac_groups (pass-major)]`).
/// Future chunks 5/6/7 wire this into the level-2 / level-3 buffered-
/// output streaming paths.
pub(crate) struct EncodedDcGroup {
    /// Byte-aligned DC group section (LfGroup) bytes.
    pub(crate) dc_section: Vec<u8>,
    /// Per-pass AC group section bytes for HF groups inside this DC
    /// group's 8×8-HF-group footprint. Outer Vec index = pass; inner
    /// Vec is in HF-group raster order within the DC group (row-major
    /// over the local `dc_hf_w × dc_hf_h` window). Empty when the DC
    /// group has no HF groups (1×1 image).
    pub(crate) ac_sections_per_pass: Vec<Vec<Vec<u8>>>,
}

/// Encode one DC group's worth of sections (LfGroup + that DC group's
/// HF groups across all passes). Byte-identical to the inline body of
/// `encode_two_pass_to_writer` — same helpers (`encode_dc_group_section`
/// + `encode_ac_group_section`), same data, same byte boundaries.
///
/// This is the chunk-4 extraction (jxl-encoder#11). Mirrors libjxl
/// `acc28c0`'s shape change (`OutputGroups` returning per-DC-group
/// `group_codes` so they can be accumulated in `global_group_codes[]`
/// for level-2 buffered-output streaming). The current call site still
/// reassembles in natural section order — chunks 5/6/7 will use this
/// function as the per-region emit primitive for the actual streaming
/// paths.
///
/// `xsize_groups` is needed for the HF-group → (global) index mapping
/// when slicing into the per-pass token / lz77 vectors that span the
/// whole image.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dc_group(
    enc: &VarDctEncoder,
    dc_group_idx: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    xsize_groups: usize,
    ysize_groups: usize,
    xsize_dc_groups: usize,
    dc_tokens: &[Token],
    ac_metadata_tokens: &[Token],
    ac_strategy: &AcStrategyMap,
    dc_built_code: &BuiltEntropyCode<'_>,
    dc_lz77_params: Option<&crate::entropy_coding::lz77::Lz77Params>,
    dc_wp_params: &crate::modular::predictor::WeightedPredictorParams,
    modular_dc_extras: Option<(
        &super::extras::AlphaSqueezePipeline,
        &super::extras::AlphaSqueezePartition,
    )>,
    // Per-pass AC inputs (whole-image, indexed by global HF group idx).
    ac_section_tokens_per_pass: &[Vec<Vec<Token>>],
    ac_built_codes: &[BuiltEntropyCode<'_>],
    ac_lz77_params_per_pass: &[Option<crate::entropy_coding::lz77::Lz77Params>],
    extras: &[super::extras::VardctExtra<'_>],
    extras_quantizers: &[u32],
    modular_hf_extras: Option<(
        &super::extras::AlphaSqueezePipeline,
        &super::extras::AlphaSqueezePartition,
    )>,
    width: usize,
    height: usize,
    emit_ac_sections: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<EncodedDcGroup> {
    // 1. DC group (LfGroup) section — identical to the existing
    //    parallel_map_result call site.
    let dc_section = encode_dc_group_section(
        enc,
        dc_group_idx,
        xsize_blocks,
        ysize_blocks,
        xsize_dc_groups,
        dc_tokens,
        ac_metadata_tokens,
        ac_strategy,
        dc_built_code,
        dc_lz77_params,
        dc_wp_params,
        modular_dc_extras,
    )?;

    if !emit_ac_sections {
        return Ok(EncodedDcGroup {
            dc_section,
            ac_sections_per_pass: Vec::new(),
        });
    }

    // 2. Per-pass HF group sections for HF groups inside this DC
    //    group's 8×8 footprint. Each DC group covers
    //    DC_GROUP_DIM_IN_BLOCKS / GROUP_DIM_IN_BLOCKS = 256/32 = 8
    //    HF groups per axis (cropped at image edge). Within a DC
    //    group we emit HF groups in row-major order; the global
    //    section assembler maps that to the natural pass-major
    //    section layout.
    let dc_gx = dc_group_idx % xsize_dc_groups;
    let dc_gy = dc_group_idx / xsize_dc_groups;
    let hf_per_dc = DC_GROUP_DIM_IN_BLOCKS / GROUP_DIM_IN_BLOCKS;
    let hf_x_start = dc_gx * hf_per_dc;
    let hf_y_start = dc_gy * hf_per_dc;
    let hf_x_end = (hf_x_start + hf_per_dc).min(xsize_groups);
    let hf_y_end = (hf_y_start + hf_per_dc).min(ysize_groups);

    let num_passes = ac_built_codes.len();
    let mut ac_sections_per_pass: Vec<Vec<Vec<u8>>> = Vec::with_capacity(num_passes);

    // The HF groups of a DC group are encoded in PARALLEL, in the same order
    // the nested loop produced.
    //
    // Byte-identical: `encode_ac_group_section` is a pure function of its
    // arguments — read-only token slices, the shared built code, and the
    // group's own index — and returns that section's bytes. Nothing is shared
    // mutably between iterations, and `parallel_map_result` collects in index
    // order, so the concatenation is unchanged.
    //
    // This is the only parallelism available here at ordinary sizes. The outer
    // `parallel_map_result(num_dc_groups, ..)` at the call site is the only
    // other one, and a DC group is 2048x2048 px — so a 1024^2 OR 2048^2 image
    // has exactly ONE, and `pass2_write` measured 1.0x from threads=1 to
    // threads=8 (16.2 -> 16.8 ms at 2048^2 e5) before this.
    let hf_rows = hf_y_end.saturating_sub(hf_y_start);
    let hf_cols = hf_x_end.saturating_sub(hf_x_start);
    let n_hf = hf_rows * hf_cols;
    let pass_config = enc.resolved_pass_config();
    for pass in 0..num_passes {
        let is_last_pass = pass == num_passes - 1;
        // Select once per pass/DC group, preserving the original channel
        // order before each HF group's empty-crop compaction.
        let pass_hf_indices = modular_hf_extras.map(|(pipeline, partition)| {
            let shifts = pass_config.modular_shift_range(pass);
            partition
                .hf_group_indices
                .iter()
                .copied()
                .filter(|&index| {
                    let channel = &pipeline.sub_channels[index].channel;
                    shifts.contains(&channel.hshift.min(channel.vshift))
                })
                .collect::<Vec<_>>()
        });
        let pass_modular_hf_extras = modular_hf_extras
            .zip(pass_hf_indices.as_deref())
            .map(|((pipeline, _), indices)| (pipeline, indices));
        let pass_sections: Vec<Vec<u8>> = if let BuiltEntropyCode::Ans(ans_code) =
            &ac_built_codes[pass]
            && n_hf >= 2
        {
            // Pair adjacent HF groups per task so their independent reverse
            // rANS state chains interleave in lockstep. Per-section bytes and
            // raster TOC order remain bit-identical to single-section encoding.
            let blocks_per_ac_group = (256 / 8) * (256 / 8);
            let pairs = n_hf.div_ceil(2);
            let lz77 = ac_lz77_params_per_pass[pass].as_ref();
            let paired = crate::parallel::parallel_map_result(pairs, |pair| {
                crate::error::check_stop(stop)?;
                let i0 = 2 * pair;
                let g0 = (hf_y_start + i0 / hf_cols) * xsize_groups + (hf_x_start + i0 % hf_cols);
                let i1 = i0 + 1;
                if i1 < n_hf {
                    let g1 =
                        (hf_y_start + i1 / hf_cols) * xsize_groups + (hf_x_start + i1 % hf_cols);
                    let mut w0 = BitWriter::with_capacity(blocks_per_ac_group * 100);
                    let mut w1 = BitWriter::with_capacity(blocks_per_ac_group * 100);
                    crate::entropy_coding::encode_ans::write_tokens_ans_pair_stop(
                        [
                            &ac_section_tokens_per_pass[pass][g0],
                            &ac_section_tokens_per_pass[pass][g1],
                        ],
                        ans_code,
                        lz77,
                        [&mut w0, &mut w1],
                        stop,
                    )?;
                    let b0 = finish_ac_group_section(
                        w0,
                        extras,
                        is_last_pass,
                        g0,
                        xsize_groups,
                        width,
                        height,
                        extras_quantizers,
                        pass_modular_hf_extras,
                    )?;
                    let b1 = finish_ac_group_section(
                        w1,
                        extras,
                        is_last_pass,
                        g1,
                        xsize_groups,
                        width,
                        height,
                        extras_quantizers,
                        pass_modular_hf_extras,
                    )?;
                    Ok((b0, Some(b1)))
                } else {
                    let mut w0 = BitWriter::with_capacity(blocks_per_ac_group * 100);
                    crate::entropy_coding::encode_ans::write_tokens_ans_stop(
                        &ac_section_tokens_per_pass[pass][g0],
                        ans_code,
                        lz77,
                        &mut w0,
                        stop,
                    )?;
                    let b0 = finish_ac_group_section(
                        w0,
                        extras,
                        is_last_pass,
                        g0,
                        xsize_groups,
                        width,
                        height,
                        extras_quantizers,
                        pass_modular_hf_extras,
                    )?;
                    Ok((b0, None))
                }
            })?;
            let mut out = Vec::with_capacity(n_hf);
            for (b0, b1) in paired {
                out.push(b0);
                if let Some(b1) = b1 {
                    out.push(b1);
                }
            }
            out
        } else {
            crate::parallel::parallel_map_result(n_hf, |i| {
                crate::error::check_stop(stop)?;
                let hf_gy = hf_y_start + i / hf_cols;
                let hf_gx = hf_x_start + i % hf_cols;
                let group_idx = hf_gy * xsize_groups + hf_gx;
                encode_ac_group_section(
                    &ac_section_tokens_per_pass[pass][group_idx],
                    &ac_built_codes[pass],
                    ac_lz77_params_per_pass[pass].as_ref(),
                    extras,
                    is_last_pass,
                    group_idx,
                    xsize_groups,
                    width,
                    height,
                    extras_quantizers,
                    pass_modular_hf_extras,
                )
            })?
        };
        ac_sections_per_pass.push(pass_sections);
    }

    // Silence unused-variable warnings on the ysize_groups arg in
    // configs where it's only used in the loop above; the explicit
    // bounds-check (`min(ysize_groups)`) needs it.
    let _ = ysize_groups;

    Ok(EncodedDcGroup {
        dc_section,
        ac_sections_per_pass,
    })
}

/// Per-group crop descriptor for the multi-group alpha-squeeze writers
/// (chunk-2.b). `grid_x, grid_y` are the section's coordinates in
/// VarDCT group space; `group_dim` is `DC_GROUP_DIM` for LfGroup and
/// `GROUP_DIM` for HfGroup. Resolves to a
/// [`Channel::extract_grid_cell(grid_x, grid_y, group_dim)`] call,
/// which handles the per-channel `>> hshift` / `>> vshift` reduction
/// to match the decoder's per-channel `Rect` slicing in
/// [libjxl `dec_modular.cc:357`].
#[derive(Debug, Clone, Copy)]
struct CropRegion {
    grid_x: usize,
    grid_y: usize,
    group_dim: usize,
}

/// A `kPalette` transform descriptor for the strict Global modular
/// stream — libjxl `Transform{TransformId::kPalette}` as produced by
/// the ChannelCompact special case of `FwdPaletteIteration`
/// (`enc_palette.cc:192-278`): `num_c = 1`, `nb_deltas = 0`,
/// `predictor = Predictor::Zero`.
pub(crate) struct GlobalStreamTransform {
    /// `begin_c` channel index when this transform is applied.
    pub begin_c: usize,
    /// `nb_colors` palette length (meta-channel width).
    pub nb_colors: usize,
}

/// Prepared stream 0 shared by the fixed-DC and learned-DC exact paths.
struct PreparedGlobalStream {
    image: crate::modular::channel::ModularImage,
    transforms: Vec<GlobalStreamTransform>,
    options: crate::modular::ma_libjxl::LibjxlModularOptions,
}

impl VarDctEncoder {
    /// Build a `FileHeader` for VarDCT encoding from current encoder settings.
    ///
    /// This produces the same bitstream as the old hand-rolled `write_file_header()`,
    /// but uses the shared `FileHeader` struct used by both lossy and lossless paths.
    pub(crate) fn build_file_header(
        &self,
        width: usize,
        height: usize,
        extras_info: &[ExtraChannelInfo],
    ) -> FileHeader {
        let mut bit_depth = match self.source_bit_depth {
            // #109 F0: the caller's real input format. Float layouts were
            // previously announced as 8/16-bit integer.
            Some((float_sample, bits_per_sample, exponent_bits)) => BitDepth {
                float_sample,
                bits_per_sample,
                exponent_bits,
            },
            None if self.bit_depth_16 => BitDepth::uint16(),
            None => BitDepth::uint8(),
        };
        // Optional bits_per_sample override (#18 sub-feature). Keeps
        // float_sample / exponent_bits from the int default; only the
        // bits_per_sample field is replaced so callers can signal
        // narrower-precision integer input (10/12/14-bit).
        if let Some(bits) = self.bits_per_sample_override {
            bit_depth.bits_per_sample = bits;
        }

        let mut color_encoding = if let Some(ce) = self.color_encoding.clone() {
            // Explicit color encoding overrides source_gamma and defaults.
            if self.is_grayscale && ce.color_space != ColorSpace::Gray {
                ColorEncoding {
                    color_space: ColorSpace::Gray,
                    ..ce
                }
            } else {
                ce
            }
        } else if self.is_grayscale {
            if let Some(gamma) = self.source_gamma {
                ColorEncoding::gray_with_gamma(gamma)
            } else {
                ColorEncoding::gray()
            }
        } else if let Some(gamma) = self.source_gamma {
            ColorEncoding::with_gamma(gamma)
        } else {
            ColorEncoding::srgb()
        };
        // cjxl's PNM input path zero-initialises `PackedPixelFile.
        // color_encoding` and its fallback fills only four fields, so
        // `rendering_intent` survives as `JXL_RENDERING_INTENT_PERCEPTUAL`
        // (0) — see `rendering_intent_libjxl_parity` in gate_registry.
        // The historical Relative value is the bundle's spec default and
        // keeps the `all_default` fast path eligible; the strict pick
        // matches cjxl bytes at the cost of the long-form bundle.
        color_encoding.rendering_intent =
            if self.resolved_improvements.rendering_intent_libjxl_parity {
                RenderingIntent::Perceptual
            } else {
                RenderingIntent::Relative
            };
        if self.icc_profile.is_some() {
            color_encoding.want_icc = true;
        }

        // Build the extra-channel list for the file header. When the
        // caller passes an alpha-typed extra we honour
        // `self.alpha_associated`; the rest are written through
        // exactly as the caller built them.
        let mut extra_channels: Vec<ExtraChannelInfo> = Vec::with_capacity(extras_info.len());
        for ec in extras_info {
            let mut ec = ec.clone();
            if ec.ec_type == crate::headers::extra_channels::ExtraChannelType::Alpha {
                ec.alpha_associated = self.alpha_associated;
            }
            extra_channels.push(ec);
        }

        // When upsampling > 1 (refs #12), the caller passed downsampled
        // (width, height); the file-header advertises the original
        // pre-downsample size that the decoder will produce after
        // applying the frame-header `upsampling` factor.
        //
        // `downsampled × upsampling` is NOT that size when a dimension
        // is not a multiple of the factor: the downsample is a
        // `div_ceil`, so the product rounds UP by as much as
        // `factor − 1` and the decoder emits an image larger than the
        // caller's input. `display_dims` carries the true original when
        // the API downsampled internally; the product stays as the
        // fallback for `with_already_downsampled`, where `dims × N` is
        // exactly what the caller asked for.
        let (display_width, display_height) = match self.display_dims {
            Some((w, h)) => (w, h),
            None => (
                (width as u32).saturating_mul(self.upsampling),
                (height as u32).saturating_mul(self.upsampling),
            ),
        };
        FileHeader {
            width: display_width,
            height: display_height,
            metadata: ImageMetadata {
                orientation: self.orientation,
                bit_depth,
                color_encoding,
                extra_channels,
                xyb_encoded: true, // Required for VarDCT
                intensity_target: self.intensity_target,
                min_nits: self.min_nits,
                relative_to_max_display: self.relative_to_max_display,
                linear_below: self.linear_below,
                have_intrinsic_size: self.intrinsic_size.is_some(),
                intrinsic_width: self.intrinsic_size.map_or(0, |(w, _)| w),
                intrinsic_height: self.intrinsic_size.map_or(0, |(_, h)| h),
                // #94: signal 32-bit modular buffers when the quantized DC
                // overflowed i16 (flag set during DC quantization below).
                force_modular_32bit: self
                    .force_modular_32bit
                    .load(core::sync::atomic::Ordering::Relaxed),
                ..ImageMetadata::default()
            },
            // Plumb the caller-selected upsampling mode + factor so
            // `FileHeader::write` can emit the matching `custom_weight`
            // LUT (libjxl `JxlEncoderSetUpsamplingMode`). Only takes
            // effect when `upsampling_factor > 1` AND a non-None /
            // non-(-1) mode was supplied.
            upsampling_mode: self.upsampling_mode,
            upsampling_factor: self.upsampling,
            // T4: libjxl's one-bit `ImageMetadata.all_default`. Gated to
            // `EncoderStrategy::Libjxl` because flipping it moves every
            // zen-mode hash lock; the two encodings decode identically.
            header_all_default_fast_paths: self.resolved_improvements.header_all_default_fast_paths,
            color_encoding_all_default_fast_path: self
                .resolved_improvements
                .header_all_default_fast_paths,
        }
    }

    /// Write the file header, ICC profile, and zero-pad to byte boundary.
    ///
    /// This replaces the old hand-rolled file header writer with the shared
    /// `FileHeader::write()` path, then appends ICC data and byte-aligns.
    pub(crate) fn write_file_header_and_pad(
        &self,
        width: usize,
        height: usize,
        extras_info: &[ExtraChannelInfo],
        writer: &mut BitWriter,
    ) -> Result<()> {
        let file_header = self.build_file_header(width, height, extras_info);
        file_header.write_with_icc(self.icc_profile.as_deref(), writer)?;

        // Zero pad to byte before frame
        writer.zero_pad_to_byte();

        Ok(())
    }

    /// Write LZ77 header: either `Bool(false)` (1 bit) or `Bool(true)` + params.
    ///
    /// Serialization format (from libjxl `dec_ans.cc:308-316`):
    ///
    /// ```text
    /// Bool(enabled)
    /// if enabled:
    ///   U32(Val(224), Val(512), Val(4096), BitsOffset(15,8))  // min_symbol
    ///   U32(Val(3), Val(4), BitsOffset(2,5), BitsOffset(8,9)) // min_length
    ///   EncodeUintConfig(length_uint_config, log_alpha_size=8)
    /// ```
    pub(crate) fn write_lz77_header(
        lz77: Option<&crate::entropy_coding::lz77::Lz77Params>,
        writer: &mut BitWriter,
    ) -> Result<()> {
        crate::entropy_coding::lz77::write_lz77_header(lz77, writer)
    }

    /// Write DC global section (LfGlobal).
    ///
    /// Decoder order (from jxl-rs `frame/decode.rs`):
    ///
    /// 1. Patches (if enabled) — not used
    /// 2. Splines (if enabled) — not used
    /// 3. Noise params (if ENABLE_NOISE flag set) — 8 × 10-bit LUT values
    /// 4. Default dequant DC (LfQuantFactors)
    /// 5. Quant scales (QuantizerParams)
    /// 6. Non-default BlockCtxMap + compact block context map
    /// 7. Default DC cmap (ColorCorrelationParams)
    /// 8. Context tree for modular stream
    /// 9. LZ77 params (disabled or enabled with RLE config)
    /// 10. DC entropy code
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_dc_global(
        &self,
        params: &DistanceParams,
        num_dc_groups: usize,
        dc_code: &BuiltEntropyCode,
        noise_params: &Option<NoiseParams>,
        dc_lz77_params: Option<&crate::entropy_coding::lz77::Lz77Params>,
        block_ctx_map: &BlockCtxMap,
        learned_tree_tokens: Option<&[(u32, u32)]>,
        patches: Option<&super::patches::PatchesData>,
        num_extra_channels: usize,
        splines: Option<&super::splines::SplinesData>,
        dc_quant_custom: Option<[f32; 3]>,
        writer: &mut BitWriter,
        stop: Option<&dyn enough::Stop>,
        _race_header: bool,
    ) -> Result<()> {
        crate::error::check_stop(stop)?;
        #[cfg(feature = "debug-tokens")]
        let start_bits = writer.bits_written();

        // Write patches section before splines (JXL spec ordering in LfGlobal)
        if let Some(pd) = patches {
            #[cfg(feature = "trace-bitstream")]
            let patch_start = writer.bits_written();
            super::patches::encode_patches_section(pd, num_extra_channels, self.use_ans, writer)?;
            #[cfg(feature = "trace-bitstream")]
            {
                let patch_dict_bytes = (writer.bits_written() - patch_start).div_ceil(8);
                eprintln!(
                    "PATCHES: dict section = {} bytes ({} tokens)",
                    patch_dict_bytes,
                    pd.ref_positions.len() + pd.positions.len() * 3
                );
            }
        }

        // Write splines section (after patches, before noise)
        if let Some(sd) = splines {
            #[cfg(feature = "trace-bitstream")]
            eprintln!("SPLINES_SECTION: start at bit {}", writer.bits_written());
            super::splines::encode_splines_section(sd, writer)?;
            #[cfg(feature = "trace-bitstream")]
            eprintln!("SPLINES_SECTION: end at bit {}", writer.bits_written());
        }

        // Write noise parameters before dequant DC (decoder expects this order)
        if let Some(ref noise) = *noise_params {
            write_noise_params(noise, writer)?;
        }

        crate::f16::write_lf_quant(writer, dc_quant_custom)?;

        #[cfg(feature = "debug-tokens")]
        let after_dequant_dc = writer.bits_written();

        write_quant_scales(params.global_scale, params.quant_dc, writer)?;

        #[cfg(feature = "debug-tokens")]
        let after_quant = writer.bits_written();
        #[cfg(feature = "adaptive-rdo")]
        let allow_spec_default = self.adaptive_rdo
            && super::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive()
                .rate_model
                .spec_default_bcm_marker;
        #[cfg(not(feature = "adaptive-rdo"))]
        let allow_spec_default = false;
        write_frame_block_ctx_map_with_spec_default(block_ctx_map, allow_spec_default, writer)?;

        #[cfg(feature = "debug-tokens")]
        let after_block_ctx = writer.bits_written();

        if params.ytox_lf == 0 && params.ytob_lf == 0 {
            writer.write(1, 1)?; // default DC cmap
        } else {
            writer.write(1, 0)?; // non-default LfChannelCorrelation
            writer.write(2, 0)?; // color_factor = 84
            crate::f16::write_f16(0.0, writer)?; // base_correlation_x = 0.0
            crate::f16::write_f16(1.0, writer)?; // base_correlation_b = 1.0
            writer.write(8, (params.ytox_lf as i32 + 128) as u64)?;
            writer.write(8, (params.ytob_lf as i32 + 128) as u64)?;
        }

        // Write context tree for modular stream DC header
        let tree_code_params = super::context_tree::libjxl_tree_code_params(
            self.profile.entropy_codes_libjxl_parity,
            self.effort,
            self.profile.ans_histogram_strategy_vardct,
            self.profile.extra_dc_precision,
        );
        if let Some(tree_tokens) = learned_tree_tokens {
            let base = |writer: &mut BitWriter| {
                super::context_tree::write_learned_context_tree(
                    tree_tokens,
                    num_dc_groups,
                    writer,
                    tree_code_params,
                )
            };
            #[cfg(feature = "adaptive-rdo")]
            if _race_header && !tree_tokens.is_empty() {
                super::context_tree::write_raced_context_tree(
                    tree_tokens,
                    self.budget.as_ref(),
                    stop,
                    writer,
                )?;
            } else {
                base(writer)?;
            }
            #[cfg(not(feature = "adaptive-rdo"))]
            base(writer)?;
        } else {
            super::context_tree::write_context_tree(num_dc_groups, writer, tree_code_params)?;
        }

        #[cfg(feature = "debug-tokens")]
        let after_ctx_tree = writer.bits_written();

        // Write LZ77 params
        Self::write_lz77_header(dc_lz77_params, writer)?;

        #[cfg(feature = "debug-tokens")]
        let after_lz77 = writer.bits_written();

        // Write DC entropy code
        #[cfg(feature = "adaptive-rdo")]
        if let (true, BuiltEntropyCode::Ans(code)) = (_race_header, dc_code) {
            let map =
                crate::entropy_coding::encode::extraslow_refine::source_context_map(code, stop)?;
            let map = map.as_ref().map(|(bytes, bits)| (bytes.as_slice(), *bits));
            crate::entropy_coding::encode::write_entropy_code_ans_with_context_map(
                code, map, writer,
            )?;
        } else {
            self.write_entropy_code_header(dc_code, writer)?;
        }
        #[cfg(not(feature = "adaptive-rdo"))]
        self.write_entropy_code_header(dc_code, writer)?;

        #[cfg(feature = "debug-tokens")]
        {
            let after_dc_code = writer.bits_written();
            let total_bits = after_dc_code - start_bits;
            let bytes_before_pad = total_bits.div_ceil(8);
            debug_log!("DC_global detailed breakdown:");
            debug_log!("  dequant_dc: {} bits (1)", after_dequant_dc - start_bits);
            debug_log!("  quant_scales: {} bits", after_quant - after_dequant_dc);
            debug_log!(
                "  block_ctx_map: {} bits (1+16+map)",
                after_block_ctx - after_quant
            );
            debug_log!("  dc_cmap: 1 bit (default=1)");
            debug_log!(
                "  context_tree: {} bits",
                after_ctx_tree - after_block_ctx - 1
            );
            debug_log!("  lz77: {} bits", after_lz77 - after_ctx_tree);
            debug_log!("  dc_entropy_code: {} bits", after_dc_code - after_lz77);
            debug_log!(
                "  total bits: {}, bytes before pad: {}",
                total_bits,
                bytes_before_pad
            );
        }

        Ok(())
    }

    /// Write DC group section.
    ///
    /// For single-group images (≤256x256), dc_group_idx is 0 and covers the whole image.
    /// For multi-group images, each DC group covers a 256x256 block region (2048x2048 pixels).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_dc_group(
        &self,
        dc_group_idx: usize,
        quant_dc: &[Vec<Vec<i32>>; 3],
        xsize_blocks: usize,
        ysize_blocks: usize,
        xsize_dc_groups: usize,
        quant_field: &[u8],
        cfl_map: &CflMap,
        ac_strategy: &AcStrategyMap,
        sharpness_map: Option<&[u8]>,
        dc_code: &crate::entropy_coding::encode::EntropyCode,
        writer: &mut BitWriter,
    ) -> Result<()> {
        #[cfg(feature = "debug-tokens")]
        let start_bits = writer.bits_written();

        // Compute the block region for this DC group
        let dc_gx = dc_group_idx % xsize_dc_groups;
        let dc_gy = dc_group_idx / xsize_dc_groups;
        let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
        let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
        let end_bx = (start_bx + DC_GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
        let end_by = (start_by + DC_GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
        let region_xsize = end_bx - start_bx;
        let region_ysize = end_by - start_by;

        #[cfg(feature = "debug-tokens")]
        debug_log!(
            "DC_group {}: blocks ({},{}) to ({},{}) = {}x{}",
            dc_group_idx,
            start_bx,
            start_by,
            end_bx,
            end_by,
            region_xsize,
            region_ysize
        );

        // DC group header
        // W44-AUDIT-8 Phase 5: mirror libjxl `nl_dc` gate
        // (`enc_cache.cc:232-234`: `speed_tier < kFalcon` → 1 << 1 = 2).
        // Per-effort default lives on `EffortProfile::extra_dc_precision`.
        // The encoder-side DC quantization in `transform.rs` AND
        // reconstruction in `reconstruct.rs` are kept symmetric so the
        // emitted `quant_dc[c]` integers decode (via `mul = 1/(1<<n)`) to
        // the same float magnitude as the encoder sees during buttloop.
        let extra_dc_precision = self.profile.extra_dc_precision as u64;
        writer.write(2, extra_dc_precision)?;
        writer.write(4, 3)?; // use global tree, default wp, no transforms

        #[cfg(feature = "debug-tokens")]
        let after_header1 = writer.bits_written();

        // Write DC tokens using gradient predictor for this region only
        super::dc_coding::write_dc_tokens_region(
            quant_dc, start_bx, start_by, end_bx, end_by, dc_code, writer,
        )?;

        #[cfg(feature = "debug-tokens")]
        let after_dc_tokens = writer.bits_written();

        // AC metadata header - count first blocks (distinct transforms) in region
        let num_blocks = region_xsize * region_ysize;
        let mut num_ac_blocks = 0;
        for ry in start_by..end_by {
            for rx in start_bx..end_bx {
                if ac_strategy.is_first(rx, ry) {
                    num_ac_blocks += 1;
                }
            }
        }
        let nb_bits = ceil_log2_nonzero(num_blocks);
        if nb_bits != 0 {
            writer.write(nb_bits as usize, (num_ac_blocks - 1) as u64)?;
        }
        writer.write(4, 3)?; // use global tree, default wp, no transforms

        #[cfg(feature = "debug-tokens")]
        let after_header2 = writer.bits_written();

        // Write AC metadata tokens for this region only
        super::dc_coding::write_ac_metadata_tokens_region(
            region_xsize,
            region_ysize,
            quant_field,
            xsize_blocks,
            start_bx,
            start_by,
            cfl_map,
            ac_strategy,
            sharpness_map,
            dc_code,
            writer,
        )?;

        #[cfg(feature = "debug-tokens")]
        {
            let total = writer.bits_written() - start_bits;
            debug_log!("DC_group {} breakdown:", dc_group_idx);
            debug_log!("  header1: {} bits (2+4)", after_header1 - start_bits);
            debug_log!("  dc_tokens: {} bits", after_dc_tokens - after_header1);
            debug_log!(
                "  header2: {} bits (nb_bits+4)",
                after_header2 - after_dc_tokens
            );
            debug_log!(
                "  ac_metadata: {} bits",
                writer.bits_written() - after_header2
            );
            debug_log!(
                "  total: {} bits ({} bytes before pad)",
                total,
                total.div_ceil(8)
            );
        }

        Ok(())
    }

    /// Write AC global section.
    #[allow(clippy::too_many_arguments)]
    /// Write HfGlobal section.
    ///
    /// For progressive encoding (`ac_codes.len() > 1`), the decoder reads per-pass
    /// data: used_orders, coeff_orders, and histograms for each pass.
    /// The dequant matrices and num_histograms are written once (shared).
    pub(crate) fn write_ac_global(
        &self,
        num_groups: usize,
        ac_codes: &[BuiltEntropyCode],
        used_orders: u32,
        coeff_order_tokens: Option<&[Token]>,
        ac_lz77_params: &[Option<crate::entropy_coding::lz77::Lz77Params>],
        writer: &mut BitWriter,
    ) -> Result<()> {
        self.write_ac_global_with_tuning(
            num_groups,
            ac_codes,
            used_orders,
            coeff_order_tokens,
            ac_lz77_params,
            writer,
            false,
            None,
            u32::MAX,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_ac_global_with_tuning(
        &self,
        num_groups: usize,
        ac_codes: &[BuiltEntropyCode],
        used_orders: u32,
        coeff_order_tokens: Option<&[Token]>,
        ac_lz77_params: &[Option<crate::entropy_coding::lz77::Lz77Params>],
        writer: &mut BitWriter,
        hfglobal_parity: bool,
        custom_dequant: Option<&super::quant::CustomDequantTables>,
        active_slot_mask: u32,
        context_map_override: Option<(&[u8], usize)>,
    ) -> Result<()> {
        let single = [context_map_override];
        let overrides: &[Option<(&[u8], usize)>] = if context_map_override.is_some() {
            &single
        } else {
            &[]
        };
        self.write_ac_global_with_pass_maps(
            num_groups,
            ac_codes,
            used_orders,
            coeff_order_tokens,
            ac_lz77_params,
            writer,
            hfglobal_parity,
            custom_dequant,
            active_slot_mask,
            overrides,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn write_ac_global_with_pass_maps(
        &self,
        num_groups: usize,
        ac_codes: &[BuiltEntropyCode],
        used_orders: u32,
        coeff_order_tokens: Option<&[Token]>,
        ac_lz77_params: &[Option<crate::entropy_coding::lz77::Lz77Params>],
        writer: &mut BitWriter,
        hfglobal_parity: bool,
        custom_dequant: Option<&super::quant::CustomDequantTables>,
        active_slot_mask: u32,
        context_map_overrides: &[Option<(&[u8], usize)>],
    ) -> Result<()> {
        #[cfg(feature = "debug-tokens")]
        let start_bits = writer.bits_written();

        // W44-200: env-var-gated HfGlobal sub-section breakdown. Writes to
        // `JXL_W44_200_HFGLOBAL_DUMP=<file>` (separate from the main
        // section dump). Captures the bit counts for: quant header,
        // coeff_orders, lz77 header, entropy_code_header (cluster headers
        // + ANS histograms) per pass.
        let w44_200_hfg_dump: Option<String> = std::env::var("JXL_W44_200_HFGLOBAL_DUMP").ok();
        let w44_200_label: String =
            std::env::var("JXL_W44_200_LABEL").unwrap_or_else(|_| "unlabeled".into());
        let w44_200_start_bits = writer.bits_written();

        if let Some(custom) = custom_dequant {
            custom.write_to_bitstream_masked(active_slot_mask, writer)?;
        } else {
            writer.write(1, 1)?; // all default quant matrices
        }

        let num_histo_bits = ceil_log2_nonzero(num_groups);
        if num_histo_bits != 0 {
            writer.write(num_histo_bits as usize, 0)?;
        }
        let w44_200_after_quant_header_bits = writer.bits_written();

        // Per-pass: used_orders, coeff_orders, histograms
        let num_passes = ac_codes.len();
        for pass in 0..num_passes {
            let w44_200_pass_start_bits = writer.bits_written();
            // Write used_orders via u2S(0x5F, 0x13, 0x00, U(13))
            if used_orders == 0x5F {
                writer.write(2, 0)?; // selector 0 = 0x5F
            } else if used_orders == 0x13 {
                writer.write(2, 1)?; // selector 1 = 0x13
            } else if used_orders == 0 {
                writer.write(2, 2)?; // selector 2 = 0
            } else {
                writer.write(2, 3)?; // selector 3 = U(13)
                writer.write(13, used_orders as u64)?;
            }

            // Write permutation data if we have custom orders
            if let Some(tokens) = coeff_order_tokens.filter(|_| used_orders != 0) {
                let co_parity = self.profile.coeff_orders_libjxl_parity || hfglobal_parity;
                let use_ans = if co_parity {
                    // libjxl EncodeCoeffOrders uses default HistogramParams:
                    // the permutation stream is prefix-coded for small or
                    // singleton token streams, not effort-gated ANS.
                    !super::coeff_order::perm_stream_prefers_prefix(tokens)
                } else {
                    self.use_ans
                };
                super::coeff_order::build_and_write_coeff_orders(
                    tokens, use_ans, writer, co_parity,
                )?;
            }
            let w44_200_after_coeff_orders_bits = writer.bits_written();

            // Write LZ77 params for this pass
            Self::write_lz77_header(ac_lz77_params[pass].as_ref(), writer)?;
            let w44_200_after_lz77_bits = writer.bits_written();

            #[cfg(feature = "debug-tokens")]
            let before_ac_code = writer.bits_written();

            // Write entropy code for this pass
            let pass_map_override = context_map_overrides.get(pass).copied().flatten();
            if let (Some(map), BuiltEntropyCode::Ans(code)) = (pass_map_override, &ac_codes[pass]) {
                crate::entropy_coding::encode::write_entropy_code_ans_with_context_map(
                    code,
                    Some(map),
                    writer,
                )?;
            } else {
                self.write_entropy_code_header(&ac_codes[pass], writer)?;
            }
            let w44_200_after_entropy_header_bits = writer.bits_written();

            #[cfg(feature = "debug-tokens")]
            {
                let after_ac_code = writer.bits_written();
                debug_log!("AC_global pass {} breakdown:", pass);
                debug_log!("  header: {} bits", before_ac_code - start_bits);
                debug_log!(
                    "  ac_entropy_code: {} bits ({} contexts, {} histograms)",
                    after_ac_code - before_ac_code,
                    ac_codes[pass].num_contexts(),
                    ac_codes[pass].num_histograms()
                );
            }

            // W44-200 HfGlobal dump emission per pass.
            if let Some(path) = w44_200_hfg_dump.as_ref() {
                let new_file = !std::path::Path::new(path).exists();
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    use std::io::Write as _;
                    if new_file {
                        let _ = writeln!(
                            f,
                            "label\tnum_groups\tused_orders\tpass\t\
                             quant_header_bits\tused_orders_bits\tcoeff_orders_bits\t\
                             lz77_header_bits\tentropy_code_header_bits\t\
                             num_ac_contexts\tnum_ac_histograms\tlz77_enabled"
                        );
                    }
                    let _ = writeln!(
                        f,
                        "{label}\t{ng}\t0x{uo:x}\t{p}\t{qh}\t{uob}\t{cob}\t{lzb}\t{ehb}\t{nc}\t{nh}\t{lz}",
                        label = w44_200_label,
                        ng = num_groups,
                        uo = used_orders,
                        p = pass,
                        qh = w44_200_after_quant_header_bits - w44_200_start_bits,
                        // pass-local: used_orders bits (selector + optional payload)
                        uob = if used_orders == 0 || used_orders == 0x5F || used_orders == 0x13 {
                            2
                        } else {
                            15
                        },
                        cob = w44_200_after_coeff_orders_bits
                            - w44_200_pass_start_bits
                            - (if used_orders == 0 || used_orders == 0x5F || used_orders == 0x13 {
                                2
                            } else {
                                15
                            }),
                        lzb = w44_200_after_lz77_bits - w44_200_after_coeff_orders_bits,
                        ehb = w44_200_after_entropy_header_bits - w44_200_after_lz77_bits,
                        nc = ac_codes[pass].num_contexts(),
                        nh = ac_codes[pass].num_histograms(),
                        lz = ac_lz77_params[pass].is_some(),
                    );
                }
            }
        }

        Ok(())
    }

    /// Write AC group section.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_ac_group(
        &self,
        group_idx: usize,
        quant_ac: &[Vec<Vec<[i32; DCT_BLOCK_SIZE]>>; 3],
        nzeros: &[Vec<Vec<u8>>; 3],
        raw_nzeros: &[Vec<Vec<u16>>; 3],
        xsize_blocks: usize,
        ysize_blocks: usize,
        xsize_groups: usize,
        quant_field: &[u8],
        ac_strategy: &AcStrategyMap,
        block_ctx_map: &BlockCtxMap,
        ac_code: &crate::entropy_coding::encode::EntropyCode,
        writer: &mut BitWriter,
    ) -> Result<()> {
        #[cfg(feature = "debug-tokens")]
        let start_bits = writer.bits_written();

        // Compute block range for this group
        let group_x = group_idx % xsize_groups;
        let group_y = group_idx / xsize_groups;
        let start_bx = group_x * GROUP_DIM_IN_BLOCKS;
        let start_by = group_y * GROUP_DIM_IN_BLOCKS;
        let end_bx = (start_bx + GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
        let end_by = (start_by + GROUP_DIM_IN_BLOCKS).min(ysize_blocks);

        #[cfg(feature = "debug-tokens")]
        debug_log!(
            "AC group {}: blocks ({},{}) to ({},{})",
            group_idx,
            start_bx,
            start_by,
            end_bx,
            end_by
        );

        // Pre-allocate scratch buffer for multi-block coefficient assembly (max DCT128x128 = 16384)
        const MAX_BLOCK_SIZE: usize = 16384;
        let mut full_block_scratch = vec![0i32; MAX_BLOCK_SIZE];

        // Process blocks in row-major order, with channels interleaved per block
        // CRITICAL: libjxl-tiny loops: for block { for channel {Y,X,B} { tokenize } }
        // We must match this exact order!
        for by in start_by..end_by {
            for bx in start_bx..end_bx {
                // Skip non-first blocks of multi-block transforms
                if !ac_strategy.is_first(bx, by) {
                    continue;
                }

                let raw_strategy = ac_strategy.raw_strategy(bx, by);
                let covered_x = ac_strategy.covered_blocks_x(bx, by);
                let covered_y = ac_strategy.covered_blocks_y(bx, by);
                let covered_blocks = covered_x * covered_y;
                let size = covered_blocks * DCT_BLOCK_SIZE;
                let _strategy_code = ac_strategy.strategy_code(bx, by);

                // Process channels in order: Y (1), X (0), B (2)
                for &c in &[1usize, 0, 2] {
                    // Raw (unshifted) nzeros for bitstream token
                    let nz = raw_nzeros[c][by][bx];

                    // W44-76: env-var-gated per-block dump (zero overhead when env unset).
                    {
                        let qf_dump = quant_field[by * xsize_blocks + bx];
                        super::w44_76_dump::dump_block(bx, by, raw_strategy, c, nz, qf_dump);
                    }

                    // Predict nzeros from shifted neighbors (matches C++ PredictFromTopAndLeft)
                    let row_top = if by > start_by {
                        Some(nzeros[c][by - 1].as_slice())
                    } else {
                        None
                    };
                    let local_bx = bx - start_bx;
                    let predicted_nz = if local_bx == 0 {
                        match row_top {
                            Some(top) => top[bx] as i32,
                            None => 32,
                        }
                    } else {
                        predict_from_top_and_left(row_top, &nzeros[c][by], bx, 32)
                    };

                    if covered_blocks == 1 {
                        // DCT8/DCT4X8/DCT8X4: use existing single-block path
                        // Streaming path: no custom orders (requires two-pass)
                        // tokenize_ac_coefficients expects raw_strategy, not bitstream code
                        let strategy_code = ac_strategy.strategy_code(bx, by);
                        let qf_val = quant_field[by * xsize_blocks + bx] as u32;
                        let block_ctx = block_ctx_map.block_context(c, strategy_code, qf_val);
                        tokenize_ac_coefficients(
                            &quant_ac[c][by][bx],
                            raw_strategy,
                            nz,
                            predicted_nz,
                            block_ctx,
                            block_ctx_map.num_ctxs,
                            ac_code,
                            writer,
                            None,
                        )?;
                    } else {
                        // Multi-block: assemble contiguous coefficient buffer in flat layout.
                        // tokenize_ac_coefficients uses COEFF_ORDER which indexes into a flat
                        // cx*8 × cy*8 layout (stride = cx*8), not 8x8 block slots.
                        //
                        // NOTE: For rectangular transforms, cx >= cy after swap, so stride = cx * 8.
                        // covered_x may differ from cx for DCT16x8/DCT8x16.
                        let (cx, cy) = if covered_y > covered_x {
                            (covered_y, covered_x)
                        } else {
                            (covered_x, covered_y)
                        };
                        let transpose_slots = covered_y > covered_x;
                        let stride = cx * BLOCK_DIM;
                        let full_block = &mut full_block_scratch[..size];
                        // Nested loops eliminate per-element integer divisions
                        for coef_slot_y in 0..cy {
                            for pos_y in 0..BLOCK_DIM {
                                let y = coef_slot_y * BLOCK_DIM + pos_y;
                                for coef_slot_x in 0..cx {
                                    let (phys_row_off, phys_col_off) = if transpose_slots {
                                        (coef_slot_x, coef_slot_y)
                                    } else {
                                        (coef_slot_y, coef_slot_x)
                                    };
                                    let row = &quant_ac[c][by + phys_row_off][bx + phys_col_off];
                                    for pos_x in 0..BLOCK_DIM {
                                        let x = coef_slot_x * BLOCK_DIM + pos_x;
                                        full_block[y * stride + x] = row[pos_y * BLOCK_DIM + pos_x];
                                    }
                                }
                            }
                        }

                        #[cfg(feature = "debug-tokens")]
                        if raw_strategy == 4 && c == 1 && bx == 0 && by == 0 {
                            // Debug: count nonzeros in full_block for DCT32x32
                            let nz_count = full_block.iter().filter(|&&v| v != 0).count();
                            eprintln!(
                                "[DCT32x32 debug] full_block for Y at (0,0): {} nonzeros out of {}",
                                nz_count, size
                            );
                            if nz_count > 0 && nz_count <= 20 {
                                for (i, &v) in full_block.iter().enumerate() {
                                    if v != 0 {
                                        eprintln!("  [{:4}] = {}", i, v);
                                    }
                                }
                            }
                        }
                        // Streaming path: no custom orders
                        // tokenize_ac_coefficients expects raw_strategy, not bitstream code
                        let strategy_code_2 = ac_strategy.strategy_code(bx, by);
                        let qf_val = quant_field[by * xsize_blocks + bx] as u32;
                        let block_ctx = block_ctx_map.block_context(c, strategy_code_2, qf_val);
                        tokenize_ac_coefficients(
                            full_block,
                            raw_strategy,
                            nz,
                            predicted_nz,
                            block_ctx,
                            block_ctx_map.num_ctxs,
                            ac_code,
                            writer,
                            None,
                        )?;
                    }
                }
            }
        }

        #[cfg(feature = "debug-tokens")]
        {
            let total_bits = writer.bits_written() - start_bits;
            debug_log!(
                "AC_group {} breakdown: {} bits ({} bytes before pad)",
                group_idx,
                total_bits,
                total_bits.div_ceil(8)
            );
            // Show the raw bytes for comparison
            let bytes = writer.peek_bytes();
            let ac_start_byte = start_bits / 8;
            let ac_end_byte = writer.bits_written().div_ceil(8);
            if ac_end_byte <= bytes.len() && ac_start_byte < ac_end_byte {
                debug_log!(
                    "AC_group raw bytes: {:02x?}",
                    &bytes[ac_start_byte..ac_end_byte.min(ac_start_byte + 10)]
                );
            }
        }

        Ok(())
    }

    /// Two-pass encoding: collect all tokens, build optimal codes, write bitstream.
    #[allow(clippy::too_many_arguments)]
    /// Encode a single frame to an existing BitWriter (no file header).
    ///
    /// Used by `encode_animation()` to write individual frames after the file header
    /// has already been written. The `frame_options` control animation-specific fields
    /// (duration, is_last, have_animation).
    #[allow(dead_code)]
    pub(crate) fn encode_frame_to_writer(
        &self,
        width: usize,
        height: usize,
        linear_rgb: &[f32],
        extras: &[super::extras::VardctExtra<'_>],
        frame_options: &FrameOptions,
        writer: &mut BitWriter,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<[u32; 19]> {
        crate::error::check_stop(stop)?;
        if let Some(splines) = &self.splines {
            super::splines::validate_splines(splines)?;
            if !splines.is_empty() {
                return Err(crate::error::Error::InvalidInput(
                    "manual splines are not supported by the animation frame writer".into(),
                ));
            }
        }

        // Reuse the full encode pipeline from encode() but write to an existing writer.
        // This duplicates some setup from encode(), but keeps the code paths separate.
        let xsize_blocks = div_ceil(width, BLOCK_DIM);
        let ysize_blocks = div_ceil(height, BLOCK_DIM);
        let xsize_groups = div_ceil(width, GROUP_DIM);
        let ysize_groups = div_ceil(height, GROUP_DIM);
        let xsize_dc_groups = div_ceil(width, DC_GROUP_DIM);
        let ysize_dc_groups = div_ceil(height, DC_GROUP_DIM);
        let num_groups = xsize_groups * ysize_groups;
        let num_dc_groups = xsize_dc_groups * ysize_dc_groups;
        let padded_width = xsize_blocks * BLOCK_DIM;
        let padded_height = ysize_blocks * BLOCK_DIM;

        // Validate linear-RGB at intake. Mirrors the still-image entry point at
        // `vardct/encoder.rs:620-664`. The `forward_xyb` SIMD kernel uses
        // `mixed.max(0.0)` per channel, which silently coerces NaN to `0.0`
        // (IEEE-754 ordered max returns the non-NaN operand). That means a
        // caller-supplied NaN linear-RGB never reaches the XYB output. To
        // surface caller bugs (Error mode) or actively scrub them (Sanitize
        // mode) we must check / fix here, before forward_xyb runs.
        //
        // Without this scrub, float-input animation frames (RgbLinearF32,
        // RgbaLinearF32, GrayLinearF32, GrayAlphaLinearF32, …) carrying NaN /
        // ±Inf would silently encode wrong pixels — a divergence from the
        // still-image path where the same input would either error or sanitize.
        let sanitized_linear_rgb_storage: Option<alloc::vec::Vec<f32>> =
            match self.non_finite_action {
                crate::api::NonFiniteAction::Error => {
                    if !jxl_simd::is_finite_plane(linear_rgb) {
                        return Err(crate::error::Error::InvalidInput(
                            "non-finite (NaN / ±Inf) value detected in linear-RGB input. \
                             Use LossyConfig::with_non_finite_action(NonFiniteAction::Sanitize) \
                             to silently scrub non-finite values to 0.0 instead."
                                .into(),
                        ));
                    }
                    None
                }
                crate::api::NonFiniteAction::Sanitize => {
                    let mut owned: alloc::vec::Vec<f32> = linear_rgb.to_vec();
                    let _ = jxl_simd::sanitize_finite(&mut owned);
                    Some(owned)
                }
            };
        let linear_rgb: &[f32] = sanitized_linear_rgb_storage
            .as_deref()
            .unwrap_or(linear_rgb);

        let (mut xyb_x, mut xyb_y, mut xyb_b) = self.convert_to_xyb_padded(
            width,
            height,
            padded_width,
            padded_height,
            linear_rgb,
            stop,
        )?;
        let mut metric_source = super::encoder::LinearSource::Borrowed(linear_rgb);
        let _metric_source_guard = if self.needs_metric_reference() {
            Some(
                metric_source
                    .prepare_metric_reference(self.color_encoding.as_ref(), self.budget.as_ref())?,
            )
        } else {
            None
        };
        #[cfg(any(
            feature = "butteraugli-loop",
            feature = "ssim2-loop",
            feature = "zensim-loop"
        ))]
        let linear_rgb = metric_source.slice();

        // Defense-in-depth XYB scan. Mirrors `vardct/encoder.rs:675`. Catches
        // downstream-bug non-finite values that should never appear on the
        // encode-fresh path because forward_xyb is finite-output-for-finite-input.
        super::encoder::validate_xyb_planes(
            self.non_finite_action,
            &mut xyb_x,
            &mut xyb_y,
            &mut xyb_b,
        )?;

        // Strict Libjxl only: snapshot the opsin planes here — the
        // equivalent of libjxl's `orig_opsin` copy before
        // `LossyFrameHeuristics` (enc_frame.cc "Save pre-Gaborish
        // opsin"), consumed by `compute_epf_sharpness` below. Mirrors
        // the still-image path in vardct/encoder.rs.
        let epf_orig_opsin: Option<[Vec<f32>; 3]> = if self.profile.epf_sharpness_pre_gab_libjxl {
            Some([xyb_x.clone(), xyb_y.clone(), xyb_b.clone()])
        } else {
            None
        };

        // Noise parameters. Four sources, in priority order — mirrors the
        // still-image entry point at `vardct/encoder.rs:677-737` (libjxl
        // `enc_frame.cc:680-689`). The animation path was previously only
        // wired for `enable_noise`, silently dropping `photon_noise_iso`
        // (caller-supplied ISO grain) and `manual_noise_lut` (caller-supplied
        // 8-point LUT) — divergence from the still-image path.
        // 1. `photon_noise_iso`: caller-supplied ISO value, bypasses
        //    content estimation. Matches libjxl --photon_noise.
        // 2. `manual_noise_lut`: caller-supplied 8-point LUT. Bypasses
        //    everything else.
        // 3. `enable_noise` + content estimation: scan flat patches,
        //    fit an 8-point LUT via SCG optimisation. Optional Wiener
        //    denoise pre-filter follows.
        // 4. None of the above: no noise synthesis.
        let noise_params = if let Some(iso) = self.photon_noise_iso
            && iso > 0.0
        {
            // The decoder regenerates noise during rendering from the
            // 10-bit-per-point LUT; the encoder just emits the LUT
            // here. No content estimation, no denoise pre-filter — we
            // *add* synthetic grain, not preserve real noise.
            let params = super::noise::simulate_photon_noise(width, height, iso);
            if params.has_any() { Some(params) } else { None }
        } else if let Some(lut) = self.manual_noise_lut {
            // Caller-supplied LUT — clamp to the encodable range
            // [0, NOISE_LUT_MAX ≈ 0.9995] so write_noise_params can't
            // panic on the 10-bit-quantise debug_assert. has_any()
            // gates trivial all-zero LUTs out.
            let mut params = super::noise::NoiseParams::default();
            for (dst, src) in params.lut.iter_mut().zip(lut.iter()) {
                *dst = src.clamp(0.0, 0.9995);
            }
            if params.has_any() { Some(params) } else { None }
        } else if self.enable_noise {
            let quality_coef = super::noise::noise_quality_coef(self.distance);
            let params = super::noise::estimate_noise_params(
                &xyb_x,
                &xyb_y,
                &xyb_b,
                padded_width,
                padded_height,
                quality_coef,
            );
            if self.enable_denoise
                && let Some(ref p) = params
            {
                super::noise::denoise_xyb(
                    &mut xyb_x,
                    &mut xyb_y,
                    &mut xyb_b,
                    padded_width,
                    padded_height,
                    p,
                    quality_coef,
                );
            }
            params
        } else {
            None
        };

        // Detect and subtract patches on PRE-gaborish XYB. Mirrors the
        // still-image path at `vardct/encoder.rs:739-771`. Patches work in
        // the XYB domain: detect repeated rectangular elements, store unique
        // patterns in a reference frame, subtract from the image. Without
        // this, animation frames carrying screenshot/UI content (text glyphs,
        // icons, repeated buttons) emit the same template once per occurrence
        // — for typical UI-heavy GIF/APNG-style content this is a 30-50%
        // size penalty vs. the still-image path.
        //
        // Detection runs on PRE-gaborish XYB to match libjxl: the decoder
        // pipeline is IDCT → gaborish → EPF → patches add-back, so the
        // encoder must subtract patterns from the same XYB the decoder will
        // reconstruct (see `~/work/jxl-efforts/libjxl/lib/jxl/dec_cache.cc`
        // line 148-194 and the gpu encoder finding documented in
        // `MEMORY.md::screenshot_patches_landed_2026-05-15`).
        //
        // Cost-benefit gate is the same as the still-image path: only
        // applied in `EncoderMode::Experimental`. Reference mode follows
        // libjxl and uses patches unconditionally when detected.
        //
        // Distance-aware kMinPeak (W3-1 / commit 4fb0f52): libjxl
        // parity (=2) below d=1.0, W2-5 chunk 1 relaxation (=1) at
        // d>=1.0. See `vardct/encoder.rs::encode_inner` for why
        // RFC#45 chunk 3's per-patch gate does NOT lower this.
        let min_peak = if self.distance < 1.0 { 2 } else { 1 };
        // RFC#45 pick #5 chunk 3 per-patch cost gate — mirrors
        // `vardct/encoder.rs::encode_inner` (see comment there).
        // A dictionary occupies slot three before the main frame is decoded.
        // Preserve a caller's color source instead of overwriting it with a
        // pre-transform dictionary (Part 1 F.2). Still-image and nonconflicting
        // animation patch candidates retain their existing selection.
        let mut patches_data = if self.enable_patches && !frame_options.may_reference_color_slot(3)
        {
            super::patches::find_and_build_with_per_patch_gate(
                [&xyb_x, &xyb_y, &xyb_b],
                width,
                height,
                padded_width,
                min_peak,
                Some(self.distance),
                self.use_ans,
                self.budget.as_ref(),
            )?
        } else {
            None
        };
        if matches!(self.encoder_mode, crate::api::EncoderMode::Experimental)
            && let Some(ref pd) = patches_data
            && !pd.is_cost_effective(self.distance, self.use_ans)
        {
            patches_data = None;
        }
        // Quantize ref_image so subtract/add use the same values the decoder
        // will reconstruct.
        if let Some(ref mut pd) = patches_data {
            pd.quantize_ref_image();
        }
        if let Some(ref pd) = patches_data {
            let mut xyb = [
                core::mem::take(&mut xyb_x),
                core::mem::take(&mut xyb_y),
                core::mem::take(&mut xyb_b),
            ];
            super::patches::subtract_patches(&mut xyb, padded_width, pd);
            let [x, y, b] = xyb;
            xyb_x = x;
            xyb_y = y;
            xyb_b = b;
        }

        let (chromacity_x, chromacity_b) = if self.profile.chromacity_adjustment {
            let pixel_stats = super::frame::PixelStatsForChromacityAdjustment::calc(
                &xyb_x,
                &xyb_y,
                &xyb_b,
                padded_width,
                padded_height,
            );
            (
                pixel_stats.how_much_is_x_channel_pixelized(),
                pixel_stats.how_much_is_b_channel_pixelized(),
            )
        } else {
            (0, 0)
        };

        // Compute adaptive per-block quantization field and masking on
        // PRE-gaborish XYB. libjxl computes InitialQuantField BEFORE
        // GaborishInverse (`enc_heuristics.cc:1117-1142`, comment:
        // "relies on pre-gaborish values"). Gaborish sharpening inflates
        // gradients which inflates masking → smaller quant values →
        // finer quantization → more bits.
        //
        // When gaborish is off, scale distance by 0.62 for the quant
        // field (matches libjxl `enc_heuristics.cc:1119`).
        //
        // Mirror of still-image ordering at vardct/encoder.rs:866 and
        // vardct/precomputed.rs:360. Previously this path applied
        // gaborish_inverse BEFORE compute_quant_field_float_with_budget,
        // matching neither libjxl nor our other still-image entry points.
        let distance_for_iqf = if self.enable_gaborish {
            self.distance
        } else {
            self.distance * 0.62
        };

        let (mut quant_field_float, masking) =
            super::adaptive_quant::compute_quant_field_float_with_budget(
                &xyb_x,
                &xyb_y,
                &xyb_b,
                padded_width,
                padded_height,
                xsize_blocks,
                ysize_blocks,
                distance_for_iqf,
                self.profile.k_ac_quant,
                self.budget.as_ref(),
            )?;

        let mut params = match self.original_distance {
            Some(orig) if orig > self.distance => {
                DistanceParams::compute_for_profile_with_original(
                    self.distance,
                    orig,
                    &self.profile,
                )
            }
            _ => DistanceParams::compute_for_profile(self.distance, &self.profile),
        };
        if let Some(rescale) = self.quant_ac_rescale {
            params.apply_quant_ac_rescale(rescale);
        }
        // libjxl --epf override: when the caller pinned a level, it wins
        // over the distance-derived `epf_iters` (enc_frame.cc:284-285).
        self.apply_epf_level_override(&mut params);
        if self.profile.chromacity_adjustment {
            params.apply_chromacity_adjustment(chromacity_x, chromacity_b);
        }

        let mut quant_field =
            super::adaptive_quant::quantize_quant_field(&quant_field_float, params.inv_scale);

        // Compute per-pixel mask for pixel-domain loss on PRE-gaborish XYB
        // (matches libjxl `InitialQuantField` which produces
        // `initial_quant_masking1x1` before `GaborishInverse`).
        //
        // W38-2 [`crate::api::PixelLossDispatch`] gate (mirrors the
        // still-image path at `vardct/encoder.rs::encode_inner`):
        //   * `AlwaysOff`  → skip mask1x1 (loss term disabled).
        //   * `AlwaysOn`   → default; byte-identical to historical.
        //   * `Auto`       → drop mask when `median(mask1x1) > 80`
        //                    (smooth content; AC-strategy search
        //                    falls back to coefficient-domain entropy).
        let pld_force_off = matches!(
            self.pixel_loss_dispatch,
            crate::api::PixelLossDispatch::AlwaysOff
        );
        let mask1x1 = if self.ac_strategy_enabled && self.pixel_domain_loss && !pld_force_off {
            // W45-RECON part 5: strict parity routes mask1x1 through the
            // libjxl-exact path (exact `ln_1p` + mirror-border
            // `Symmetric5`); all other strategies keep the calibrated
            // fast_log2f + clamp kernel byte-identically.
            let m = if self.profile.gaborish_libjxl_kernel {
                super::adaptive_quant::compute_mask1x1_libjxl_exact(
                    &xyb_y,
                    padded_width,
                    padded_height,
                    self.budget.as_ref(),
                )?
            } else {
                super::adaptive_quant::compute_mask1x1_with_budget(
                    &xyb_y,
                    padded_width,
                    padded_height,
                    self.budget.as_ref(),
                )?
            };
            if matches!(
                self.pixel_loss_dispatch,
                crate::api::PixelLossDispatch::Auto
            ) && super::encoder::pixel_loss_auto_should_skip(
                &m,
                padded_width,
                width,
                height,
                self.budget.as_ref(),
            )? {
                None
            } else {
                Some(m)
            }
        } else {
            None
        };

        // Apply gaborish inverse (5x5 sharpening) AFTER quant_field /
        // mask1x1 (computed on pre-gaborish XYB), but BEFORE CfL and AC
        // strategy. This matches libjxl `enc_heuristics.cc:1117-1142`
        // and the still-image paths at vardct/encoder.rs:973 and
        // vardct/precomputed.rs:403.
        if self.enable_gaborish {
            super::gaborish::gaborish_inverse_maybe_adaptive(
                &mut xyb_x,
                &mut xyb_y,
                &mut xyb_b,
                (padded_width, padded_height),
                self.enable_adaptive_gaborish,
                self.profile.gaborish_libjxl_kernel,
                self.budget.as_ref(),
            )?;
        }

        // W44-AUDIT-5 Phase 3: same per-image dispatch as the still-image
        // path. Today `zenanalyze_proxies` is always `None` on the
        // animation/streaming paths (per W44-91), so this is a no-op
        // structural change today — composed value reduces to
        // `self.profile.cfl_newton_libjxl_parity`. Wired now for parity
        // when a future commit populates proxies on per-animation-frame
        // inputs.
        let anim_p3_force_libjxl_parity =
            super::encoder::w44_audit_5_p3_force_libjxl_parity_for_screenshot(
                &self.profile,
                self.zenanalyze_proxies.as_ref(),
            );
        let anim_cfl_newton_libjxl_parity_effective =
            self.profile.cfl_newton_libjxl_parity || anim_p3_force_libjxl_parity;
        let mut cfl_map = if self.cfl_enabled && self.profile.cfl_pass1 {
            super::chroma_from_luma::compute_cfl_map(
                &xyb_x,
                &xyb_y,
                &xyb_b,
                padded_width,
                padded_height,
                xsize_blocks,
                ysize_blocks,
                self.profile.cfl_newton,
                self.profile.cfl_newton_eps,
                self.profile.cfl_newton_max_iters,
                // W44-184 / W44-AUDIT-5 Phase 3: composed effective parity
                // value — Phase 3 forces libjxl_parity ON for M3>=80
                // screenshot-class images. Pass 1 in this branch invokes
                // Newton when `cfl_newton` is true (animation default at
                // e>=7), so the bool actively governs the SIMD code path
                // here for both EncoderStrategy::Libjxl and Phase-3-
                // admitted screenshot frames on Zenjxl/Aggressive.
                anim_cfl_newton_libjxl_parity_effective,
                // W44-AUDIT-5 Phase 2 (Mode C): same propagation pattern
                // as the still-image path. Animation frames produced by
                // Zenjxl / Aggressive will use the hybrid Newton
                // (libjxl math + LS warm-start) per the default-flip.
                self.profile.cfl_newton_libjxl_math_with_ls_warm_start,
            )
        } else {
            CflMap::zeros(
                div_ceil(xsize_blocks, TILE_DIM_IN_BLOCKS),
                div_ceil(ysize_blocks, TILE_DIM_IN_BLOCKS),
            )
        };

        // W22-1 / W44-29 / W44-65+W44-68 content-aware AC-strategy-search
        // profile gates. Mirrors the still-image path at
        // `vardct/encoder.rs::encode` so the animation path produces
        // bitstreams equivalent to a single-frame still encode. Pre-fix
        // this call passed `&self.profile` directly, bypassing every
        // content-aware dispatcher and producing a >700-byte divergence
        // vs the still path on screenshot-class content (caught by
        // `test_animation_lossy_runs_cfl_pass_2`).
        //
        // Originally extracted in W44-70 (`d2396131`, sibling branch
        // never merged) and re-introduced in W44-137 on top of the
        // W44-129/130 `resolved_improvements` path. See
        // [`super::encoder::VarDctEncoder::compute_profile_for_search`]
        // for the gate cascade.
        let mask1x1_median_for_search = mask1x1
            .as_deref()
            .map(|m| {
                super::encoder::median_mask1x1(m, padded_width, width, height, self.budget.as_ref())
            })
            .transpose()?;
        // W44-151: also compute mask1x1 p25 for the new mask_p25 >= 85
        // admission branch in the W44-29 outer gate. Same None-semantics
        // (mask1x1 unavailable → gate degrades to off).
        let mask1x1_p25_for_search = mask1x1
            .as_deref()
            .map(|m| {
                super::encoder::percentile_mask1x1(
                    m,
                    padded_width,
                    width,
                    height,
                    0.25,
                    self.budget.as_ref(),
                )
            })
            .transpose()?;
        let profile_for_search =
            self.compute_profile_for_search(mask1x1_median_for_search, mask1x1_p25_for_search);
        let active_profile_for_search = profile_for_search.as_ref().unwrap_or(&self.profile);

        // `ac_strategy` may be refined by the zensim loop below, which
        // splits large transforms with high perceptual error. The `mut`
        // is unused when the `zensim-loop` cargo feature is disabled.
        // W44-AUDIT-9 / SA-G Fix C: substitute zero cmap for SEARCH only
        // when the active profile says so (Libjxl strategy default).
        // The emitted `cfl_map` stays Newton-derived. See encoder.rs
        // equivalent site for the full rationale.
        let zero_cfl_map_for_search;
        let cfl_map_for_search: &super::chroma_from_luma::CflMap = if active_profile_for_search
            .cfl_zero_for_search
        {
            zero_cfl_map_for_search =
                super::chroma_from_luma::CflMap::zeros(cfl_map.xsize_tiles, cfl_map.ysize_tiles);
            &zero_cfl_map_for_search
        } else {
            &cfl_map
        };
        #[cfg_attr(not(feature = "zensim-loop"), allow(unused_mut))]
        let mut ac_strategy = if let Some(forced) = self.force_strategy {
            super::encoder::force_strategy_map(xsize_blocks, ysize_blocks, forced)
        } else if !self.ac_strategy_enabled {
            AcStrategyMap::new_dct8(xsize_blocks, ysize_blocks)
        } else {
            super::ac_strategy::compute_ac_strategy(
                &xyb_x,
                &xyb_y,
                &xyb_b,
                padded_width,
                padded_height,
                xsize_blocks,
                ysize_blocks,
                self.distance,
                &quant_field_float,
                &masking,
                cfl_map_for_search,
                mask1x1.as_deref(),
                padded_width,
                active_profile_for_search,
            )
        };

        // W44-232: float-adjust then re-integerize covered cells — libjxl's
        // AdjustQuantField → SetQuantFieldRect order. The previous u8-space
        // adjust double-rounded (±1 raw-quant flips on large blocks).
        super::ac_strategy::adjust_quant_field_float_with_distance(
            &ac_strategy,
            &mut quant_field_float,
            self.distance,
        );
        super::ac_strategy::requantize_multiblock_from_float(
            &ac_strategy,
            &quant_field_float,
            &mut quant_field,
            params.inv_scale,
        );

        // CfL pass 2: recompute CfL map using actual AC strategies and per-block
        // quantization weighting. Uses the same FindBestMultiplier as pass 1 but
        // with strategy-specific DCTs and quant-weighted coefficients.
        // Gated at effort >= 7 (speed_tier <= kSquirrel) matching libjxl.
        //
        // ORDERING: CfL pass 2 must run BEFORE the butteraugli loop so the
        // loop's internal recon and the shipped bitstream both see the same
        // post-pass-2 cfl_map. Mirrors libjxl `enc_heuristics.cc:1190-1193`
        // (CfL2) → `:1250-1252` (FindBestQuantizer/buttloop) and the
        // still-image fix in commit d5e55c8a (drift investigation chunk-3,
        // 2026-05-15). Pre-fix the animation path skipped pass-2 entirely
        // even when `profile.cfl_two_pass` was true, so the shipped cfl_map
        // diverged from the still-image path's by the same per-block
        // refinement libjxl applies in `enc_heuristics.cc::CfL2`.
        if self.profile.cfl_two_pass && self.cfl_enabled {
            super::chroma_from_luma::refine_cfl_map(
                &mut cfl_map,
                &xyb_x,
                &xyb_y,
                &xyb_b,
                padded_width,
                xsize_blocks,
                ysize_blocks,
                &ac_strategy,
                &quant_field,
                params.scale,
                self.profile.cfl_newton,
                self.profile.cfl_newton_eps,
                self.profile.cfl_newton_max_iters,
                // W44-184 / W44-AUDIT-5 Phase 3: same composed value as
                // Pass-1 above. Pass-2 IS the libjxl Newton site (W44-182
                // dump measurement; W44-183 falsification); Phase 3
                // elevates per-image M3>=80 screenshot frames to the
                // `x=0` start path.
                anim_cfl_newton_libjxl_parity_effective,
                // W44-AUDIT-5 Phase 2 (Mode C): same plumbing as the
                // still-image Pass-2 call. Engages the hybrid Newton
                // (libjxl math + LS warm-start) for animation frames
                // under Zenjxl / Aggressive.
                self.profile.cfl_newton_libjxl_math_with_ls_warm_start,
                // #74 task #10: keep-best Pass-2 guard — same profile value as
                // the still-image path so animation frames stay consistent.
                self.profile.cfl_keep_best,
                // W45-RECON part 15: libjxl `ComputeScaledDCT` pass
                // order — same profile value as the still-image path.
                self.profile.dct_pass_order_libjxl,
                None,
            );
        }

        // Quantization loops: iteratively refine quant_field using perceptual
        // distance feedback. Butteraugli, ssim2 and zensim loops can stack:
        // butteraugli handles global convergence, ssim2 adds SSIM-aware spatial
        // fine-tuning, zensim refines AC strategy by splitting large transforms
        // with high perceptual error. Mirrors the still-image path at
        // `vardct/encoder.rs:1178-1259`. Pre-fix the animation path only honoured
        // `butteraugli_iters` — `ssim2_iters` and `zensim_iters` were silently
        // dropped. All three are wired through `encode_animation_lossy` to
        // `enc.{butteraugli,ssim2,zensim}_iters` (api.rs:6065-6076) so the
        // bug was a divergence between the wiring layer and the encoder body.
        #[cfg(feature = "butteraugli-loop")]
        if self.butteraugli_iters > 0 {
            let initial_qf_float = quant_field_float.clone();
            // W43-3 chunk 1 mirror of the still-image dispatch in
            // `vardct/encoder.rs`: HdrLoss::Ssim2 routes the
            // butteraugli_iters budget through ssim2_refine_quant_field.
            // Default HdrLoss::Auto resolves to Butteraugli on SDR
            // (animation hash-lock fixtures stay byte-identical).
            if let Err(e) = super::hdr_metrics::validate_loss(self.hdr_loss) {
                return Err(crate::error::Error::NotImplemented(alloc::format!(
                    "HDR loss dispatch (animation): {e} (selected: {})",
                    self.hdr_loss.as_str()
                )));
            }
            let resolved_loss = self.hdr_loss.resolve(None);
            let _ = resolved_loss;

            #[cfg(feature = "ssim2-loop")]
            let take_ssim2_path = matches!(resolved_loss, super::hdr_metrics::HdrLoss::Ssim2);
            #[cfg(not(feature = "ssim2-loop"))]
            let take_ssim2_path = false;

            if take_ssim2_path {
                #[cfg(feature = "ssim2-loop")]
                {
                    params = self.ssim2_refine_quant_field_with_iters(
                        self.butteraugli_iters,
                        linear_rgb,
                        width,
                        height,
                        &xyb_x,
                        &xyb_y,
                        &xyb_b,
                        padded_width,
                        padded_height,
                        xsize_blocks,
                        ysize_blocks,
                        &params,
                        &mut quant_field,
                        &mut quant_field_float,
                        &initial_qf_float,
                        &cfl_map,
                        &ac_strategy,
                        patches_data.as_ref(),
                        None, // No splines in animation frames
                    )?;
                }
            } else {
                // W39-2 (WF3 fix): animation frames pass `false` (photo
                // class) as the screenshot classifier hint. Animations are
                // overwhelmingly photo / video content; the W22-1
                // `median(mask1x1)` discriminator is fitted to still-image
                // screenshots (UI / text / terminal) and is not validated
                // on animation inputs. Hash-locked animation fixtures stay
                // byte-identical with `false`. If a screenshot-class
                // animation case appears in the wild, extend here using
                // the same `median(mask1x1) > SCREENSHOT_MEDIAN_THRESHOLD`
                // gate as the still-image call site in `encoder.rs`.
                params = self.butteraugli_refine_quant_field(
                    linear_rgb,
                    width,
                    height,
                    &xyb_x,
                    &xyb_y,
                    &xyb_b,
                    padded_width,
                    padded_height,
                    xsize_blocks,
                    ysize_blocks,
                    &params,
                    &mut quant_field,
                    &mut quant_field_float,
                    &initial_qf_float,
                    &cfl_map,
                    &ac_strategy,
                    patches_data.as_ref(),
                    None,  // No splines in animation frames
                    false, // is_screenshot: see comment above
                    // W44-117: animation frames don't precompute
                    // mask1x1 in this path; fall back to the legacy
                    // uniform-4 sharpness seed (byte-identical to
                    // pre-W44-117 animation hash-locks).
                    None,
                    // W44-168: animation frames don't make sense for
                    // the per-image content-aware iter dispatch (the
                    // proxies are computed per-still-image at API
                    // entry, not per-frame). `None` → use the
                    // encoder's fixed `self.butteraugli_iters` for
                    // byte-identical pre-W44-168 animation behaviour.
                    None,
                    // No Stop token on the animation frame path.
                    None,
                )?;
            }
        }

        // SSIM2 quantization loop: alternative to butteraugli using SSIM2 +
        // per-block RMSE. Same structure as butteraugli loop but faster per
        // iteration. Mirrors `vardct/encoder.rs:1208-1232`.
        #[cfg(feature = "ssim2-loop")]
        if self.ssim2_iters > 0 {
            let initial_qf_float = quant_field_float.clone();
            params = self.ssim2_refine_quant_field(
                linear_rgb,
                width,
                height,
                &xyb_x,
                &xyb_y,
                &xyb_b,
                padded_width,
                padded_height,
                xsize_blocks,
                ysize_blocks,
                &params,
                &mut quant_field,
                &mut quant_field_float,
                &initial_qf_float,
                &cfl_map,
                &ac_strategy,
                patches_data.as_ref(),
                None, // No splines in animation frames
            )?;
        }

        // Zensim quantization loop: uses zensim psychovisual metric +
        // per-pixel diffmap. Also refines AC strategy by splitting large
        // transforms with high perceptual error (hence `&mut ac_strategy`).
        // Mirrors `vardct/encoder.rs:1234-1259`.
        #[cfg(feature = "zensim-loop")]
        if self.zensim_iters > 0 {
            let initial_qf_float = quant_field_float.clone();
            params = self.zensim_refine_quant_field(
                linear_rgb,
                width,
                height,
                &xyb_x,
                &xyb_y,
                &xyb_b,
                padded_width,
                padded_height,
                xsize_blocks,
                ysize_blocks,
                &params,
                &mut quant_field,
                &mut quant_field_float,
                &initial_qf_float,
                &cfl_map,
                &mut ac_strategy,
                patches_data.as_ref(),
                None, // No splines in animation frames
            )?;
        }

        crate::error::check_stop(stop)?;
        let mut transform_out = self.transform_and_quantize(
            &xyb_x,
            &xyb_y,
            &xyb_b,
            padded_width,
            xsize_blocks,
            ysize_blocks,
            &params,
            &mut quant_field,
            &cfl_map,
            &ac_strategy,
            stop,
        )?;

        // W44-AUDIT-8 Phase 7: same libjxl nl_dc QuantizeWP shape the
        // still-image paths apply (encoder.rs encode_inner +
        // encode_from_precomputed_inner). libjxl runs AddVarDCTDC for
        // every VarDCT frame — animation included — so skipping it here
        // would re-open a still-vs-animation byte divergence (caught by
        // `test_animation_lossy_runs_cfl_pass_2`'s consistency gate).
        if self.profile.use_libjxl_wp_dc_quant
            || (std::env::var_os("JXL_W44_AUDIT_8_P6_FORCE_QUANTIZE_WP").is_some()
                && self.profile.effort <= 7)
        {
            super::quantize_wp::requantize_dc_group(
                &mut transform_out.quant_dc,
                &transform_out.float_dc,
                xsize_blocks,
                0,
                0,
                xsize_blocks,
                ysize_blocks,
                params.scale_dc,
                params.extra_dc_precision,
                self.uses_gradient_dc_quantization(),
                self.reference_dc_y_factor(&params),
            );
        }

        let sharpness_map =
            if params.epf_iters > 0 && self.distance >= 0.5 && self.profile.epf_dynamic_sharpness {
                match self.epf_dispatch {
                    crate::api::EpfDispatch::AlwaysDefault => Some(
                        super::epf::uniform_default_sharpness_map(xsize_blocks, ysize_blocks),
                    ),
                    crate::api::EpfDispatch::Auto | crate::api::EpfDispatch::AlwaysSelect => {
                        let mask = match mask1x1 {
                            Some(m) => m,
                            None => {
                                if self.profile.gaborish_libjxl_kernel {
                                    super::adaptive_quant::compute_mask1x1_libjxl_exact(
                                        &xyb_y,
                                        padded_width,
                                        padded_height,
                                        self.budget.as_ref(),
                                    )?
                                } else {
                                    super::adaptive_quant::compute_mask1x1_with_budget(
                                        &xyb_y,
                                        padded_width,
                                        padded_height,
                                        self.budget.as_ref(),
                                    )?
                                }
                            }
                        };
                        if matches!(self.epf_dispatch, crate::api::EpfDispatch::Auto)
                            && super::epf::mask1x1_is_smooth_enough_to_skip_sharpness(&mask)
                        {
                            Some(super::epf::uniform_default_sharpness_map(
                                xsize_blocks,
                                ysize_blocks,
                            ))
                        } else {
                            Some(super::epf::compute_epf_sharpness(
                                match &epf_orig_opsin {
                                    Some([x, y, b]) => [x.as_slice(), y.as_slice(), b.as_slice()],
                                    None => [&xyb_x, &xyb_y, &xyb_b],
                                },
                                &transform_out.quant_dc,
                                &transform_out.quant_ac,
                                &quant_field,
                                &mask,
                                &params,
                                &cfl_map,
                                &ac_strategy,
                                self.enable_gaborish,
                                xsize_blocks,
                                ysize_blocks,
                                self.budget.as_ref(),
                                params.dc_adaptive_smoothing(
                                    self.resolved_improvements.dc_adaptive_smoothing,
                                ),
                                self.profile.quant_weights_libjxl,
                                self.profile.dct_pass_order_libjxl,
                            )?)
                        }
                    }
                }
            } else {
                None
            };

        let strategy_counts = ac_strategy.strategy_histogram();

        // If patches were detected, write the reference frame BEFORE the
        // main per-animation-frame VarDCT frame. The reference frame is a
        // modular FrameType::ReferenceOnly frame that stores unique patch
        // templates in the file's `save_as_reference` slot. The main frame
        // then references it via the patches block in LfGlobal.
        //
        // Mirrors the ordering in `encode_two_pass` (still-image entry
        // point) at the patches branch around line 1592 — but that path
        // also writes the file header itself. The animation entry point
        // finalizes the common file header after the per-frame loop;
        // this writer emits only the reference and regular frame payloads.
        if let Some(ref pd) = patches_data {
            super::patches::encode_reference_frame(
                pd,
                self.distance,
                self.use_ans,
                self.profile.patch_ref_tree_learning,
                &extras.iter().map(|e| e.info.dim_shift).collect::<Vec<_>>(),
                writer,
                self.budget.as_ref(),
            )?;
            writer.zero_pad_to_byte();
        }

        Self::note_dc_modular_width(&self.force_modular_32bit, &transform_out.quant_dc);
        self.encode_two_pass_to_writer(
            &PreparedVarDctFrame {
                width,
                height,
                xsize_blocks,
                ysize_blocks,
                xsize_groups,
                ysize_groups,
                xsize_dc_groups,
                num_groups,
                num_dc_groups,
                params: &params,
                quant_dc: &transform_out.quant_dc,
                quant_ac: &transform_out.quant_ac,
                nzeros: &transform_out.nzeros,
                raw_nzeros: &transform_out.raw_nzeros,
                quant_field: &quant_field,
                cfl_map: &cfl_map,
                ac_strategy: &ac_strategy,
                noise_params: &noise_params,
                sharpness_map: sharpness_map.as_deref(),
                #[cfg(all(
                    feature = "std",
                    feature = "ssim2-loop",
                    feature = "__internal_recon_hook"
                ))]
                linear_rgb: None,
                #[cfg(all(
                    feature = "std",
                    feature = "ssim2-loop",
                    feature = "__internal_recon_hook"
                ))]
                dc_pipeline: None,
                #[cfg(feature = "adaptive-rdo-polish")]
                dc_polish_source: None,
            },
            extras,
            Some(frame_options),
            patches_data.as_ref(),
            None, // No splines in animation frames
            None, // No LfFrame in animation frames
            None, // No terminal DC rounding in animation frames
            None,
            writer,
            stop,
            None,
        )?;

        crate::error::check_stop(stop)?;
        Ok(strategy_counts)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::vardct) fn encode_two_pass(
        &self,
        frame: &PreparedVarDctFrame<'_>,
        extras: &[super::extras::VardctExtra<'_>],
        patches: Option<&super::patches::PatchesData>,
        splines: Option<&super::splines::SplinesData>,
        float_dc: Option<&[Vec<f32>; 3]>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<FrameBytes> {
        self.encode_two_pass_observed(frame, extras, patches, splines, float_dc, None, stop)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_two_pass_with_trials(
        &self,
        frame: &PreparedVarDctFrame<'_>,
        extras: &[super::extras::VardctExtra<'_>],
        patches: Option<&super::patches::PatchesData>,
        splines: Option<&super::splines::SplinesData>,
        float_dc: Option<&[Vec<f32>; 3]>,
        stop: Option<&dyn enough::Stop>,
        adaptive: &crate::api::AdaptiveRun<'_>,
    ) -> Result<FrameBytes> {
        self.encode_two_pass_impl(
            frame,
            extras,
            patches,
            splines,
            float_dc,
            None,
            stop,
            Some(adaptive),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_two_pass_observed(
        &self,
        frame: &PreparedVarDctFrame<'_>,
        extras: &[super::extras::VardctExtra<'_>],
        patches: Option<&super::patches::PatchesData>,
        splines: Option<&super::splines::SplinesData>,
        float_dc: Option<&[Vec<f32>; 3]>,
        written_dc: Option<&mut WrittenDc>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<FrameBytes> {
        self.encode_two_pass_impl(
            frame, extras, patches, splines, float_dc, written_dc, stop, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_two_pass_impl(
        &self,
        frame: &PreparedVarDctFrame<'_>,
        extras: &[super::extras::VardctExtra<'_>],
        patches: Option<&super::patches::PatchesData>,
        splines: Option<&super::splines::SplinesData>,
        float_dc: Option<&[Vec<f32>; 3]>,
        written_dc: Option<&mut WrittenDc>,
        stop: Option<&dyn enough::Stop>,
        adaptive: Option<&crate::api::AdaptiveRun<'_>>,
    ) -> Result<FrameBytes> {
        let PreparedVarDctFrame {
            width,
            height,
            xsize_blocks,
            ysize_blocks,
            params,
            ..
        } = *frame;
        let mut writer = BitWriter::with_capacity(width * height * 4);

        // Write file header. Every extra channel passed in here goes
        // into the file-header metadata; the writer below uses the
        // same list to produce the per-section modular sub-bitstream.
        let extras_info: Vec<ExtraChannelInfo> = extras.iter().map(|e| e.info.clone()).collect();
        self.write_file_header_and_pad(width, height, &extras_info, &mut writer)?;

        // Write LfFrame (separate DC frame) before other frames.
        // Must come before patches ref frame and main VarDCT frame.
        //
        // The encode also returns the DC the decoder will reconstruct from the
        // LfFrame (libjxl's decode-back, enc_cache.cc:195-222). Nothing here
        // consumes it yet: the coefficients are already final, and the decoder
        // rebuilds the lowest frequencies of large transforms from this DC.
        // The perceptual loops still reconstruct with the main frame's own DC.
        let lf_dc_quant: Option<[f32; 3]> = if self.use_lf_frame
            && let Some(dc) = float_dc
        {
            let (_decoded_dc, dc_quant) = super::lf_frame::encode_lf_frame(
                dc,
                self.distance,
                xsize_blocks,
                ysize_blocks,
                self.use_ans,
                self.effort,
                extras.len(),
                &mut writer,
                self.budget.as_ref(),
            )?;
            writer.zero_pad_to_byte();
            Some(dc_quant)
        } else {
            None
        };

        // If patches present, write the reference frame before the main frame.
        // The reference frame is a modular FrameType::ReferenceOnly frame that
        // stores unique patch templates. The main frame then references it.
        if let Some(pd) = patches {
            #[cfg(feature = "trace-bitstream")]
            let ref_frame_start = writer.bits_written();
            #[cfg(feature = "trace-bitstream")]
            eprintln!(
                "PATCHES: writing reference frame at bit {} (byte {})",
                ref_frame_start,
                ref_frame_start / 8
            );
            super::patches::encode_reference_frame(
                pd,
                self.distance,
                self.use_ans,
                self.profile.patch_ref_tree_learning,
                &extras.iter().map(|e| e.info.dim_shift).collect::<Vec<_>>(),
                &mut writer,
                self.budget.as_ref(),
            )?;
            writer.zero_pad_to_byte();
            #[cfg(feature = "trace-bitstream")]
            {
                let ref_frame_bytes = (writer.bits_written() - ref_frame_start).div_ceil(8);
                eprintln!(
                    "PATCHES: ref frame {}x{} = {} bytes, {} unique patches, {} occurrences",
                    pd.ref_width,
                    pd.ref_height,
                    ref_frame_bytes,
                    pd.ref_positions.len(),
                    pd.positions.len()
                );
            }
        }

        // Write main VarDCT frame (header + TOC + sections)
        self.encode_two_pass_to_writer(
            frame,
            extras,
            None,
            patches,
            splines,
            lf_dc_quant.or(params.dc_quant_custom),
            float_dc,
            written_dc,
            &mut writer,
            stop,
            adaptive,
        )?;

        let frame_level = self.output_frame_level(&writer, width, height)?;
        Ok(FrameBytes {
            frame_level,
            data: writer.finish_with_padding(),
        })
    }

    /// Write a VarDCT frame to a BitWriter (two-pass mode).
    ///
    /// If `frame_options` is Some, overrides frame header fields (for animation).
    /// If None, uses default lossy frame header settings.
    #[allow(clippy::too_many_arguments)]
    fn encode_two_pass_to_writer(
        &self,
        frame: &PreparedVarDctFrame<'_>,
        extras: &[super::extras::VardctExtra<'_>],
        frame_options: Option<&FrameOptions>,
        patches: Option<&super::patches::PatchesData>,
        splines: Option<&super::splines::SplinesData>,
        dc_quant_custom: Option<[f32; 3]>,
        _float_dc: Option<&[Vec<f32>; 3]>,
        #[allow(unused_mut)] mut written_dc: Option<&mut WrittenDc>,
        writer: &mut BitWriter,
        stop: Option<&dyn enough::Stop>,
        adaptive: Option<&crate::api::AdaptiveRun<'_>>,
    ) -> Result<()> {
        #[cfg(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        ))]
        let seeded_dc = if frame.dc_pipeline == Some(super::dc_pipeline::Trial::TwoPassTrellis)
            && let Some(source) = _float_dc
        {
            super::dc_chroma_seed::propose(frame, source, self.budget.as_ref(), stop)?
        } else {
            None
        };
        #[cfg(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        ))]
        let seeded_frame = seeded_dc.as_ref().map(|levels| PreparedVarDctFrame {
            quant_dc: levels,
            ..*frame
        });
        #[cfg(all(
            feature = "std",
            feature = "ssim2-loop",
            feature = "__internal_recon_hook"
        ))]
        let frame = seeded_frame.as_ref().unwrap_or(frame);
        let PreparedVarDctFrame {
            width,
            height,
            xsize_blocks,
            ysize_blocks,
            xsize_groups,
            ysize_groups,
            xsize_dc_groups,
            num_groups,
            num_dc_groups,
            params,
            quant_dc,
            quant_ac,
            nzeros,
            raw_nzeros,
            quant_field,
            cfl_map,
            ac_strategy,
            noise_params,
            sharpness_map,
            ..
        } = *frame;
        #[allow(unused_mut)]
        let mut dc_quant_custom = dc_quant_custom;
        #[cfg(feature = "__env_var_diagnostics")]
        let _phase_dbg = std::env::var_os("__JXL_ENC_PHASE_TIMING").is_some();
        #[cfg(not(feature = "__env_var_diagnostics"))]
        let _phase_dbg = false;
        let _t0 = crate::clock::Instant::now();
        let tuning = super::tuning_policy::resolve_tuning(self, extras);
        let run_wire_trials = tuning.is_some_and(|c| c.use_wire_trials());
        let pass_config = self.resolved_pass_config();
        let num_passes = pass_config.num_passes as usize;
        #[cfg(feature = "adaptive-rdo")]
        let adaptive_policy = self
            .adaptive_rdo
            .then(super::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive);
        #[cfg(feature = "adaptive-rdo")]
        let mut adaptive_order_proposal = None;
        #[cfg(feature = "adaptive-rdo")]
        let mut adaptive_derived_orders = None;
        #[cfg(feature = "adaptive-rdo")]
        let adaptive_source_partition =
            adaptive_policy.is_some_and(|p| p.rate_model.source_partition);
        #[cfg(feature = "adaptive-rdo")]
        let adaptive_source_map = adaptive_policy.is_some_and(|p| p.rate_model.source_context_map);
        #[cfg(feature = "adaptive-rdo")]
        let adaptive_context_runs = adaptive_policy.is_some_and(|p| p.rate_model.context_map_runs);
        #[cfg(feature = "adaptive-rdo")]
        let adaptive_exhaustive_hf = adaptive_policy.is_some_and(|p| p.rate_model.ans_exhaustive);
        #[cfg(feature = "adaptive-rdo")]
        let adaptive_joint_hf =
            num_passes == 1 && adaptive_policy.is_some_and(|p| p.budgets.joint_hf_race);
        #[cfg(feature = "adaptive-rdo")]
        let adaptive_multipass_hf = self.adaptive_rdo
            && num_passes > 1
            && extras.is_empty()
            && adaptive_policy.is_some_and(|p| p.budgets.joint_hf_race);
        // ── Pass 1: Collect tokens per DC group (chunk 8a refactor) ──
        //
        // The token-collection loop is organised per-DC-group instead of
        // by-token-stream. Each parallel task tokenizes:
        //   1. DC tokens for its DC group   (whole-image vector → per-group)
        //   2. AC-metadata tokens for its DC group   (whole-image vector → per-group)
        //   3. AC-coefficient tokens for every AC group contained in this
        //      DC group   (256×256 px AC groups; 8×8 = 64 per DC group)
        //
        // After the loop, results are aggregated back into the
        // whole-image `ac_section_tokens_per_pass[pass][global_ac_idx]`
        // shape downstream consumers (histogram clustering, LZ77, build
        // codes, write_dc_group_from_tokens, encode_ac_group_section)
        // expect. The aggregation is byte-identical to the previous
        // shape — chunk-8a is a pure structural refactor.
        //
        // Chunks 8b/8c will exploit this seam: 8b drops the xyb_x/y/b
        // slice for the just-tokenized DC region immediately after each
        // task returns; 8c dispatches DC-group sections through
        // `Buffering::BufferedOutput` via `WritableSeek`.

        // AC-metadata subtree shape. Default is our fixed 11-leaf tree;
        // strict Libjxl (`profile.ac_meta_libjxl_tree`) selects libjxl's
        // per-effort predefined trees — `AddACMetadata`'s `tree_kind`
        // selection (`enc_modular.cc:1749-1763`):
        //   effort <= 3 (`speed_tier >= kFalcon`)  → kFalconACMeta
        //   effort 4-7 (`speed_tier > kKitten`)   → kACMeta
        //   effort >= 8                            → kLearn (not ported;
        //                                             stays on our tree)
        // `kACMeta` collapses to the single-leaf `Predictor::Left` tree
        // when the stream's total pixels < 1024
        // (`enc_encoding.cc:497-499`). The pixel total is the sum over
        // all four AC-metadata channels across every LF group:
        // 2·(CfL tiles) + 2·(first blocks) + (block grid).
        let cfl_tiles = cfl_map.xsize_tiles * cfl_map.ysize_tiles;
        let mut first_blocks = 0usize;
        for by in 0..ysize_blocks {
            for bx in 0..xsize_blocks {
                first_blocks += usize::from(ac_strategy.is_first(bx, by));
            }
        }
        let ac_meta_pixels = 2 * cfl_tiles + 2 * first_blocks + xsize_blocks * ysize_blocks;
        let ac_meta_kind = if self.profile.ac_meta_libjxl_tree {
            if self.effort <= 3 {
                super::dc_tree_learn::AcMetaTreeKind::Falcon
            } else if self.effort <= 7 {
                if ac_meta_pixels < 1024 {
                    super::dc_tree_learn::AcMetaTreeKind::Falcon
                } else {
                    super::dc_tree_learn::AcMetaTreeKind::AcMeta
                }
            } else {
                // libjxl uses kLearn for AC-meta at effort >= 8 — not
                // ported; strict parity stays approximate there.
                super::dc_tree_learn::AcMetaTreeKind::Ours
            }
        } else {
            // Zen hybrid (measured 2026-09-17, arm-D A/B on abcorpus +
            // chroma fixtures, ~40 cells): the ~50-token structured-tree
            // header only pays when the AC-meta stream is large enough.
            // Wins are unambiguous below ~300 stream px (64 px cells
            // −1.6 % to −2.4 %, flat64 −21 B); the 350-800 px band is
            // genuinely content-dependent (webshot_112 +0.50 % vs
            // webshot_128 −1.11 % at ~370 px — a cost-based pick was
            // tried and its estimator couldn't resolve the ~50-bit
            // margins). At effort ≤3 QF/EPF values are flat, so the win
            // band extends to ~600 px with ties at 776. Conservative
            // thresholds sit inside the measured all-win zones:
            // strictly better-or-neutral on every corpus cell.
            let falcon_limit = if self.effort <= 3 { 640 } else { 320 };
            if ac_meta_pixels < falcon_limit {
                super::dc_tree_learn::AcMetaTreeKind::Falcon
            } else {
                super::dc_tree_learn::AcMetaTreeKind::Ours
            }
        };

        // Build context tree and remap tables (shared across DC groups).
        // Four modes:
        //   1. `use_lf_frame`: DC is in a separate frame — only AC metadata
        //      tree/tokens needed in the main frame.
        //   2. `effort >= 4` (libjxl `speed_tier < kFalcon`, [enc_modular.cc:1166]):
        //      data-adaptive LearnTree (Variable mode) vs predefined
        //      `kWPFixedDC` — picked per stream by trial-tokenizing both and
        //      keeping the cheaper one (W44-57, issue #57). Mirrors libjxl's
        //      per-stream override at `enc_modular.cc:1586-1590`, but generalised
        //      to "measure residual cost with both, pick smaller" so we keep
        //      the W44-56 wins on photos that benefit from per-leaf predictor
        //      adaptation AND drop the 900 B LfGlobal overhead on heavily
        //      quantized screenshots (terminal e6 d=6) where the fixed BSP
        //      tree pays for itself in a few hundred bits while Variable's
        //      14-leaf predictor tokens never amortize.
        //   3. `effort <= 3` (libjxl `speed_tier == kFalcon`,
        //      [enc_modular.cc:676-680]): predefined `kWPFixedDC` tree with
        //      Weighted Predictor on `wp_max_error` (property 15). Cheap to
        //      compute, no sample-gathering pass.
        //
        // The W44-54..7c era used Variable-only at `effort >= 4`, which
        // over-spent on terminal e6 d=6 LfGlobal (904 B vs cjxl 15 B). The
        // W44-50 era used `kWPFixedDC` at every effort level, which
        // over-spends on the photo cells where multi-predictor adaptation
        // shaves real bits. The trial-and-pick gate here picks the right one
        // per image.
        let (mut learned_tree_tokens, mut total_contexts, ac_meta_ctx_map);
        // Per-mode DC tree state. At most one of `wp_dc_state` /
        // `learned_dc_state` / `merged_dc_state` is populated; all are
        // `None` for `use_lf_frame`.
        let wp_dc_state: Option<(super::dc_tree_learn::DcTree, Vec<u32>)>;
        let learned_dc_state: Option<(super::dc_tree_learn::DcTree, Vec<u32>)>;
        // Strict-Libjxl e8+ state: the full per-stream image array (indexed
        // by libjxl stream id) plus the merged MA tree. Used by
        // `tokenize_dc_group_libjxl` to emit DC/AC-meta residuals directly
        // through `collect_residuals_with_tree_offset_with_budget_wp`.
        let merged_dc_state: Option<(
            Vec<crate::modular::channel::ModularImage>,
            crate::modular::tree::Tree,
        )>;
        // Strict-Libjxl Global stream (stream 0). When a single-DC-group
        // frame carries extra channels whose coded size fits the group
        // dimension, libjxl keeps them in the GlobalData stream —
        // lossless (cjxl never sets `ec_distance`), palette-compacted by
        // `try_palettes`' ChannelCompact (`enc_modular.cc:395-438`),
        // learned under `kLearn` at effort 4-7 — and folds their tokens
        // into the shared modular tree + entropy code ahead of VarDCTDC
        // (`enc_frame.cc:1379-1384`). `Some` ⇒ (stream-0 tokens,
        // transform descriptors); the tokens are the first group in the
        // shared code's histogram input and are emitted as the
        // `EncodeStream(ModularGlobal)` tail of LfGlobal.
        let global_stream_state: Option<(Vec<Token>, Vec<GlobalStreamTransform>)>;

        if self.use_lf_frame {
            // AC-metadata-only tree (no DC contexts needed)
            let (tree_tokens, num_ctx, ctx_map) =
                super::dc_tree_learn::ac_metadata_only_tree(ac_meta_kind);
            learned_tree_tokens = Some(tree_tokens);
            total_contexts = num_ctx;
            ac_meta_ctx_map = ctx_map;
            wp_dc_state = None;
            learned_dc_state = None;
            merged_dc_state = None;
            global_stream_state = None;
        } else if self.profile.decoding_speed_tier >= 1
            && !self.extras_global_stream_eligible(extras, width, height, num_dc_groups)
        {
            // `--faster_decoding` >= 1: libjxl overrides the DC stream's tree
            // kind with `kGradientFixedDC` at every effort
            // (`enc_modular.cc:1604-1607`): the fixed gradient-property tree
            // with Gradient leaves, which decoders read through a
            // gradient-lookup fast path instead of a learned or
            // weighted-predictor tree. It is tokenized through the learned-tree
            // path, which computes the gradient property and per-leaf
            // predictors. Frames whose extra channels go to the global stream
            // keep the paths below (that stream is only wired there).
            let total_dc_pixels = xsize_blocks * ysize_blocks * 3;
            let (gradient_tree, gradient_num_contexts) =
                super::dc_tree_learn::build_gradient_fixed_dc_tree(total_dc_pixels, 8);
            let (wrapped, num_ctx, dc_remap, ctx_map) =
                super::dc_tree_learn::tree_tokens_with_ac_metadata_prefix(
                    &gradient_tree,
                    gradient_num_contexts,
                    num_dc_groups,
                    ac_meta_kind,
                    self.profile.ma_root_split_2ndg,
                );
            learned_tree_tokens = Some(wrapped);
            total_contexts = num_ctx;
            ac_meta_ctx_map = ctx_map;
            wp_dc_state = None;
            learned_dc_state = Some((gradient_tree, dc_remap));
            merged_dc_state = None;
            global_stream_state = None;
        } else if self.profile.ac_meta_libjxl_tree
            && self.effort >= DC_TREE_VARIABLE_TRIAL_MIN_EFFORT
        {
            // Strict `EncoderStrategy::Libjxl` at effort >= 8
            // (`speed_tier < kSquirrel`): libjxl learns ONE adaptive MA
            // tree per non-empty stream chunk — VarDCTDC streams with
            // `Predictor::Weighted` + kWPOnly, and
            // ACMetadata streams with `Predictor::Gradient` + kNoWP —
            // then merges them under stream-id (property 1) splits via
            // `ModularFrameEncoder::ComputeTree` + `MergeTrees`
            // (`enc_modular.cc:1174-1227`). The merged tree's BFS leaves
            // are the shared context ids for both DC-residual and
            // AC-metadata tokens.
            //
            // Stream layout (`ModularStreamId`, dec_modular.h):
            //   [0]                       GlobalData   (eligible extras)
            //   [1, 1+ndg)                VarDCTDC(g)
            //   [1+ndg, 1+2·ndg)          ModularDC(g) (empty)
            //   [1+2·ndg, 1+3·ndg)        ACMetadata(g)
            //   [1+3·ndg, 1+3·ndg+17)     QuantTable   (empty here)
            //   [1+3·ndg+17, num_streams) ModularAC    (empty — VarDCT AC
            //                              coefficients are ANS-coded, not
            //                              modular)
            // `num_streams = ModularStreamId::Num(frame_dim, passes)`.
            let num_streams = self.vardct_num_streams(num_dc_groups, num_groups);
            let (dc_options, ac_meta_options) = crate::modular::ma_libjxl::vardct_stream_options(
                10 - self.effort as i32,
                num_streams,
            );

            let mut stream_images: Vec<crate::modular::channel::ModularImage> = (0..num_streams)
                .map(|_| crate::modular::channel::ModularImage {
                    channels: Vec::new(),
                    bit_depth: 8,
                    is_grayscale: false,
                    has_alpha: false,
                })
                .collect();
            let mut stream_options = vec![ac_meta_options; num_streams];
            for g in 0..num_dc_groups {
                stream_options[1 + g] = dc_options.clone();
                stream_images[1 + g] = build_vardct_dc_stream_image(
                    quant_dc,
                    g,
                    xsize_dc_groups,
                    xsize_blocks,
                    ysize_blocks,
                )?;
                stream_images[1 + 2 * num_dc_groups + g] = build_ac_metadata_stream_image(
                    g,
                    xsize_dc_groups,
                    (xsize_blocks, ysize_blocks),
                    quant_field,
                    cfl_map,
                    ac_strategy,
                    sharpness_map,
                )?;
            }

            // Stream 0 uses the same preparation as the fixed-DC exact
            // path below, but joins this learned tree directly. The e8+
            // palette cost check runs during the shared preparation.
            let global_transforms = match self.prepare_global_stream(
                extras,
                width,
                height,
                num_dc_groups,
                num_groups,
            )? {
                Some(global) => {
                    stream_options[0] = global.options;
                    stream_images[0] = global.image;
                    Some(global.transforms)
                }
                None => None,
            };

            // `tree_splits_` (`enc_modular.cc:661-673`): six chunk
            // boundaries over the stream-id space; `compute_vardct_tree`
            // filters to chunks with pixels, learns each, and merges.
            let ndg = num_dc_groups as u32;
            let qt0 = 1 + 3 * ndg;
            let chunks = [
                crate::modular::ma_libjxl::TreeChunk { start: 0, stop: 1 },
                crate::modular::ma_libjxl::TreeChunk {
                    start: 1,
                    stop: 1 + ndg,
                },
                crate::modular::ma_libjxl::TreeChunk {
                    start: 1 + ndg,
                    stop: 1 + 2 * ndg,
                },
                crate::modular::ma_libjxl::TreeChunk {
                    start: 1 + 2 * ndg,
                    stop: 1 + 3 * ndg,
                },
                crate::modular::ma_libjxl::TreeChunk {
                    start: qt0,
                    stop: qt0 + crate::modular::ma_libjxl::NUM_QUANT_TABLES as u32,
                },
                crate::modular::ma_libjxl::TreeChunk {
                    start: qt0 + crate::modular::ma_libjxl::NUM_QUANT_TABLES as u32,
                    stop: num_streams as u32,
                },
            ];
            let merged = crate::modular::ma_libjxl::compute_vardct_tree(
                &stream_images,
                &stream_options,
                &chunks,
                num_streams,
            )?;
            let tree = merged.unwrap_or_else(|| {
                vec![crate::modular::tree::PropertyDecisionNode {
                    predictor: crate::modular::predictor::Predictor::Gradient,
                    ..Default::default()
                }]
            });
            #[cfg(feature = "debug-dc")]
            for (i, n) in tree.iter().enumerate() {
                eprintln!(
                    "mergedtree[{}] prop={} val={} pred={:?} off={} mul={} l={} r={}",
                    i,
                    n.property,
                    n.splitval,
                    n.predictor,
                    n.predictor_offset,
                    n.multiplier,
                    n.lchild,
                    n.rchild
                );
            }
            let leaf_count = tree.iter().filter(|n| n.property < 0).count() as u32;
            let tree_tokens: Vec<(u32, u32)> = crate::modular::tree::collect_tree_tokens(&tree)
                .iter()
                .map(|t| {
                    (
                        t.context as u32,
                        if t.is_signed {
                            crate::modular::predictor::pack_signed(t.value)
                        } else {
                            t.value as u32
                        },
                    )
                })
                .collect();

            learned_tree_tokens = Some(tree_tokens);
            total_contexts = leaf_count;
            // Unused on this path — the merged tree assigns contexts
            // directly; the sentinel keeps the non-strict tokenizers'
            // debug_assert honest if ever miswired.
            ac_meta_ctx_map = [u32::MAX; super::dc_tree_learn::NUM_AC_META_CLASSES as usize];
            wp_dc_state = None;
            learned_dc_state = None;
            merged_dc_state = Some((stream_images, tree));
            // Tokenize stream 0 against the merged tree — leaf context
            // ids are already the merged-BFS numbering, so no remap is
            // needed (unlike the effort < 8 path below).
            global_stream_state = match global_transforms {
                Some(gtransforms) => {
                    let (imgs, mtree) = merged_dc_state.as_ref().expect("just set");
                    let toks = self.tokenize_global_stream(&imgs[0], mtree)?;
                    Some((toks, gtransforms))
                }
                None => None,
            };
        } else if (self.effort >= DC_TREE_VARIABLE_TRIAL_MIN_EFFORT
            || std::env::var_os("JXL_W44_171_FORCE_TRIAL_ALL_EFFORTS").is_some())
            && !{
                #[cfg(feature = "adaptive-rdo")]
                {
                    self.adaptive_rdo && extras.is_empty() && !self.use_lf_frame
                }
                #[cfg(not(feature = "adaptive-rdo"))]
                {
                    false
                }
            }
        {
            // W44-57 (issue #57) — per-stream kWPFixedDC override on DC stream.
            // W44-171 (perf): trial-and-pick gated at `effort >= 8` to match
            // libjxl's `speed_tier < kSquirrel` kLearn gate (`enc_modular.cc:
            // 1591-1597`). At effort 4-7 libjxl uses kWPFixedDC and never
            // calls `LearnTree` for the DC stream. The W44-54 comment that
            // cited `enc_modular.cc:1166` as parity for `effort >= 4`
            // misread the dispatch — line 1166 hands off to whatever
            // `tree_kind` was already set, and the DC stream's `tree_kind`
            // is gated at line 1591 (`< kSquirrel` ≡ effort >= 8). The
            // mis-gate cost up to 78.6 % of CPU at e5 on large screenshots
            // (per perf record on `imac_dark e5 d=1.0`: 122 s ours vs 1.9 s
            // cjxl = 65× wall ratio). With the gate at `effort >= 8` and the
            // sub-1 ms trial-cost short-circuited at lower effort, libjxl
            // parity is restored on the DC tokenization path. The W44-56
            // photo wins (Variable picked on ~62 % of e8/e9 cells per the
            // W44-54 sweep TSV) are preserved because e8/e9 still enter
            // this branch. Average byte cost at e5-e7 is ~0.4 % per the
            // `benchmarks/dc_learn_tree_sweep_2026-05-19_w44_54.tsv` sweep
            // (78 cells/effort, mean delta Variable-vs-fixed; flipping
            // those e5-e7 cells back to kWPFixedDC means giving up that
            // 0.4 % win in exchange for an order-of-magnitude wall-time
            // reduction on the W44-170 wedge cells).
            //
            // Strategy: build BOTH candidate trees (Variable learner from
            // stage 7c W44-56, plus the cheap predefined kWPFixedDC BSP),
            // trial-tokenize the whole DC channel with each, estimate
            // tree-overhead + DC-token cost (Shannon entropy + per-context
            // ANS-histogram header proxy via `estimate_token_cost`), keep
            // the cheaper one.
            //
            // Honest-stop notes:
            //   * Trial cost runs over the FULL DC channel (xsize_blocks ·
            //     ysize_blocks · 3 pixels) — same work the actual per-DC-group
            //     tokenizer will do later. We pay one extra DC-pass to avoid
            //     a 900 B LfGlobal regression. At 12 MP that's < 1 ms.
            //   * libjxl's `enc_modular.cc:1586-1590` per-stream override
            //     unconditionally forces kWPFixedDC at `speed_tier >= kSquirrel`
            //     (effort ≤ 7). Our trial-and-pick is strictly more capable —
            //     it picks kWPFixedDC where libjxl would AND keeps Variable
            //     where Variable wins (W44-56 photo cluster). Either tree is
            //     spec-compliant; only the cost model decides.
            let mut samples = super::dc_tree_learn::DcTreeSamples::new();
            super::dc_tree_learn::gather_dc_samples_variable(&mut samples, quant_dc);

            // `max_token` is a legacy parameter — the cost estimator now
            // determines the true max per call (libjxl parity).
            let max_token = 64u32;
            // W44-172: pick `Best` (2 preds) at e8, `Variable` (14 preds)
            // at e9+. Mirrors libjxl `enc_modular.cc:1593-1594` which
            // chooses Variable only when `speed_tier < kKitten` (our
            // e9+; at e8 == kKitten it picks Best). The shared learner
            // returns the same `DcTree` shape — only the per-leaf predictor
            // assignment + the search space differ. Honest-stop note:
            // setting `JXL_W44_172_FORCE_VARIABLE_AT_E8=1` keeps the
            // pre-W44-172 Variable-at-e8 behaviour for A/B reproduction.
            let predictor_set = if self.effort >= DC_TREE_VARIABLE_PREDICTOR_FULL_MIN_EFFORT
                || std::env::var_os("JXL_W44_172_FORCE_VARIABLE_AT_E8").is_some()
            {
                super::dc_tree_learn::PredictorSet::Variable
            } else {
                super::dc_tree_learn::PredictorSet::Best
            };
            let (learned_tree, learned_num_contexts) =
                super::dc_tree_learn::learn_dc_tree_variable_with_set(
                    &samples,
                    max_token,
                    predictor_set,
                );

            // Candidate A: Variable learner (W44-56). With W44-172, this is
            // either the full `Predictor::Variable` (e9+) or the libjxl
            // `Predictor::Best` (e8) tree — selected by `predictor_set` above.
            let (a_wrapped, a_num_ctx, a_dc_remap, a_ctx_map) =
                super::dc_tree_learn::tree_tokens_with_ac_metadata_prefix(
                    &learned_tree,
                    learned_num_contexts,
                    num_dc_groups,
                    ac_meta_kind,
                    self.profile.ma_root_split_2ndg,
                );

            // Candidate B: predefined kWPFixedDC (libjxl per-stream override).
            let total_dc_pixels = xsize_blocks * ysize_blocks * 3;
            let (wp_dc_tree, wp_dc_num_contexts) =
                super::dc_tree_learn::build_wp_fixed_dc_tree(total_dc_pixels, 8);
            let (b_wrapped, b_num_ctx, b_dc_remap, b_ctx_map) =
                super::dc_tree_learn::tree_tokens_with_ac_metadata_prefix(
                    &wp_dc_tree,
                    wp_dc_num_contexts,
                    num_dc_groups,
                    ac_meta_kind,
                    self.profile.ma_root_split_2ndg,
                );

            // Trial-tokenize DC residuals for both candidates over the full image.
            // Each helper uses its own predictor & context-mapping (Variable
            // reads per-leaf predictor; WP runs Weighted with wp_max_error
            // splits). DC tokens are quantized-coefficient residuals; cost is
            // a proxy for the actual LfGlobal `dc_entropy_code` byte cost.
            let mut a_dc_tokens = super::dc_tree_learn::collect_dc_tokens_with_tree_variable(
                quant_dc,
                &learned_tree,
                0,
                0,
                xsize_blocks,
                ysize_blocks,
                self.budget.as_ref(),
            )?;
            for t in a_dc_tokens.iter_mut() {
                t.set_context(a_dc_remap[t.context() as usize]);
            }

            let mut b_dc_tokens = super::dc_coding::collect_dc_tokens_wp(
                quant_dc,
                &wp_dc_tree,
                0,
                0,
                xsize_blocks,
                ysize_blocks,
            );
            for t in b_dc_tokens.iter_mut() {
                t.set_context(b_dc_remap[t.context() as usize]);
            }

            // Cost = tree-encoding tokens (LfGlobal `dc_entropy_code` tree
            // prefix) + DC-residual tokens (LfGroup `dc` stream content).
            // `estimate_token_cost` returns Shannon bits + a per-context
            // header proxy (~50 bits/context) — same model used in
            // `modular/section.rs:804` and tree_learn loops.
            let a_tree_toks: Vec<crate::entropy_coding::token::Token> = a_wrapped
                .iter()
                .map(|&(ctx, val)| crate::entropy_coding::token::Token::new(ctx, val))
                .collect();
            let b_tree_toks: Vec<crate::entropy_coding::token::Token> = b_wrapped
                .iter()
                .map(|&(ctx, val)| crate::entropy_coding::token::Token::new(ctx, val))
                .collect();

            let a_cost = crate::modular::tree_learn::estimate_token_cost(&a_tree_toks)
                + crate::modular::tree_learn::estimate_token_cost(&a_dc_tokens);
            let b_cost = crate::modular::tree_learn::estimate_token_cost(&b_tree_toks)
                + crate::modular::tree_learn::estimate_token_cost(&b_dc_tokens);

            #[cfg(feature = "debug-tokens")]
            eprintln!(
                "W44-57 per-stream override: variable_cost={:.1} fixed_cost={:.1} winner={} \
                 (variable: tree_toks={} dc_ctx={} | fixed: tree_toks={} dc_ctx={})",
                a_cost,
                b_cost,
                if a_cost <= b_cost {
                    "Variable"
                } else {
                    "kWPFixedDC"
                },
                a_wrapped.len(),
                learned_num_contexts,
                b_wrapped.len(),
                wp_dc_num_contexts,
            );

            // Debug env hooks (W44-57 A/B sweep harness):
            //   __JXL_W44_57_FORCE_FIXED=1 → always pick kWPFixedDC
            //   __JXL_W44_57_FORCE_VARIABLE=1 → always pick Variable learner
            // Used for `examples/w44_57_dc_tree_ab_sweep.rs` and ad-hoc
            // ledger spot-checks. Unset = production trial-and-pick.
            let force_fixed = std::env::var_os("__JXL_W44_57_FORCE_FIXED").is_some();
            let force_variable = std::env::var_os("__JXL_W44_57_FORCE_VARIABLE").is_some();
            let pick_variable = if force_fixed {
                false
            } else if force_variable {
                true
            } else {
                a_cost <= b_cost
            };

            if pick_variable {
                learned_tree_tokens = Some(a_wrapped);
                total_contexts = a_num_ctx;
                ac_meta_ctx_map = a_ctx_map;
                wp_dc_state = None;
                learned_dc_state = Some((learned_tree, a_dc_remap));
            } else {
                learned_tree_tokens = Some(b_wrapped);
                total_contexts = b_num_ctx;
                ac_meta_ctx_map = b_ctx_map;
                wp_dc_state = Some((wp_dc_tree, b_dc_remap));
                learned_dc_state = None;
            }
            merged_dc_state = None;
            global_stream_state = None;
        } else {
            // kWPFixedDC tree below the variable-tree trial threshold.
            // Uses Weighted Predictor with balanced BSP on wp_max_error (property 15).
            // Matches libjxl's `PredefinedTree(kWPFixedDC)` at
            // `speed_tier == SpeedTier::kFalcon` (effort == 3).
            let total_dc_pixels = xsize_blocks * ysize_blocks * 3;
            let (wp_dc_tree, wp_dc_num_contexts) =
                super::dc_tree_learn::build_wp_fixed_dc_tree(total_dc_pixels, 8);

            // Strict libjxl Global stream (stream 0) at effort 4-7: cjxl
            // packs single-group extras (lossless, ChannelCompacted)
            // into stream 0 and learns a `kLearn` subtree for the Global
            // chunk, merged under prop-1 stream-id splits ahead of
            // ACMetadata/VarDCTDC (`enc_modular.cc:675-684,1186-1227`).
            // Effort <= 3 gives stream 0 a `kWPFixedDC`/`kGradientFixedDC`
            // predefined tree instead (`enc_modular.cc:676-680`) — not
            // ported; the legacy extras writer stays there.
            let global_built = match self.prepare_global_stream(
                extras,
                width,
                height,
                num_dc_groups,
                num_groups,
            )? {
                Some(global) => {
                    let gtree = crate::modular::ma_libjxl::learn_tree(
                        std::slice::from_ref(&global.image),
                        std::slice::from_ref(&global.options),
                        0,
                        1,
                    )?;
                    Some((global.image, gtree, global.transforms))
                }
                None => None,
            };

            let (wrapped_tokens, num_ctx, dc_remap, ctx_map, global_ctx_map) = match global_built
                .as_ref()
            {
                Some((_, gtree, _)) => {
                    super::dc_tree_learn::tree_tokens_with_ac_metadata_prefix_and_global(
                        &wp_dc_tree,
                        wp_dc_num_contexts,
                        num_dc_groups,
                        ac_meta_kind,
                        self.profile.ma_root_split_2ndg,
                        gtree,
                    )
                }
                None => {
                    #[cfg(feature = "adaptive-rdo")]
                    let prune_small = self.adaptive_rdo
                        && total_dc_pixels < 16384
                        && super::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive()
                            .rate_model
                            .prune_small_dc_tree;
                    #[cfg(not(feature = "adaptive-rdo"))]
                    let prune_small = false;
                    #[cfg(feature = "adaptive-rdo")]
                    let (t, n, r, m) = if prune_small {
                        let mut used_ac_meta =
                            [false; super::dc_tree_learn::NUM_AC_META_CLASSES as usize];
                        for dc_group_idx in 0..num_dc_groups {
                            let dc_gx = dc_group_idx % xsize_dc_groups;
                            let dc_gy = dc_group_idx / xsize_dc_groups;
                            let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
                            let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
                            let region_xsize =
                                (start_bx + DC_GROUP_DIM_IN_BLOCKS).min(xsize_blocks) - start_bx;
                            let region_ysize =
                                (start_by + DC_GROUP_DIM_IN_BLOCKS).min(ysize_blocks) - start_by;
                            for tok in collect_ac_metadata_tokens_region(
                                region_xsize,
                                region_ysize,
                                quant_field,
                                xsize_blocks,
                                start_bx,
                                start_by,
                                cfl_map,
                                ac_strategy,
                                sharpness_map,
                                ac_meta_kind,
                            ) {
                                used_ac_meta[tok.context() as usize] = true;
                            }
                        }
                        super::dc_tree_learn::tree_tokens_with_ac_metadata_prefix_pruned(
                            &wp_dc_tree,
                            wp_dc_num_contexts,
                            num_dc_groups,
                            ac_meta_kind,
                            self.profile.ma_root_split_2ndg,
                            &used_ac_meta,
                        )
                    } else {
                        super::dc_tree_learn::tree_tokens_with_ac_metadata_prefix(
                            &wp_dc_tree,
                            wp_dc_num_contexts,
                            num_dc_groups,
                            ac_meta_kind,
                            self.profile.ma_root_split_2ndg,
                        )
                    };
                    #[cfg(not(feature = "adaptive-rdo"))]
                    let (t, n, r, m) = {
                        let _ = prune_small;
                        super::dc_tree_learn::tree_tokens_with_ac_metadata_prefix(
                            &wp_dc_tree,
                            wp_dc_num_contexts,
                            num_dc_groups,
                            ac_meta_kind,
                            self.profile.ma_root_split_2ndg,
                        )
                    };
                    (t, n, r, m, Vec::new())
                }
            };

            learned_tree_tokens = Some(wrapped_tokens);
            total_contexts = num_ctx;
            ac_meta_ctx_map = ctx_map;

            #[cfg(feature = "debug-tokens")]
            eprintln!(
                "WP fixed DC tree: dc_contexts={}, total={}, dc_remap={:?}, ac_map={:?}",
                wp_dc_num_contexts, total_contexts, dc_remap, ac_meta_ctx_map
            );

            wp_dc_state = Some((wp_dc_tree, dc_remap));
            learned_dc_state = None;
            merged_dc_state = None;

            // Tokenize stream 0 against a standalone conversion of the
            // learned global subtree, with leaf `context_id`s patched
            // to the merged-BFS numbering (`global_ctx_map` is indexed
            // by `JxlTree` node index; `to_property_tree` preserves
            // indices 1:1).
            global_stream_state = match global_built {
                Some((gimg, gtree, gtransforms)) => {
                    let mut prop_tree = crate::modular::ma_libjxl::to_property_tree(&gtree);
                    for (i, n) in prop_tree.iter_mut().enumerate() {
                        if n.property < 0 {
                            n.context_id = global_ctx_map[i];
                        }
                    }
                    let toks = self.tokenize_global_stream(&gimg, &prop_tree)?;
                    Some((toks, gtransforms))
                }
                None => None,
            };
        }

        let _t_tok_dc_setup = _t0.elapsed().as_secs_f64() * 1000.0;
        let _t_co = crate::clock::Instant::now();
        // Compute custom coefficient orders if enabled and image is large enough.
        // Required by AC-coefficient tokenization (inside the per-DC-group
        // loop below), so must be computed before that loop runs.
        let mut tuning_zero_counts: Option<Vec<Vec<Vec<i64>>>> = None;
        #[cfg(feature = "adaptive-rdo")]
        let allow_custom_orders = adaptive_policy.is_none_or(|p| p.budgets.coeff_orders);
        #[cfg(not(feature = "adaptive-rdo"))]
        let allow_custom_orders = true;
        let (mut custom_order_map, mut used_orders) = if allow_custom_orders
            && (self.custom_orders || self.profile.coeff_orders_libjxl_parity)
            && (xsize_blocks >= 5 || ysize_blocks >= 5)
        {
            let strict_coeff_orders = self.profile.coeff_orders_libjxl_parity;
            // Strict: replicate libjxl `ComputeCoeffOrder`'s deterministic
            // ~50% xorshift128+ block subsample (effort <= 7, DCT8-only
            // customizable) — including its `ac_offset`-only-advances-on-
            // sample behaviour. Falls back to full counting when the
            // subsample does not apply.
            let sampled = strict_coeff_orders.then(|| {
                super::coeff_order::count_zero_coefficients_libjxl_sampled(
                    quant_ac,
                    ac_strategy,
                    xsize_blocks,
                    ysize_blocks,
                    self.profile.effort,
                )
            });
            let zero_counts = match sampled.flatten() {
                Some(zc) => zc,
                None => super::coeff_order::count_zero_coefficients(
                    quant_ac,
                    ac_strategy,
                    xsize_blocks,
                    ysize_blocks,
                    self.budget.as_ref().is_some_and(|b| b.is_fallible()),
                )?,
            };
            let (orders, mut used) = super::coeff_order::compute_custom_orders_with_options(
                &zero_counts,
                // W44-201: skip buckets 3 (DCT32x32) and 6
                // (DCT32x16/DCT16x32) from cost-benefit admission when
                // the Zenjxl-default gate is on. Libjxl strategy keeps
                // the gate off to preserve libjxl-parity behaviour.
                self.resolved_improvements
                    .coeff_orders_disable_large_buckets,
                // W44-205: extension — skip medium buckets 2 (DCT16x16)
                // and 4 (DCT16x8/DCT8x16) too, same Zenjxl default,
                // same libjxl-parity opt-out on Libjxl strategy.
                self.resolved_improvements
                    .coeff_orders_disable_medium_buckets,
                // libjxl admits on `is_nondefault` alone (no cost-benefit
                // gate) — `unconditional_emit` under strict parity.
                strict_coeff_orders,
            );
            // libjxl `ComputeUsedOrders` early-returns {1,1} at
            // tier >= kFalcon (effort <= 3): only the DCT8 bucket may
            // carry a custom order there.
            if strict_coeff_orders && self.profile.effort <= 3 {
                used &= 1;
            }
            #[cfg(feature = "adaptive-rdo")]
            if self.adaptive_rdo
                && self.custom_orders
                && (adaptive_joint_hf || adaptive_multipass_hf)
            {
                adaptive_order_proposal = Some(super::coeff_order::extraslow_order_proposal(
                    &zero_counts,
                    ac_strategy,
                    (xsize_blocks, ysize_blocks),
                ));
                adaptive_derived_orders = Some(super::coeff_order::extraslow_orders(
                    &zero_counts,
                    ac_strategy,
                    (xsize_blocks, ysize_blocks),
                ));
            }
            if run_wire_trials {
                tuning_zero_counts = Some(zero_counts);
            }
            if used != 0 {
                (Some(orders), used)
            } else {
                (None, 0u32)
            }
        } else {
            (None, 0u32)
        };

        let _ms_co = _t_co.elapsed().as_secs_f64() * 1000.0;
        let _t_bcm = crate::clock::Instant::now();
        // Compute content-adaptive block context map.
        // Required by AC-coefficient tokenization (inside the per-DC-group
        // loop below).
        let mut block_ctx_map = if self.lossy_tuning == crate::api::LossyTuning::Ssim2
            && super::tuning_policy::ssim2_knobs().bcm_15_ctx
        {
            super::ac_context::BlockCtxMap::libjxl_default()
        } else {
            let bcm_dist = if self.lossy_tuning == crate::api::LossyTuning::Ssim2
                && super::tuning_policy::ssim2_knobs().bcm_no_dist_scale
            {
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
                // W44-133 Chunk G: route small-image fallback through
                // libjxl 15-cluster default when `EncoderStrategy::Libjxl`
                // is selected. Default Zenjxl (`false`) is byte-identical.
                self.resolved_improvements.block_ctx_map_15_cluster,
                // W45-RECON part 9: 0-based (raw_quant - 1) QF histogram
                // bins under Libjxl parity; all other strategies keep the
                // historical 1-based binning.
                self.profile.bcm_qf_zero_based,
            )
        };

        let _ms_bcm = _t_bcm.elapsed().as_secs_f64() * 1000.0;
        let _t_ac_tok = crate::clock::Instant::now();
        // ── Progressive pass configuration (resolved above) ──
        #[cfg(feature = "debug-tokens")]
        eprintln!(
            "[PROGRESSIVE] mode={:?}, num_passes={}, num_groups={}",
            self.progressive, num_passes, num_groups
        );

        // Override num_sections for progressive: each pass has its own HfGroup sections
        let num_sections = 2 + num_dc_groups + num_groups * num_passes;

        // ── Per-DC-group token collection (chunk 8a) ──
        //
        // For each DC group, parallel task returns:
        //   (dc_tokens, ac_meta_tokens, Vec<(ac_global_idx, Vec<pass_tokens>)>)
        //
        // The contained AC groups are 8×8 = 64 per DC group (clamped
        // at image edges). Their global indices are
        // `ac_gy * xsize_groups + ac_gx`, which is the same index space
        // downstream consumers use.
        let ac_groups_per_dc = DC_GROUP_DIM_IN_BLOCKS / GROUP_DIM_IN_BLOCKS;
        debug_assert_eq!(ac_groups_per_dc, 8);

        // `dc_group_results[dc_idx] = (dc_tokens, ac_meta_tokens, ac_group_tokens)`
        // where `ac_group_tokens: Vec<(global_ac_idx, Vec<Vec<Token>>)>`
        // — one entry per contained AC group, holding its per-pass token
        // vectors. Empty when the DC group has no AC groups (cannot
        // happen for a non-degenerate frame; defensive).
        type AcGroupTokens = (usize, Vec<Vec<Token>>);
        type DcGroupTokenResult = (Vec<Token>, Vec<Token>, Vec<AcGroupTokens>);

        // Snapshot the budget as a `Copy` `Option<&Arc<…>>` so the parallel
        // closure can thread it into the DC-token collectors without capturing
        // `&self`. `parallel_map_result` short-circuits on the first
        // allocation failure; the infallible path stays byte-identical.
        let dc_budget = self.budget.as_ref();
        let dc_group_results: Vec<DcGroupTokenResult> =
            crate::parallel::parallel_map_result(num_dc_groups, |dc_group_idx| {
                crate::error::check_stop(stop)?;
                let dc_gx = dc_group_idx % xsize_dc_groups;
                let dc_gy = dc_group_idx / xsize_dc_groups;

                // 1) DC + AC-metadata tokens for this DC group.
                let (dc_tokens, ac_meta_tokens) =
                    if let Some((stream_images, merged_tree)) = merged_dc_state.as_ref() {
                        tokenize_dc_group_libjxl(
                            dc_group_idx,
                            num_dc_groups,
                            stream_images,
                            merged_tree,
                            dc_budget,
                        )?
                    } else if let Some((learned_tree, dc_ctx_remap)) = learned_dc_state.as_ref() {
                        tokenize_dc_group_learned(
                            dc_group_idx,
                            xsize_blocks,
                            ysize_blocks,
                            xsize_dc_groups,
                            quant_dc,
                            quant_field,
                            cfl_map,
                            ac_strategy,
                            sharpness_map,
                            learned_tree,
                            dc_ctx_remap,
                            &ac_meta_ctx_map,
                            ac_meta_kind,
                            dc_budget,
                        )?
                    } else if let Some((wp_dc_tree, dc_ctx_remap)) = wp_dc_state.as_ref() {
                        tokenize_dc_group_wp(
                            dc_group_idx,
                            xsize_blocks,
                            ysize_blocks,
                            xsize_dc_groups,
                            quant_dc,
                            quant_field,
                            cfl_map,
                            ac_strategy,
                            sharpness_map,
                            wp_dc_tree,
                            dc_ctx_remap,
                            &ac_meta_ctx_map,
                            ac_meta_kind,
                            dc_budget,
                        )?
                    } else {
                        tokenize_dc_group_lf_frame(
                            dc_group_idx,
                            xsize_blocks,
                            ysize_blocks,
                            xsize_dc_groups,
                            quant_field,
                            cfl_map,
                            ac_strategy,
                            sharpness_map,
                            &ac_meta_ctx_map,
                            ac_meta_kind,
                        )?
                    };

                // 2) AC-coefficient tokens for each contained AC group.
                // AC groups are 256×256 px (32×32 blocks). A DC group is
                // 2048×2048 px (256×256 blocks) = 8×8 AC groups. At
                // image edges some rows/cols of the DC group's AC-group
                // grid may be absent — clamp to `xsize_groups` /
                // `ysize_groups`.
                let ac_gx_start = dc_gx * ac_groups_per_dc;
                let ac_gy_start = dc_gy * ac_groups_per_dc;
                let ac_gx_end = (ac_gx_start + ac_groups_per_dc).min(xsize_groups);
                let ac_gy_end = (ac_gy_start + ac_groups_per_dc).min(ysize_groups);

                // Raster order within the DC region (ac_gy outer, ac_gx
                // inner) — global indices are still
                // `ac_gy * xsize_groups + ac_gx`, so downstream sees the
                // same ordering as before.
                //
                // Run in PARALLEL over that grid. `tokenize_ac_group` takes only
                // shared references plus its own group index and returns that
                // group's tokens, so no iteration observes another's work and
                // `parallel_map` collects in index order — the resulting vector
                // is element-for-element what the nested loop produced.
                //
                // Same structural reason as the pass-2 HF-group fix: the outer
                // `parallel_map_result(num_dc_groups, ..)` is the only other
                // parallelism here and a DC group is 2048x2048 px, so at 1024^2
                // and 2048^2 there is exactly ONE and this loop was the whole
                // serial tail. `ac_tok` measured 9.7 -> 9.5 ms from threads=1 to
                // threads=8 at 2048^2 e5 before this.
                let ac_cols = ac_gx_end.saturating_sub(ac_gx_start);
                let ac_rows = ac_gy_end.saturating_sub(ac_gy_start);
                let ac_count = ac_cols * ac_rows;
                let ac_group_tokens: Vec<AcGroupTokens> =
                    crate::parallel::parallel_map(ac_count, |i| {
                        let ac_gy = ac_gy_start + i / ac_cols;
                        let ac_gx = ac_gx_start + i % ac_cols;
                        let global_ac_idx = ac_gy * xsize_groups + ac_gx;
                        let per_pass = tokenize_ac_group_with_salience(
                            global_ac_idx,
                            xsize_blocks,
                            ysize_blocks,
                            xsize_groups,
                            quant_ac,
                            nzeros,
                            raw_nzeros,
                            quant_field,
                            ac_strategy,
                            &block_ctx_map,
                            custom_order_map.as_deref(),
                            used_orders,
                            &pass_config,
                            self.salience_prog_plan.as_ref(),
                        );
                        (global_ac_idx, per_pass)
                    });

                crate::error::Result::Ok((dc_tokens, ac_meta_tokens, ac_group_tokens))
            })?;

        // Strict stream images and their merged tree are only needed to
        // collect residuals. Entropy construction/emission consume the owned
        // tokens, so do not retain this scratch through those phases.
        drop(merged_dc_state);

        // ── Aggregate per-DC-group results into whole-image vectors ──
        //
        // Downstream consumers (`build_dc`, `build_ac_codes`,
        // `write_dc_group_from_tokens`, `encode_ac_group_section`,
        // LZ77, histogram clustering) read these in the original
        // whole-image shape. Chunk-8a preserves that shape exactly so
        // the output bitstream is byte-identical to the pre-refactor
        // path. Chunks 8b/8c will replace some of these consumers
        // with per-DC-group emit paths.
        let mut dc_tokens_per_group: Vec<Vec<Token>> = Vec::with_capacity(num_dc_groups);
        let mut ac_metadata_tokens_per_group: Vec<Vec<Token>> = Vec::with_capacity(num_dc_groups);
        // Pre-allocate per-pass AC sections in global-AC-index order.
        // Each slot is filled exactly once during aggregation.
        let mut ac_section_tokens_per_pass: Vec<Vec<Vec<Token>>> = (0..num_passes)
            .map(|_| vec![Vec::new(); num_groups])
            .collect();

        for (dc_tokens, ac_meta_tokens, ac_group_tokens) in dc_group_results {
            dc_tokens_per_group.push(dc_tokens);
            ac_metadata_tokens_per_group.push(ac_meta_tokens);
            for (global_ac_idx, per_pass) in ac_group_tokens {
                debug_assert!(global_ac_idx < num_groups);
                for (pass, tokens) in per_pass.into_iter().enumerate() {
                    debug_assert!(pass < num_passes);
                    ac_section_tokens_per_pass[pass][global_ac_idx] = tokens;
                }
            }
        }

        // Sanity: every AC-group slot must have been filled. This holds
        // for any non-degenerate frame (num_groups >= 1) because every
        // AC group belongs to exactly one DC group. If this fires we
        // have an off-by-one in the contained-AC-group window above.
        #[cfg(debug_assertions)]
        for (pass, sections) in ac_section_tokens_per_pass.iter().enumerate() {
            debug_assert_eq!(
                sections.len(),
                num_groups,
                "per-DC-group aggregation lost AC sections at pass {}",
                pass
            );
        }

        let _t_tok_dc = _t_tok_dc_setup; // legacy phase label (DC tree setup ms)
        let _ms_ac_tok = _t_ac_tok.elapsed().as_secs_f64() * 1000.0;
        let _t_lz77 = crate::clock::Instant::now();
        // ── Apply LZ77 if enabled (ANS only, before building codes) ──

        let use_lz77 = self.enable_lz77 && self.use_ans;

        // Per-stream LZ77 method split. libjxl applies a *different*
        // `lz77_method` to the DC/AC-metadata modular stream than to the
        // AC coefficient token stream:
        //
        //   * DC modular stream — `HistogramParams::ForModular`
        //     (enc_ans.cc:1344-1383): for VarDCT (`modular_mode=false`)
        //     the fast branch yields `kNone` at effort <= 7; kKitten
        //     (effort 8) falls to `kLZ77` (greedy hash-chain); effort
        //     >= 9 (<= kTortoise) takes `kOptimal`.
        //   * AC token stream — `HistogramParams(tier, num_ctx)`
        //     overridden at enc_frame.cc:1290-1292: `kNone` at
        //     `speed_tier > kTortoise` (effort <= 8), otherwise the
        //     struct default `kRLE` survives — i.e. RLE-only at
        //     effort >= 9, never greedy/optimal.
        //
        // Under `EncoderStrategy::Libjxl` (`entropy_codes_libjxl_parity`)
        // the DC gate also overrides `enable_lz77`, mirroring libjxl's
        // unconditional e8 `kLZ77`. Zenjxl keeps the single profile
        // method on both streams.
        let (dc_lz77_method, ac_lz77_method) = if self.profile.entropy_codes_libjxl_parity {
            let dc = match self.effort {
                0..=7 => None,
                8 => Some(crate::entropy_coding::lz77::Lz77Method::Greedy),
                _ => Some(crate::entropy_coding::lz77::Lz77Method::Optimal),
            };
            let ac = (self.effort >= 9).then_some(crate::entropy_coding::lz77::Lz77Method::Rle);
            (dc, ac)
        } else {
            let m = use_lz77.then_some(self.lz77_method);
            (m, m)
        };
        #[cfg(feature = "__internal_recon_hook")]
        let dc_lz77_trial = if self.effort == 12
            && self.lossy_tuning == crate::api::LossyTuning::Ssim2
            && !self.profile.entropy_codes_libjxl_parity
            && self.use_ans
            && extras.is_empty()
            && !self.use_lf_frame
            && num_passes == 1
            && frame_options.is_none()
        {
            use crate::entropy_coding::lz77::Lz77Method;
            match std::env::var("IMAZEN_JXLRDO_LF_LZ77").as_deref() {
                Ok("rle-v1") => Some(Lz77Method::Rle),
                Ok("optimal-v1") => Some(Lz77Method::Optimal),
                _ => None,
            }
        } else {
            None
        };
        #[cfg(feature = "__internal_recon_hook")]
        let dc_lz77_method = dc_lz77_trial.or(dc_lz77_method);
        #[cfg(feature = "adaptive-rdo")]
        let (dc_lz77_method, ac_lz77_method) =
            if adaptive_policy.is_some_and(|p| !p.budgets.joint_hf_race) {
                (None, None)
            } else {
                (dc_lz77_method, ac_lz77_method)
            };
        let mut dc_lz77_params: Option<crate::entropy_coding::lz77::Lz77Params> = None;
        let mut ac_lz77_params_per_pass: Vec<Option<crate::entropy_coding::lz77::Lz77Params>> =
            vec![None; num_passes];

        // Distance multiplier for special distance codes.
        // The decoder derives dist_multiplier = max(channel_widths) for each
        // modular subimage. The encoder must use the same multiplier so that
        // LZ77 distance symbols are interpreted correctly.
        //
        // DC subimage channels: 3 DC planes, each width = xsize_blocks
        // AC metadata subimage channels: EPF (w/64), CfL (w/64), BlockInfo (nb_blocks), QF (w/8)
        // AC VarDCT coefficients: not modular, decoder passes dist_multiplier=0
        let _dc_distance_multiplier = xsize_blocks as i32;
        let ac_distance_multiplier = 0i32;

        if dc_lz77_method.is_some() || ac_lz77_method.is_some() {
            #[cfg(feature = "debug-tokens")]
            eprintln!(
                "[LZ77] Attempting LZ77 dc={:?} ac={:?} ({} DC groups, {} AC groups)",
                dc_lz77_method, ac_lz77_method, num_dc_groups, num_groups
            );

            // Apply LZ77 to DC token streams (each DC group independently)
            // Use actual merged tree context count (WP DC + AC metadata), not old constant.
            let dc_num_ctx = total_contexts as usize;
            if let Some(dc_method) = dc_lz77_method {
                let merged_dc = {
                    let mut m = Vec::new();
                    for section in &dc_tokens_per_group {
                        m.extend_from_slice(section);
                    }
                    for section in &ac_metadata_tokens_per_group {
                        m.extend_from_slice(section);
                    }
                    m
                };
                #[cfg(feature = "debug-tokens")]
                eprintln!(
                    "[LZ77] DC merged tokens: {}, num_contexts: {}",
                    merged_dc.len(),
                    dc_num_ctx
                );

                if let Some((lz77_tokens, params)) = crate::entropy_coding::lz77::apply_lz77(
                    &merged_dc,
                    dc_num_ctx,
                    false,
                    dc_method,
                    _dc_distance_multiplier,
                    self.budget.as_ref(),
                )? {
                    #[cfg(feature = "debug-tokens")]
                    eprintln!(
                        "[LZ77] DC LZ77 ACTIVATED: {} -> {} tokens",
                        merged_dc.len(),
                        lz77_tokens.len()
                    );
                    // Re-split LZ77 tokens back into per-group
                    // For now, store merged LZ77 tokens and use single-group split
                    dc_lz77_params = Some(params);
                    // Replace per-group tokens with LZ77 versions
                    // (apply per-group independently for correct splitting)
                    let mut new_dc_per_group = Vec::with_capacity(num_dc_groups);
                    let mut new_md_per_group = Vec::with_capacity(num_dc_groups);
                    for i in 0..num_dc_groups {
                        // Compute per-group DC channel width for distance multiplier.
                        // DC subimage channels have width = group's block width.
                        let dc_gx = i % xsize_dc_groups;
                        let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
                        let end_bx = (start_bx + DC_GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
                        let group_dc_width = (end_bx - start_bx) as i32;

                        if let Some((lz77_dc, _)) = crate::entropy_coding::lz77::apply_lz77(
                            &dc_tokens_per_group[i],
                            dc_num_ctx,
                            false,
                            dc_method,
                            group_dc_width,
                            self.budget.as_ref(),
                        )? {
                            new_dc_per_group.push(lz77_dc);
                        } else {
                            new_dc_per_group.push(dc_tokens_per_group[i].clone());
                        }

                        // AC metadata subimage has channels with different widths.
                        // Compute max(channel_widths) to match decoder's dist_multiplier.
                        let dc_gy = i / xsize_dc_groups;
                        let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
                        let end_by = (start_by + DC_GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
                        let region_xblocks = end_bx - start_bx;
                        let mut num_ac_blocks = 0u32;
                        for ry in start_by..end_by {
                            for rx in start_bx..end_bx {
                                if ac_strategy.is_first(rx, ry) {
                                    num_ac_blocks += 1;
                                }
                            }
                        }
                        // Metadata channels: EPF (w/8), CfL (w/8), BlockInfo (nb_blocks x 2), QF (bw x bh)
                        let epf_w = (region_xblocks * BLOCK_DIM).div_ceil(64) as u32;
                        let qf_w = region_xblocks as u32;
                        let md_dist_mult = epf_w.max(num_ac_blocks).max(qf_w) as i32;

                        if let Some((lz77_md, _)) = crate::entropy_coding::lz77::apply_lz77(
                            &ac_metadata_tokens_per_group[i],
                            dc_num_ctx,
                            false,
                            dc_method,
                            md_dist_mult,
                            self.budget.as_ref(),
                        )? {
                            new_md_per_group.push(lz77_md);
                        } else {
                            new_md_per_group.push(ac_metadata_tokens_per_group[i].clone());
                        }
                    }
                    dc_tokens_per_group = new_dc_per_group;
                    ac_metadata_tokens_per_group = new_md_per_group;
                    let _ = lz77_tokens; // merged version not needed, per-group applied
                } else {
                    #[cfg(feature = "debug-tokens")]
                    eprintln!("[LZ77] DC LZ77 not beneficial (threshold not met)");
                }
            }

            // Apply LZ77 to AC token streams per-pass (each pass independently)
            let ac_num_ctx = block_ctx_map.num_ac_contexts();
            if let Some(ac_method) = ac_lz77_method {
                for pass in 0..num_passes {
                    let merged_ac = {
                        let mut m = Vec::new();
                        for section in &ac_section_tokens_per_pass[pass] {
                            m.extend_from_slice(section);
                        }
                        m
                    };
                    #[cfg(feature = "debug-tokens")]
                    eprintln!(
                        "[LZ77] AC pass {} merged tokens: {}, num_contexts: {}",
                        pass,
                        merged_ac.len(),
                        ac_num_ctx
                    );

                    if let Some((_lz77_tokens, params)) = crate::entropy_coding::lz77::apply_lz77(
                        &merged_ac,
                        ac_num_ctx,
                        false,
                        ac_method,
                        ac_distance_multiplier,
                        self.budget.as_ref(),
                    )? {
                        #[cfg(feature = "debug-tokens")]
                        eprintln!(
                            "[LZ77] AC pass {} LZ77 ACTIVATED: {} -> {} tokens",
                            pass,
                            merged_ac.len(),
                            _lz77_tokens.len()
                        );
                        ac_lz77_params_per_pass[pass] = Some(params);
                        let mut new_sections = Vec::with_capacity(num_groups);
                        for tokens in &ac_section_tokens_per_pass[pass] {
                            if let Some((lz77_ac, _)) = crate::entropy_coding::lz77::apply_lz77(
                                tokens,
                                ac_num_ctx,
                                false,
                                ac_method,
                                ac_distance_multiplier,
                                self.budget.as_ref(),
                            )? {
                                new_sections.push(lz77_ac);
                            } else {
                                new_sections.push(tokens.clone());
                            }
                        }
                        ac_section_tokens_per_pass[pass] = new_sections;
                    } else {
                        #[cfg(feature = "debug-tokens")]
                        eprintln!(
                            "[LZ77] AC pass {} LZ77 not beneficial (threshold not met)",
                            pass
                        );
                    }
                }
            }
        }

        let _ms_lz77 = _t_lz77.elapsed().as_secs_f64() * 1000.0;
        let _t_codes = crate::clock::Instant::now();
        // ── Build optimal codes ──

        // Merge all DC section tokens (DC + AC metadata) for frequency counting
        // When using a learned DC tree, the number of contexts is:
        //   AC metadata contexts (0-10) + learned tree contexts (11+)
        // The decoder's MaConfig::parse reads Decoder::parse(ctx) where ctx is the number of tree leaves.
        // total_contexts from kWPFixedDC tree includes AC metadata (11) + DC tree contexts
        let base_dc_contexts = total_contexts as usize;
        let dc_num_contexts = if dc_lz77_params.is_some() {
            base_dc_contexts + 1 // +1 for LZ77 distance context
        } else {
            base_dc_contexts
        };
        // Build entropy codes by iterating per-group tokens without merging.
        // This avoids allocating a merged Vec (which can be hundreds of MB).
        //
        // The DC code build and the per-pass AC code builds are independent
        // (they read disjoint token streams and write distinct outputs). Run
        // them in parallel via rayon::join: at 12 MP this drops ~40 ms off
        // the sequential build_codes phase.
        let base_ac_num_contexts = block_ctx_map.num_ac_contexts();
        let build_dc = || -> Result<BuiltEntropyCode> {
            // libjxl `ComputeTokens` concatenates per-stream token lists
            // in stream-id order for the shared code's histograms —
            // Global(0) first, then VarDCTDC, then ACMetadata
            // (`enc_modular.cc:1275-1291`).
            let dc_groups: Vec<&[Token]> = global_stream_state
                .as_ref()
                .map(|(t, _)| t.as_slice())
                .into_iter()
                .chain(dc_tokens_per_group.iter().map(|v| v.as_slice()))
                .chain(ac_metadata_tokens_per_group.iter().map(|v| v.as_slice()))
                .collect();
            // libjxl enc_ans.cc auto choice: prefix codes for tiny or
            // fully-deterministic streams (see
            // prefix_beats_ans_for_token_groups). Streams carrying LZ77
            // params stay ANS — our LZ77 writer is ANS-only.
            //
            // Strict `EncoderStrategy::Libjxl`
            // (`entropy_codes_libjxl_parity`): the DC/AC-metadata
            // modular stream is ANS-eligible regardless of the VarDCT
            // `use_ans` effort flag — libjxl's
            // `HistogramParams::ForModular` never effort-gates the
            // modular stream's ANS choice (kFast clustering at
            // effort <= 7 → `use_prefix_code` fires only for <100
            // tokens or all-singleton histograms). Only the AC stream
            // is effort-gated in libjxl (`HistogramParams(tier)`
            // kFastest at effort <= 2 → prefix), which the shared
            // `use_ans` schedule already mirrors.
            let dc_ans_eligible = self.use_ans || self.profile.entropy_codes_libjxl_parity;
            let dc_use_ans = dc_ans_eligible
                && (dc_lz77_params.is_some()
                    || !crate::entropy_coding::encode::prefix_beats_ans_for_token_groups(
                        &dc_groups,
                        dc_num_contexts,
                    ));
            // libjxl `HistogramParams::ForModular` (enc_ans.cc:1361-1366):
            // `extra_dc_precision[0] != 0` → `uint_method = kFast`, i.e.
            // the shared modular code (DC + AC-metadata) gets per-cluster
            // HybridUint optimization whenever nl_dc is active
            // (e4+ libjxl, e1-e7 Zenjxl). Verified vs cjxl v0.12.0:
            // nature_128 e4 emits {4,1,2}/{0,0,0} configs (kFast
            // candidates), not the kNone default (4,2,0).
            let dc_optimize_uint =
                self.profile.optimize_uint_configs_vardct || self.profile.extra_dc_precision > 0;
            // libjxl `ForModular` uint method: the `kFast` selection above
            // applies to tier > kKitten (effort ≤ 7); at kKitten and slower
            // (effort ≥ 8) the params fall through to the `kBest` default.
            let dc_uint_method = if self.profile.entropy_codes_libjxl_parity && self.effort >= 8 {
                crate::entropy_coding::encode::UintConfigMethod::Best
            } else if dc_optimize_uint {
                crate::entropy_coding::encode::UintConfigMethod::Fast
            } else {
                crate::entropy_coding::encode::UintConfigMethod::None
            };
            // libjxl `ForModular` clustering: `kFast` at effort ≤ 7, `kBest`
            // (pair-merge) at effort ≥ 8.
            let dc_enhanced_clustering = self.profile.enhanced_clustering_vardct
                || (self.profile.entropy_codes_libjxl_parity && self.effort >= 8);
            #[cfg(feature = "adaptive-rdo")]
            let dc_fast_ans = adaptive_policy.is_some_and(|p| p.rate_model.fast_ans);
            #[cfg(not(feature = "adaptive-rdo"))]
            let dc_fast_ans = false;
            #[cfg(feature = "adaptive-rdo")]
            let dc_coarse_ans = adaptive_policy.is_some_and(|p| p.rate_model.coarse_ans_clustering);
            #[cfg(not(feature = "adaptive-rdo"))]
            let dc_coarse_ans = false;
            #[cfg(feature = "adaptive-rdo")]
            let dc_ans_strategy =
                if dc_fast_ans || adaptive_policy.is_some_and(|p| !p.rate_model.ans_exhaustive) {
                    crate::entropy_coding::ans::ANSHistogramStrategy::Fast
                } else {
                    self.profile.ans_histogram_strategy_vardct
                };
            #[cfg(not(feature = "adaptive-rdo"))]
            let dc_ans_strategy = self.profile.ans_histogram_strategy_vardct;
            Ok(if dc_use_ans {
                let dc_ans_opts = crate::entropy_coding::encode::AnsBuildOptions {
                    enhanced_clustering: dc_enhanced_clustering && !dc_fast_ans,
                    optimize_uint_configs: dc_optimize_uint && !dc_fast_ans,
                    total_pixel_hint: None,
                    ans_strategy: dc_ans_strategy,
                    libjxl_params: self.profile.entropy_codes_libjxl_parity,
                };
                BuiltEntropyCode::Ans(if dc_coarse_ans {
                    crate::entropy_coding::encode::build_entropy_code_ans_from_token_groups_coarse_stop(
                        &dc_groups,
                        dc_num_contexts,
                        dc_lz77_params.as_ref(),
                        dc_ans_opts,
                        stop,
                    )?
                } else {
                    crate::entropy_coding::encode::build_entropy_code_ans_from_token_groups_with_strategy_stop(
                        &dc_groups,
                        dc_num_contexts,
                        dc_lz77_params.as_ref(),
                        dc_ans_opts,
                        stop,
                    )?
                })
            } else {
                // libjxl runs `ChooseUintConfigs` for prefix streams too
                // (`enc_ans.cc` — config selection precedes the prefix/ANS
                // split), so the Huffman path gets the same `kFast` method
                // the ANS branch applies under `dc_optimize_uint`.
                // libjxl `HistogramParams::ForModular` clustering for the
                // DC/modular stream: `kFast` at effort ≤ 7, `kBest` at 8+.
                let dc_clustering = if self.profile.entropy_codes_libjxl_parity {
                    crate::entropy_coding::encode::PrefixClustering::Libjxl(if self.effort >= 8 {
                        crate::entropy_coding::cluster::ClusteringType::Best
                    } else {
                        crate::entropy_coding::cluster::ClusteringType::Fast
                    })
                } else {
                    match self.profile.enhanced_clustering_vardct {
                        true => crate::entropy_coding::encode::PrefixClustering::Libjxl(
                            crate::entropy_coding::cluster::ClusteringType::Best,
                        ),
                        false => crate::entropy_coding::encode::PrefixClustering::Legacy,
                    }
                };
                let mut dc_code = crate::entropy_coding::encode::build_entropy_code_from_token_groups_with_clustering(
                    &dc_groups,
                    dc_num_contexts,
                    dc_clustering,
                    dc_lz77_params.as_ref(),
                    dc_uint_method,
                    128,
                );
                dc_code.libjxl_log_alpha = self.profile.entropy_codes_libjxl_parity;
                BuiltEntropyCode::Huffman(dc_code)
            })
        };
        let build_ac_codes = |contexts: usize,
                              sections: &[Vec<Vec<Token>>],
                              lz77: &[Option<crate::entropy_coding::lz77::Lz77Params>]|
         -> Result<Vec<BuiltEntropyCode>> {
            crate::parallel::parallel_map_result(num_passes, |pass| {
                let ac_num_contexts = if lz77[pass].is_some() {
                    contexts + 1
                } else {
                    contexts
                };
                let ac_groups: Vec<&[Token]> =
                    sections[pass].iter().map(|v| v.as_slice()).collect();
                // Same libjxl auto choice as the DC code above.
                let ac_use_ans = self.use_ans
                    && (lz77[pass].is_some()
                        || !crate::entropy_coding::encode::prefix_beats_ans_for_token_groups(
                            &ac_groups,
                            ac_num_contexts,
                        ));
                Ok(if ac_use_ans {
                    let optimize = self.profile.optimize_uint_configs_vardct;
                    #[cfg(feature = "__external_metric")]
                    let trial = photo_ac_uint_trial(
                        &self.profile,
                        num_passes,
                        lz77[pass].is_some(),
                        std::env::var_os("IMAZEN_JXLRDO_TOKEN").as_deref(),
                    );
                    #[cfg(feature = "__external_metric")]
                    let optimize = optimize || trial;
                    #[cfg(feature = "adaptive-rdo")]
                    let ac_fast_ans = adaptive_policy.is_some_and(|p| p.rate_model.fast_ans);
                    #[cfg(not(feature = "adaptive-rdo"))]
                    let ac_fast_ans = false;
                    #[cfg(feature = "adaptive-rdo")]
                    let ac_coarse_ans =
                        adaptive_policy.is_some_and(|p| p.rate_model.coarse_ans_clustering);
                    #[cfg(not(feature = "adaptive-rdo"))]
                    let ac_coarse_ans = false;
                    #[cfg(feature = "adaptive-rdo")]
                    let ac_ans_strategy = if ac_fast_ans
                        || adaptive_policy.is_some_and(|p| !p.rate_model.ans_exhaustive)
                    {
                        crate::entropy_coding::ans::ANSHistogramStrategy::Fast
                    } else {
                        self.profile.ans_histogram_strategy_vardct
                    };
                    #[cfg(not(feature = "adaptive-rdo"))]
                    let ac_ans_strategy = self.profile.ans_histogram_strategy_vardct;
                    let accurate_ans = !ac_fast_ans
                        && (self.profile.entropy_codes_libjxl_parity
                            || (self.lossy_tuning == crate::api::LossyTuning::Ssim2
                                && super::tuning_policy::ssim2_knobs().hf_accurate_ans));
                    let ac_ans_opts = crate::entropy_coding::encode::AnsBuildOptions {
                        enhanced_clustering: self.profile.enhanced_clustering_vardct
                            && !ac_fast_ans,
                        optimize_uint_configs: optimize && !ac_fast_ans,
                        total_pixel_hint: None,
                        ans_strategy: ac_ans_strategy,
                        libjxl_params: accurate_ans,
                    };
                    let code = if ac_coarse_ans {
                        crate::entropy_coding::encode::build_entropy_code_ans_from_token_groups_coarse_stop(
                            &ac_groups,
                            ac_num_contexts,
                            lz77[pass].as_ref(),
                            ac_ans_opts,
                            stop,
                        )?
                    } else {
                        crate::entropy_coding::encode::build_entropy_code_ans_from_token_groups_with_strategy_stop(
                            &ac_groups,
                            ac_num_contexts,
                            lz77[pass].as_ref(),
                            ac_ans_opts,
                            stop,
                        )?
                    };
                    #[cfg(all(feature = "__external_metric", feature = "__env_var_diagnostics"))]
                    if trial {
                        let changed = code
                            .uint_configs
                            .iter()
                            .filter(|c| {
                                (c.split_exponent, c.msb_in_token, c.lsb_in_token) != (4, 2, 0)
                            })
                            .count();
                        eprintln!(
                            "ac-uint-fast-v1 pass={pass} nondefault={changed} histograms={}",
                            code.uint_configs.len()
                        );
                    }
                    BuiltEntropyCode::Ans(code)
                } else {
                    // libjxl `HistogramParams(tier)` for the AC stream
                    // (`enc_ans_params.h`): `kFastest` clustering
                    // (≤4 clusters, which also selects the prefix coder
                    // upstream) at `tier > kFalcon` (effort ≤ 2), `kFast`
                    // through kKitten (effort ≤ 8), `kBest` at kTortoise+.
                    let ac_clustering = if self.profile.entropy_codes_libjxl_parity {
                        crate::entropy_coding::encode::PrefixClustering::Libjxl(match self.effort {
                            0..=2 => crate::entropy_coding::cluster::ClusteringType::Fastest,
                            3..=8 => crate::entropy_coding::cluster::ClusteringType::Fast,
                            _ => crate::entropy_coding::cluster::ClusteringType::Best,
                        })
                    } else {
                        match self.profile.enhanced_clustering_vardct {
                            true => crate::entropy_coding::encode::PrefixClustering::Libjxl(
                                crate::entropy_coding::cluster::ClusteringType::Best,
                            ),
                            false => crate::entropy_coding::encode::PrefixClustering::Legacy,
                        }
                    };
                    let mut ac_code = crate::entropy_coding::encode::build_entropy_code_from_token_groups_with_clustering(
                        &ac_groups,
                        ac_num_contexts,
                        ac_clustering,
                        lz77[pass].as_ref(),
                        if self.profile.optimize_uint_configs_vardct {
                            crate::entropy_coding::encode::UintConfigMethod::Best
                        } else {
                            crate::entropy_coding::encode::UintConfigMethod::None
                        },
                        // libjxl `kClustersLimit` = 128.
                        128,
                    );
                    ac_code.libjxl_log_alpha = self.profile.entropy_codes_libjxl_parity;
                    BuiltEntropyCode::Huffman(ac_code)
                })
            })
        };
        let (dc_built_code, ac_built_codes) = crate::parallel::parallel_join(build_dc, || {
            build_ac_codes(
                base_ac_num_contexts,
                &ac_section_tokens_per_pass,
                &ac_lz77_params_per_pass,
            )
        });

        let mut dc_built_code = dc_built_code?;
        let mut ac_built_codes = ac_built_codes?;

        let code_build_time = _t_codes.elapsed();
        let _ms_codes = code_build_time.as_secs_f64() * 1000.0;
        let _t_pass2 = crate::clock::Instant::now();
        // ── Tokenize coefficient orders (if custom) ──
        let mut coeff_order_tokens = if used_orders != 0 {
            let tokens = super::coeff_order::tokenize_coeff_orders(
                custom_order_map
                    .as_ref()
                    .expect("custom_order_map must exist when used_orders != 0"),
                used_orders,
            );
            Some(tokens)
        } else {
            None
        };

        let toc_entry_bits = |n: usize| -> usize {
            if n < 1024 {
                12
            } else if n < 17_408 {
                16
            } else if n < 4_211_712 {
                24
            } else {
                32
            }
        };
        // ── Pure-lossless exact-byte-guarded LF/HF entropy coding trials ──
        let mut tuning_hfglobal_parity = false;
        let mut dc_wp_params = crate::modular::predictor::WeightedPredictorParams::default();
        if run_wire_trials {
            #[cfg(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            ))]
            let dc_pipeline = frame
                .dc_pipeline
                .filter(|trial| *trial != super::dc_pipeline::Trial::Base && _float_dc.is_some());
            #[cfg(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            ))]
            let keep_dc_tree = dc_pipeline.is_some();
            #[cfg(not(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            )))]
            let keep_dc_tree = false;
            let single_section = num_groups == 1 && num_dc_groups == 1 && num_passes == 1;
            // For AdaptiveRdo multi-pass progressive on single-group frames,
            // evaluate LF tree selection and pixel-mutating DC refinement using
            // the same unpadded LF metric as single-pass so final reconstructed
            // pixels remain 100% bit-exact across 1-pass and multi-pass streams.
            let lf_single_section =
                single_section || (self.adaptive_rdo && num_groups == 1 && num_dc_groups == 1);
            let strictly_beats =
                |cand_sz: usize, cand_toc: usize, best_sz: usize, best_toc: usize| -> bool {
                    if single_section {
                        cand_sz < best_sz
                    } else {
                        let extra_toc_bytes = cand_toc.saturating_sub(best_toc).div_ceil(8);
                        cand_sz + extra_toc_bytes < best_sz
                    }
                };
            let lf_strictly_beats =
                |cand_sz: usize, cand_toc: usize, best_sz: usize, best_toc: usize| -> bool {
                    if lf_single_section {
                        cand_sz < best_sz
                    } else {
                        let extra_toc_bytes = cand_toc.saturating_sub(best_toc).div_ceil(8);
                        cand_sz + extra_toc_bytes < best_sz
                    }
                };

            let measure_lf = |context_map: &BlockCtxMap,
                              weights: Option<[f32; 3]>,
                              tree_toks: Option<&[(u32, u32)]>,
                              dc_code: &BuiltEntropyCode,
                              dc_lz: Option<&crate::entropy_coding::lz77::Lz77Params>,
                              dc_toks: &[Vec<Token>],
                              md_toks: &[Vec<Token>],
                              wp_p: &crate::modular::predictor::WeightedPredictorParams|
             -> Result<(usize, usize)> {
                let mut dg = BitWriter::with_capacity(4096);
                self.write_dc_global(
                    params,
                    num_dc_groups,
                    dc_code,
                    noise_params,
                    dc_lz,
                    context_map,
                    tree_toks,
                    patches,
                    extras.len(),
                    splines,
                    weights,
                    &mut dg,
                    stop,
                    false,
                )?;
                if lf_single_section {
                    let mut grp = BitWriter::with_capacity(1024);
                    self.write_dc_group_from_tokens_wp(
                        0,
                        xsize_blocks,
                        ysize_blocks,
                        xsize_dc_groups,
                        &dc_toks[0],
                        &md_toks[0],
                        ac_strategy,
                        dc_code,
                        dc_lz,
                        wp_p,
                        &mut grp,
                    )?;
                    Ok((dg.bits_written() + grp.bits_written(), 0))
                } else {
                    dg.zero_pad_to_byte();
                    let dg_len = dg.finish().len();
                    let mut total_bytes = dg_len;
                    let mut total_toc = toc_entry_bits(dg_len);
                    for g in 0..num_dc_groups {
                        let mut grp = BitWriter::with_capacity(1024);
                        self.write_dc_group_from_tokens_wp(
                            g,
                            xsize_blocks,
                            ysize_blocks,
                            xsize_dc_groups,
                            &dc_toks[g],
                            &md_toks[g],
                            ac_strategy,
                            dc_code,
                            dc_lz,
                            wp_p,
                            &mut grp,
                        )?;
                        grp.zero_pad_to_byte();
                        let g_len = grp.finish().len();
                        total_bytes += g_len;
                        total_toc += toc_entry_bits(g_len);
                    }
                    Ok((total_bytes, total_toc))
                }
            };

            // Cross-channel VarDCTDC MA tree trial + optional learned ACMetadata MA tree trial
            // with exact serialized LFGlobal + LFGroups byte comparison.
            if extras.is_empty() && !self.use_lf_frame {
                let k_lf = super::tuning_policy::ssim2_knobs_for_effort(self.effort);
                #[cfg(feature = "adaptive-rdo")]
                let adaptive_ma = adaptive_policy.is_some_and(|p| {
                    p.rate_model.ma_dc_budget != super::adaptive_rdo::policy::MaDcBudget::None
                });
                #[cfg(not(feature = "adaptive-rdo"))]
                let adaptive_ma = false;
                #[cfg(feature = "adaptive-rdo-polish")]
                let adaptive_metadata_parts = adaptive_ma
                    && study_arm("IMAZEN_JXLRDO_ADAPTIVE_MA_META").as_deref()
                        == Some("source-parts-v1".as_ref());
                #[cfg(not(feature = "adaptive-rdo-polish"))]
                let adaptive_metadata_parts = false;
                let learn_ac_meta = adaptive_ma
                    || (self.lossy_tuning == crate::api::LossyTuning::Ssim2
                        && k_lf.lf_learn_ac_meta);
                let ssim2_dc_tree_rich =
                    self.lossy_tuning == crate::api::LossyTuning::Ssim2 && k_lf.lf_dc_tree_rich;
                let ssim2_dc_tree_ultra =
                    self.lossy_tuning == crate::api::LossyTuning::Ssim2 && k_lf.lf_dc_tree_ultra;
                let ssim2_dc_wp_opt =
                    self.lossy_tuning == crate::api::LossyTuning::Ssim2 && k_lf.lf_dc_wp_opt;
                let lf_leaf_offsets = adaptive_ma
                    || (self.lossy_tuning == crate::api::LossyTuning::Ssim2
                        && k_lf.lf_leaf_offsets);
                let stock_dc_is_wp_only = wp_dc_state
                    .as_ref()
                    .is_some_and(|(t, _)| super::dc_tree_learn::is_dc_tree_wp_only(t))
                    || learned_dc_state
                        .as_ref()
                        .is_some_and(|(t, _)| super::dc_tree_learn::is_dc_tree_wp_only(t));
                #[cfg(feature = "std")]
                let is_adaptive = self.adaptive_rdo;
                #[cfg(not(feature = "std"))]
                let is_adaptive = false;
                let run_xchan =
                    !is_adaptive && !adaptive_ma && !(stock_dc_is_wp_only && self.distance < 6.0);
                #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
                let refit = if self.effort >= 12
                    && self.use_ans
                    && num_passes == 1
                    && frame_options.is_none()
                    && !self.profile.entropy_codes_libjxl_parity
                {
                    _float_dc.and_then(|dc| {
                        super::dc_entropy_refit::Trial::from_env().map(|trial| (dc, trial))
                    })
                } else {
                    None
                };
                #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
                let run_dc_refit = refit.is_some();
                #[cfg(not(all(feature = "std", feature = "__internal_recon_hook")))]
                let run_dc_refit = false;
                if run_xchan || learn_ac_meta || ssim2_dc_wp_opt || run_dc_refit {
                    let (mut best_lf_sz, mut best_lf_toc) = measure_lf(
                        &block_ctx_map,
                        dc_quant_custom,
                        learned_tree_tokens.as_deref(),
                        &dc_built_code,
                        dc_lz77_params.as_ref(),
                        &dc_tokens_per_group,
                        &ac_metadata_tokens_per_group,
                        &dc_wp_params,
                    )?;

                    if run_xchan {
                        let mut dc_images = Vec::with_capacity(num_dc_groups);
                        for g in 0..num_dc_groups {
                            dc_images.push(build_vardct_dc_stream_image(
                                quant_dc,
                                g,
                                xsize_dc_groups,
                                xsize_blocks,
                                ysize_blocks,
                            )?);
                        }
                        let total_dc_pixels = xsize_blocks * ysize_blocks * 3;
                        let mut xchan_samples =
                            crate::modular::tree_learn::TreeSamples::new_with_ref_channels(2);
                        for (g, img) in dc_images.iter().enumerate() {
                            crate::modular::tree_learn::gather_samples_strided_with_budget(
                                &mut xchan_samples,
                                img,
                                (1 + g) as u32,
                                0,
                                1,
                                &crate::modular::predictor::WeightedPredictorParams::default(),
                                self.budget.as_ref(),
                                stop,
                            )?;
                        }
                        let mut xchan_params =
                            crate::modular::tree_learn::TreeLearningParams::from_profile(
                                &self.profile,
                            )
                            .with_total_pixels(total_dc_pixels)
                            .with_ref_properties(2, 10);
                        xchan_params.properties.retain(|&p| p != 1);
                        xchan_params.split_threshold = 90.0;
                        xchan_params.max_nodes = xchan_params.max_nodes.min(255);

                        let mut xchan_tree =
                            crate::modular::tree_learn::compute_best_tree_with_budget(
                                &mut xchan_samples,
                                &xchan_params,
                                self.budget.as_ref(),
                                stop,
                            )?;
                        crate::modular::tree::cap_tree_depth(
                            &mut xchan_tree,
                            crate::modular::tree::MAX_TREE_DEPTH - 6,
                        );
                        drop(xchan_samples);

                        if crate::modular::tree::validate_tree_djxl(&xchan_tree).is_ok() {
                            let (cand_tree_tokens, cand_total_ctx, node_ctx_map, ac_meta_map) =
                            super::dc_tree_learn::modular_dc_tree_tokens_with_ac_metadata_prefix(
                                &xchan_tree,
                                num_dc_groups,
                                ac_meta_kind,
                                self.profile.ma_root_split_2ndg,
                            );
                            for (j, node) in xchan_tree.iter_mut().enumerate() {
                                if node.property < 0 {
                                    debug_assert_ne!(node_ctx_map[j], u32::MAX);
                                    node.context_id = node_ctx_map[j];
                                }
                            }

                            let wp_params =
                                crate::modular::predictor::WeightedPredictorParams::default();
                            let mut cand_dc_toks = Vec::with_capacity(num_dc_groups);
                            let mut cand_md_toks = Vec::with_capacity(num_dc_groups);
                            for (g, dc_img) in dc_images.iter().enumerate().take(num_dc_groups) {
                                let dc_tok =
                                crate::modular::tree_learn::collect_residuals_with_tree_offset_with_budget_wp(
                                    dc_img,
                                    &xchan_tree,
                                    (1 + g) as u32,
                                    0,
                                    &wp_params,
                                    self.budget.as_ref(),
                                    crate::modular::tree_learn::WpCacheMode::Off,
                                    stop,
                                )?;
                                let dc_gx = g % xsize_dc_groups;
                                let dc_gy = g / xsize_dc_groups;
                                let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
                                let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
                                let end_bx = (start_bx + DC_GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
                                let end_by = (start_by + DC_GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
                                let md_raw = collect_ac_metadata_tokens_region(
                                    end_bx - start_bx,
                                    end_by - start_by,
                                    quant_field,
                                    xsize_blocks,
                                    start_bx,
                                    start_by,
                                    cfl_map,
                                    ac_strategy,
                                    sharpness_map,
                                    ac_meta_kind,
                                );
                                let md_tok: Vec<Token> = md_raw
                                    .into_iter()
                                    .map(|mut t| {
                                        debug_assert_ne!(
                                            ac_meta_map[t.context() as usize],
                                            u32::MAX
                                        );
                                        t.set_context(ac_meta_map[t.context() as usize]);
                                        t
                                    })
                                    .collect();
                                cand_dc_toks.push(dc_tok);
                                cand_md_toks.push(md_tok);
                            }

                            let mut cand_dc_lz77: Option<crate::entropy_coding::lz77::Lz77Params> =
                                None;
                            let cand_base_ctx = cand_total_ctx as usize;
                            if let Some(dc_method) = dc_lz77_method {
                                let mut merged = Vec::new();
                                for sec in &cand_dc_toks {
                                    merged.extend_from_slice(sec);
                                }
                                for sec in &cand_md_toks {
                                    merged.extend_from_slice(sec);
                                }
                                if let Some((_lz, lp)) = crate::entropy_coding::lz77::apply_lz77(
                                    &merged,
                                    cand_base_ctx,
                                    false,
                                    dc_method,
                                    _dc_distance_multiplier,
                                    self.budget.as_ref(),
                                )? {
                                    cand_dc_lz77 = Some(lp);
                                    let mut new_dc = Vec::with_capacity(num_dc_groups);
                                    let mut new_md = Vec::with_capacity(num_dc_groups);
                                    for i in 0..num_dc_groups {
                                        let dc_gx = i % xsize_dc_groups;
                                        let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
                                        let end_bx =
                                            (start_bx + DC_GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
                                        let group_dc_width = (end_bx - start_bx) as i32;
                                        if let Some((lz_dc, _)) =
                                            crate::entropy_coding::lz77::apply_lz77(
                                                &cand_dc_toks[i],
                                                cand_base_ctx,
                                                false,
                                                dc_method,
                                                group_dc_width,
                                                self.budget.as_ref(),
                                            )?
                                        {
                                            new_dc.push(lz_dc);
                                        } else {
                                            new_dc.push(cand_dc_toks[i].clone());
                                        }
                                        let dc_gy = i / xsize_dc_groups;
                                        let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
                                        let end_by =
                                            (start_by + DC_GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
                                        let region_xblocks = end_bx - start_bx;
                                        let mut num_ac_blocks = 0u32;
                                        for ry in start_by..end_by {
                                            for rx in start_bx..end_bx {
                                                if ac_strategy.is_first(rx, ry) {
                                                    num_ac_blocks += 1;
                                                }
                                            }
                                        }
                                        let epf_w =
                                            (region_xblocks * BLOCK_DIM).div_ceil(64) as u32;
                                        let qf_w = region_xblocks as u32;
                                        let md_dist_mult =
                                            epf_w.max(num_ac_blocks).max(qf_w) as i32;
                                        if let Some((lz_md, _)) =
                                            crate::entropy_coding::lz77::apply_lz77(
                                                &cand_md_toks[i],
                                                cand_base_ctx,
                                                false,
                                                dc_method,
                                                md_dist_mult,
                                                self.budget.as_ref(),
                                            )?
                                        {
                                            new_md.push(lz_md);
                                        } else {
                                            new_md.push(cand_md_toks[i].clone());
                                        }
                                    }
                                    cand_dc_toks = new_dc;
                                    cand_md_toks = new_md;
                                }
                            }

                            let cand_dc_num_ctx = if cand_dc_lz77.is_some() {
                                cand_base_ctx + 1
                            } else {
                                cand_base_ctx
                            };
                            let cand_groups: Vec<&[Token]> = cand_dc_toks
                                .iter()
                                .map(|v| v.as_slice())
                                .chain(cand_md_toks.iter().map(|v| v.as_slice()))
                                .collect();
                            let dc_ans_eligible =
                                self.use_ans || self.profile.entropy_codes_libjxl_parity;
                            let dc_use_ans = dc_ans_eligible
                            && (cand_dc_lz77.is_some()
                                || !crate::entropy_coding::encode::prefix_beats_ans_for_token_groups(
                                    &cand_groups,
                                    cand_dc_num_ctx,
                                ));
                            let dc_opt_uint = self.profile.optimize_uint_configs_vardct
                                || self.profile.extra_dc_precision > 0;
                            let dc_uint_method =
                                if self.profile.entropy_codes_libjxl_parity && self.effort >= 8 {
                                    crate::entropy_coding::encode::UintConfigMethod::Best
                                } else if dc_opt_uint {
                                    crate::entropy_coding::encode::UintConfigMethod::Fast
                                } else {
                                    crate::entropy_coding::encode::UintConfigMethod::None
                                };
                            let dc_enh = self.profile.enhanced_clustering_vardct
                                || (self.profile.entropy_codes_libjxl_parity && self.effort >= 8);
                            let cand_dc_code = if dc_use_ans {
                                BuiltEntropyCode::Ans(
                                crate::entropy_coding::encode::build_entropy_code_ans_from_token_groups_with_strategy(
                                    &cand_groups,
                                    cand_dc_num_ctx,
                                    cand_dc_lz77.as_ref(),
                                    crate::entropy_coding::encode::AnsBuildOptions {
                                        enhanced_clustering: dc_enh,
                                        optimize_uint_configs: dc_opt_uint,
                                        total_pixel_hint: None,
                                        ans_strategy: self.profile.ans_histogram_strategy_vardct,
                                        libjxl_params: self.profile.entropy_codes_libjxl_parity,
                                    },
                                ),
                            )
                            } else {
                                let dc_clustering = if self.profile.entropy_codes_libjxl_parity {
                                    crate::entropy_coding::encode::PrefixClustering::Libjxl(
                                        if self.effort >= 8 {
                                            crate::entropy_coding::cluster::ClusteringType::Best
                                        } else {
                                            crate::entropy_coding::cluster::ClusteringType::Fast
                                        },
                                    )
                                } else if self.profile.enhanced_clustering_vardct {
                                    crate::entropy_coding::encode::PrefixClustering::Libjxl(
                                        crate::entropy_coding::cluster::ClusteringType::Best,
                                    )
                                } else {
                                    crate::entropy_coding::encode::PrefixClustering::Legacy
                                };
                                let mut dc_code =
                                crate::entropy_coding::encode::build_entropy_code_from_token_groups_with_clustering(
                                    &cand_groups,
                                    cand_dc_num_ctx,
                                    dc_clustering,
                                    cand_dc_lz77.as_ref(),
                                    dc_uint_method,
                                    128,
                                );
                                dc_code.libjxl_log_alpha = self.profile.entropy_codes_libjxl_parity;
                                BuiltEntropyCode::Huffman(dc_code)
                            };

                            let (cand_lf_sz, cand_lf_toc) = measure_lf(
                                &block_ctx_map,
                                dc_quant_custom,
                                Some(&cand_tree_tokens),
                                &cand_dc_code,
                                cand_dc_lz77.as_ref(),
                                &cand_dc_toks,
                                &cand_md_toks,
                                &wp_params,
                            )?;
                            if lf_strictly_beats(cand_lf_sz, cand_lf_toc, best_lf_sz, best_lf_toc) {
                                best_lf_sz = cand_lf_sz;
                                best_lf_toc = cand_lf_toc;
                                learned_tree_tokens = Some(cand_tree_tokens);
                                total_contexts = cand_total_ctx;
                                dc_tokens_per_group = cand_dc_toks;
                                ac_metadata_tokens_per_group = cand_md_toks;
                                dc_lz77_params = cand_dc_lz77;
                                dc_built_code = cand_dc_code;
                            }
                        }
                    } // end if run_xchan

                    // Weapon A: Byte-guarded HYBRID learned MA tree:
                    // Cross-channel VarDCTDC subtree (`stream_id <= 2*ndg`) +
                    // full learned ACMetadata subtree (`stream_id > 2*ndg`),
                    // so we keep cross-channel DC wins AND crush 2x ACMetadata bloat!
                    if learn_ac_meta {
                        let mut dc_imgs = Vec::with_capacity(num_dc_groups);
                        let mut md_imgs = Vec::with_capacity(num_dc_groups);
                        let mut total_md_pixels = 0usize;
                        for g in 0..num_dc_groups {
                            dc_imgs.push(build_vardct_dc_stream_image(
                                quant_dc,
                                g,
                                xsize_dc_groups,
                                xsize_blocks,
                                ysize_blocks,
                            )?);
                            let md_img = build_ac_metadata_stream_image(
                                g,
                                xsize_dc_groups,
                                (xsize_blocks, ysize_blocks),
                                quant_field,
                                cfl_map,
                                ac_strategy,
                                sharpness_map,
                            )?;
                            for ch in &md_img.channels {
                                total_md_pixels += ch.width() * ch.height();
                            }
                            md_imgs.push(md_img);
                        }

                        let def_wp = crate::modular::predictor::WeightedPredictorParams::default();
                        let total_dc_pixels = xsize_blocks * ysize_blocks * 3;
                        let mut wp_list: Vec<crate::modular::predictor::WeightedPredictorParams> =
                            vec![def_wp];
                        if ssim2_dc_wp_opt && !keep_dc_tree && !dc_imgs.is_empty() {
                            let opt_wp = crate::modular::predictor::find_best_wp_params_stop(
                                &dc_imgs[0].channels,
                                5,
                                stop,
                            )?;
                            if !opt_wp.is_default() {
                                wp_list.push(opt_wp);
                            }
                        }
                        let dc_trials: &[(f64, usize, f64, usize, bool, bool)] = if adaptive_ma {
                            #[cfg(feature = "adaptive-rdo")]
                            match adaptive_policy
                                .map(|p| p.rate_model.ma_dc_budget)
                                .unwrap_or(super::adaptive_rdo::policy::MaDcBudget::Full)
                            {
                                super::adaptive_rdo::policy::MaDcBudget::None => &[],
                                super::adaptive_rdo::policy::MaDcBudget::XLite => {
                                    &[(120.0, 63, 120.0, 15, false, false)]
                                }
                                super::adaptive_rdo::policy::MaDcBudget::Lite => {
                                    &[(80.0, 127, 80.0, 31, false, false)]
                                }
                                super::adaptive_rdo::policy::MaDcBudget::Full => {
                                    // ExtraSlow's full MA budget at the reference operating point.
                                    // Keep the existing native learner and the serialized LF race.
                                    &[(50.0, 2 * 400 - 1, 50.0, 2 * 64 - 1, true, false)]
                                }
                            }
                            #[cfg(not(feature = "adaptive-rdo"))]
                            &[(50.0, 2 * 400 - 1, 50.0, 2 * 64 - 1, true, false)]
                        } else if ssim2_dc_tree_ultra {
                            &[
                                (90.0, 191, 40.0, 127, false, false),
                                (45.0, 383, 25.0, 191, true, false),
                                (20.0, 639, 15.0, 255, true, false),
                                (10.0, 895, 8.0, 383, true, true),
                            ]
                        } else if ssim2_dc_tree_rich {
                            &[
                                (90.0, 191, 40.0, 127, false, false),
                                (45.0, 383, 25.0, 191, true, false),
                                (20.0, 639, 15.0, 255, true, false),
                            ]
                        } else {
                            &[(90.0, 191, 40.0, 127, false, false)]
                        };
                        for wp_params_ref in &wp_list {
                            let wp_params = *wp_params_ref;
                            for &(
                                dc_thresh,
                                dc_max_n,
                                md_thresh,
                                md_max_n,
                                try_libjxl_ans,
                                use_lloyd,
                            ) in dc_trials
                            {
                                // Only run the primary/rich trials for custom WP to keep wall time tight.
                                if !wp_params.is_default()
                                    && dc_thresh < if ssim2_dc_tree_ultra { 15.0 } else { 40.0 }
                                {
                                    continue;
                                }
                                #[cfg(feature = "adaptive-rdo")]
                                let dc_sample_stride = if adaptive_ma {
                                    match adaptive_policy
                                        .map(|p| p.rate_model.ma_dc_budget)
                                        .unwrap_or(super::adaptive_rdo::policy::MaDcBudget::Full)
                                    {
                                        super::adaptive_rdo::policy::MaDcBudget::XLite => 5,
                                        super::adaptive_rdo::policy::MaDcBudget::Lite => 3,
                                        _ => 1,
                                    }
                                } else {
                                    1
                                };
                                #[cfg(not(feature = "adaptive-rdo"))]
                                let dc_sample_stride = 1;
                                let mut dc_samples =
                                    crate::modular::tree_learn::TreeSamples::new_with_ref_channels(
                                        2,
                                    );
                                for (g, img) in dc_imgs.iter().enumerate() {
                                    crate::modular::tree_learn::gather_samples_strided_with_budget(
                                        &mut dc_samples,
                                        img,
                                        (1 + g) as u32,
                                        0,
                                        dc_sample_stride,
                                        &wp_params,
                                        self.budget.as_ref(),
                                        stop,
                                    )?;
                                }
                                let mut dc_params =
                                    crate::modular::tree_learn::TreeLearningParams::from_profile(
                                        &self.profile,
                                    )
                                    .with_total_pixels(total_dc_pixels)
                                    .with_ref_properties(2, 10);
                                dc_params.properties.retain(|&p| p != 1);
                                dc_params.split_threshold = dc_thresh;
                                dc_params.max_nodes = dc_params.max_nodes.min(dc_max_n);
                                if ssim2_dc_tree_rich || ssim2_dc_tree_ultra {
                                    dc_params.max_property_values =
                                        dc_params.max_property_values.max(256);
                                }
                                if use_lloyd {
                                    dc_params.lloyd_max_buckets = true;
                                }
                                let mut dc_sub =
                                    crate::modular::tree_learn::compute_best_tree_with_budget(
                                        &mut dc_samples,
                                        &dc_params,
                                        self.budget.as_ref(),
                                        stop,
                                    )?;
                                let cap_margin = if use_lloyd { 4 } else { 6 };
                                crate::modular::tree::cap_tree_depth(
                                    &mut dc_sub,
                                    crate::modular::tree::MAX_TREE_DEPTH - cap_margin,
                                );
                                drop(dc_samples);

                                let md_refs = if adaptive_metadata_parts { 3 } else { 0 };
                                let md_stride = if adaptive_metadata_parts {
                                    let stride = total_md_pixels.div_ceil(1 << 19).max(1);
                                    stride | 1
                                } else {
                                    1
                                };
                                let mut md_samples =
                                    crate::modular::tree_learn::TreeSamples::new_with_ref_channels(
                                        md_refs,
                                    );
                                for (g, img) in md_imgs.iter().enumerate() {
                                    crate::modular::tree_learn::gather_samples_strided_with_budget(
                                        &mut md_samples,
                                        img,
                                        (1 + 2 * num_dc_groups + g) as u32,
                                        0,
                                        md_stride,
                                        &def_wp,
                                        self.budget.as_ref(),
                                        stop,
                                    )?;
                                }
                                let mut md_params =
                                    crate::modular::tree_learn::TreeLearningParams::from_profile(
                                        &self.profile,
                                    )
                                    .with_total_pixels(total_md_pixels.max(1))
                                    .with_ref_properties(md_refs, 10);
                                md_params.properties.retain(|&p| p != 1);
                                md_params.split_threshold = md_thresh;
                                md_params.max_nodes = md_params.max_nodes.min(md_max_n);
                                #[cfg(feature = "adaptive-rdo-polish")]
                                let source_md = if adaptive_metadata_parts {
                                    Some(super::adaptive_rdo::ma_metadata::learn(
                                        &md_samples,
                                        &mut md_params,
                                        self.budget.as_ref(),
                                        stop,
                                    )?)
                                } else {
                                    None
                                };
                                #[cfg(not(feature = "adaptive-rdo-polish"))]
                                let source_md = None;
                                let mut md_sub = match source_md {
                                    Some(tree) => tree,
                                    None => {
                                        crate::modular::tree_learn::compute_best_tree_with_budget(
                                            &mut md_samples,
                                            &md_params,
                                            self.budget.as_ref(),
                                            stop,
                                        )?
                                    }
                                };
                                crate::modular::tree::cap_tree_depth(
                                    &mut md_sub,
                                    crate::modular::tree::MAX_TREE_DEPTH - 6,
                                );
                                drop(md_samples);

                                // Splice into single valid MA tree: root splits on stream_id (prop 1) > 2*ndg.
                                let dc_off = 1usize;
                                let md_off = 1 + dc_sub.len();
                                let mut tree: crate::modular::tree::Tree =
                                    Vec::with_capacity(1 + dc_sub.len() + md_sub.len());
                                tree.push(crate::modular::tree::PropertyDecisionNode {
                                    property: 1,
                                    splitval: (2 * num_dc_groups) as i32,
                                    lchild: dc_off,
                                    rchild: md_off,
                                    ..Default::default()
                                });
                                for mut n in dc_sub {
                                    if n.property >= 0 {
                                        n.lchild += dc_off;
                                        n.rchild += dc_off;
                                    }
                                    tree.push(n);
                                }
                                for mut n in md_sub {
                                    if n.property >= 0 {
                                        n.lchild += md_off;
                                        n.rchild += md_off;
                                    }
                                    tree.push(n);
                                }
                                // Assign exact BFS leaf context IDs (rchild first, lchild second — matches collect_tree_tokens).
                                let mut cand_total_ctx = 0u32;
                                let mut bfs = alloc::collections::VecDeque::new();
                                bfs.push_back(0usize);
                                while let Some(idx) = bfs.pop_front() {
                                    if tree[idx].property < 0 {
                                        tree[idx].context_id = cand_total_ctx;
                                        cand_total_ctx += 1;
                                    } else {
                                        bfs.push_back(tree[idx].rchild);
                                        bfs.push_back(tree[idx].lchild);
                                    }
                                }

                                if crate::modular::tree::validate_tree_djxl(&tree).is_ok() {
                                    let mut cand_trees: Vec<crate::modular::tree::Tree> =
                                        Vec::with_capacity(3);
                                    if lf_leaf_offsets {
                                        let mut accum: Vec<
                                            crate::modular::tree_learn::LeafOffsetSamples,
                                        > = (0..tree.len()).map(|_| Default::default()).collect();
                                        for g in 0..num_dc_groups {
                                            crate::modular::tree_learn::collect_leaf_offset_samples(
                                        &dc_imgs[g],
                                        &tree,
                                        (1 + g) as u32,
                                        0,
                                        &wp_params,
                                        self.budget.as_ref(),
                                        stop,
                                        &mut accum,
                                    )?;
                                            crate::modular::tree_learn::collect_leaf_offset_samples(
                                        &md_imgs[g],
                                        &tree,
                                        (1 + 2 * num_dc_groups + g) as u32,
                                        0,
                                        &def_wp,
                                        self.budget.as_ref(),
                                        stop,
                                        &mut accum,
                                    )?;
                                        }
                                        let mut off_12 = tree.clone();
                                        let n12 =
                                            crate::modular::tree_learn::apply_optimal_leaf_offsets(
                                                &mut off_12,
                                                &accum,
                                                12.0,
                                                false,
                                            );
                                        let mut off_ctr = tree.clone();
                                        let nctr =
                                            crate::modular::tree_learn::apply_optimal_leaf_offsets(
                                                &mut off_ctr,
                                                &accum,
                                                12.0,
                                                true,
                                            );
                                        cand_trees.push(tree);
                                        if n12 > 0
                                            && crate::modular::tree::validate_tree_djxl(&off_12)
                                                .is_ok()
                                        {
                                            cand_trees.push(off_12);
                                        }
                                        if nctr > 0
                                            && nctr != n12
                                            && crate::modular::tree::validate_tree_djxl(&off_ctr)
                                                .is_ok()
                                        {
                                            cand_trees.push(off_ctr);
                                        }
                                    } else {
                                        cand_trees.push(tree);
                                    }

                                    for cand_tree in &cand_trees {
                                        let cand_tree_tokens: Vec<(u32, u32)> =
                                            crate::modular::tree::collect_tree_tokens(cand_tree)
                                                .iter()
                                                .map(|t| {
                                                    (
                                                        t.context as u32,
                                                        if t.is_signed {
                                                            crate::modular::predictor::pack_signed(
                                                                t.value,
                                                            )
                                                        } else {
                                                            t.value as u32
                                                        },
                                                    )
                                                })
                                                .collect();
                                        let mut cand_dc_toks = Vec::with_capacity(num_dc_groups);
                                        let mut cand_md_toks = Vec::with_capacity(num_dc_groups);
                                        for g in 0..num_dc_groups {
                                            let dt = crate::modular::tree_learn::collect_residuals_with_tree_offset_with_budget_wp(
                                    &dc_imgs[g],
                                    cand_tree,
                                    (1 + g) as u32,
                                    0,
                                    &wp_params,
                                    self.budget.as_ref(),
                                    crate::modular::tree_learn::WpCacheMode::Off,
                                    stop,
                                )?;
                                            let mt = crate::modular::tree_learn::collect_residuals_with_tree_offset_with_budget_wp(
                                    &md_imgs[g],
                                    cand_tree,
                                    (1 + 2 * num_dc_groups + g) as u32,
                                    0,
                                    &def_wp,
                                    self.budget.as_ref(),
                                    crate::modular::tree_learn::WpCacheMode::Off,
                                    stop,
                                )?;
                                            cand_dc_toks.push(dt);
                                            cand_md_toks.push(mt);
                                        }

                                        let mut cand_dc_lz77: Option<
                                            crate::entropy_coding::lz77::Lz77Params,
                                        > = None;
                                        let cand_base_ctx = cand_total_ctx as usize;
                                        if let Some(dc_method) = dc_lz77_method {
                                            let mut merged = Vec::new();
                                            for sec in &cand_dc_toks {
                                                merged.extend_from_slice(sec);
                                            }
                                            for sec in &cand_md_toks {
                                                merged.extend_from_slice(sec);
                                            }
                                            if let Some((_lz, lp)) =
                                                crate::entropy_coding::lz77::apply_lz77(
                                                    &merged,
                                                    cand_base_ctx,
                                                    false,
                                                    dc_method,
                                                    _dc_distance_multiplier,
                                                    self.budget.as_ref(),
                                                )?
                                            {
                                                cand_dc_lz77 = Some(lp);
                                                let mut new_dc = Vec::with_capacity(num_dc_groups);
                                                let mut new_md = Vec::with_capacity(num_dc_groups);
                                                for i in 0..num_dc_groups {
                                                    let dc_gx = i % xsize_dc_groups;
                                                    let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
                                                    let end_bx = (start_bx
                                                        + DC_GROUP_DIM_IN_BLOCKS)
                                                        .min(xsize_blocks);
                                                    let group_dc_width = (end_bx - start_bx) as i32;
                                                    if let Some((lz_dc, _)) =
                                                        crate::entropy_coding::lz77::apply_lz77(
                                                            &cand_dc_toks[i],
                                                            cand_base_ctx,
                                                            false,
                                                            dc_method,
                                                            group_dc_width,
                                                            self.budget.as_ref(),
                                                        )?
                                                    {
                                                        new_dc.push(lz_dc);
                                                    } else {
                                                        new_dc.push(cand_dc_toks[i].clone());
                                                    }
                                                    let dc_gy = i / xsize_dc_groups;
                                                    let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
                                                    let end_by = (start_by
                                                        + DC_GROUP_DIM_IN_BLOCKS)
                                                        .min(ysize_blocks);
                                                    let region_xblocks = end_bx - start_bx;
                                                    let mut num_ac_blocks = 0u32;
                                                    for ry in start_by..end_by {
                                                        for rx in start_bx..end_bx {
                                                            if ac_strategy.is_first(rx, ry) {
                                                                num_ac_blocks += 1;
                                                            }
                                                        }
                                                    }
                                                    let epf_w = (region_xblocks * BLOCK_DIM)
                                                        .div_ceil(64)
                                                        as u32;
                                                    let qf_w = region_xblocks as u32;
                                                    let md_dist_mult =
                                                        epf_w.max(num_ac_blocks).max(qf_w) as i32;
                                                    if let Some((lz_md, _)) =
                                                        crate::entropy_coding::lz77::apply_lz77(
                                                            &cand_md_toks[i],
                                                            cand_base_ctx,
                                                            false,
                                                            dc_method,
                                                            md_dist_mult,
                                                            self.budget.as_ref(),
                                                        )?
                                                    {
                                                        new_md.push(lz_md);
                                                    } else {
                                                        new_md.push(cand_md_toks[i].clone());
                                                    }
                                                }
                                                cand_dc_toks = new_dc;
                                                cand_md_toks = new_md;
                                            }
                                        }

                                        let cand_dc_num_ctx = if cand_dc_lz77.is_some() {
                                            cand_base_ctx + 1
                                        } else {
                                            cand_base_ctx
                                        };
                                        let cand_groups: Vec<&[Token]> = cand_dc_toks
                                            .iter()
                                            .map(|v| v.as_slice())
                                            .chain(cand_md_toks.iter().map(|v| v.as_slice()))
                                            .collect();
                                        let dc_opt_uint = self.profile.optimize_uint_configs_vardct
                                            || self.profile.extra_dc_precision > 0
                                            || ssim2_dc_tree_rich;
                                        let dc_enh = self.profile.enhanced_clustering_vardct
                                            || ssim2_dc_tree_rich;
                                        let try_ans = |groups: &[&[Token]],
                                           nctx: usize,
                                           lz: Option<&crate::entropy_coding::lz77::Lz77Params>,
                                           libjxl_p: bool| {
                                BuiltEntropyCode::Ans(
                                    crate::entropy_coding::encode::build_entropy_code_ans_from_token_groups_with_strategy(
                                        groups,
                                        nctx,
                                        lz,
                                        crate::entropy_coding::encode::AnsBuildOptions {
                                            enhanced_clustering: dc_enh,
                                            optimize_uint_configs: dc_opt_uint,
                                            total_pixel_hint: None,
                                            ans_strategy: self.profile.ans_histogram_strategy_vardct,
                                            libjxl_params: libjxl_p,
                                        },
                                    ),
                                )
                            };
                                        let mut cand_dc_code = try_ans(
                                            &cand_groups,
                                            cand_dc_num_ctx,
                                            cand_dc_lz77.as_ref(),
                                            false,
                                        );
                                        let (mut cand_lf_sz, mut cand_lf_toc) = measure_lf(
                                            &block_ctx_map,
                                            dc_quant_custom,
                                            Some(&cand_tree_tokens),
                                            &cand_dc_code,
                                            cand_dc_lz77.as_ref(),
                                            &cand_dc_toks,
                                            &cand_md_toks,
                                            &wp_params,
                                        )?;
                                        if try_libjxl_ans {
                                            let alt_code = try_ans(
                                                &cand_groups,
                                                cand_dc_num_ctx,
                                                cand_dc_lz77.as_ref(),
                                                true,
                                            );
                                            let (alt_sz, alt_toc) = measure_lf(
                                                &block_ctx_map,
                                                dc_quant_custom,
                                                Some(&cand_tree_tokens),
                                                &alt_code,
                                                cand_dc_lz77.as_ref(),
                                                &cand_dc_toks,
                                                &cand_md_toks,
                                                &wp_params,
                                            )?;
                                            if lf_strictly_beats(
                                                alt_sz,
                                                alt_toc,
                                                cand_lf_sz,
                                                cand_lf_toc,
                                            ) {
                                                cand_lf_sz = alt_sz;
                                                cand_lf_toc = alt_toc;
                                                cand_dc_code = alt_code;
                                            }
                                        }
                                        if lf_strictly_beats(
                                            cand_lf_sz,
                                            cand_lf_toc,
                                            best_lf_sz,
                                            best_lf_toc,
                                        ) {
                                            best_lf_sz = cand_lf_sz;
                                            best_lf_toc = cand_lf_toc;
                                            learned_tree_tokens = Some(cand_tree_tokens);
                                            total_contexts = cand_total_ctx;
                                            dc_tokens_per_group = cand_dc_toks;
                                            ac_metadata_tokens_per_group = cand_md_toks;
                                            dc_lz77_params = cand_dc_lz77;
                                            dc_built_code = cand_dc_code;
                                            dc_wp_params = wp_params;
                                        }
                                    } // end for cand_tree
                                }
                            } // end for dc_trials
                        } // end for wp_list
                    }
                    #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
                    if let Some((source, trial)) = refit {
                        use super::dc_entropy_refit;
                        if dc_lz77_params.is_some() || block_ctx_map.num_dc_ctxs != 1 {
                            trial.trace_skip("nonliteral-or-dc-dependent-ac");
                        } else if let (Some(tree), BuiltEntropyCode::Ans(code)) =
                            (learned_tree_tokens.as_deref(), &dc_built_code)
                        {
                            if let Some(proposal) = dc_entropy_refit::propose(
                                trial,
                                frame,
                                source,
                                tree,
                                &dc_tokens_per_group,
                                &ac_metadata_tokens_per_group,
                                code,
                                &dc_wp_params,
                                self.profile.ans_histogram_strategy_vardct,
                                self.budget.as_ref(),
                                stop,
                                #[cfg(feature = "ssim2-loop")]
                                written_dc.is_some(),
                            )? {
                                let (size, toc) = measure_lf(
                                    &block_ctx_map,
                                    dc_quant_custom,
                                    Some(tree),
                                    &proposal.code,
                                    None,
                                    &proposal.tokens,
                                    &ac_metadata_tokens_per_group,
                                    &dc_wp_params,
                                )?;
                                let accepted =
                                    lf_strictly_beats(size, toc, best_lf_sz, best_lf_toc);
                                trial.trace_decision(&proposal, best_lf_sz, size, accepted);
                                if accepted {
                                    dc_tokens_per_group = proposal.tokens;
                                    dc_built_code = proposal.code;
                                    #[cfg(feature = "ssim2-loop")]
                                    if let Some(dc) = written_dc.as_deref_mut() {
                                        dc.levels = proposal.levels;
                                    }
                                }
                            }
                        } else {
                            trial.trace_skip("no-learned-ans-tree");
                        }
                    }
                    let _ = (best_lf_sz, best_lf_toc);
                }
            }
            let _ = total_contexts;

            // HFGlobal lossless trial: L1d ANS alias-table cap (<= 32 KiB) + multi-bucket
            // custom coefficient orders, accepted strictly on exact HF byte/TOC reduction.
            const ANS_L1D_MAX_BYTES: usize = 32_768;
            let ans_flat_bytes = |ac_codes: &[BuiltEntropyCode]| -> usize {
                ac_codes
                    .iter()
                    .map(|code| match code {
                        BuiltEntropyCode::Ans(c) => {
                            c.histograms.len() * (1usize << c.log_alpha_size) * 8
                        }
                        BuiltEntropyCode::Huffman(_) | BuiltEntropyCode::StaticHuffman(_) => 0,
                    })
                    .max()
                    .unwrap_or(0)
            };
            let measure_hf = |ac_codes: &[BuiltEntropyCode],
                              uo: u32,
                              co_toks: Option<&[Token]>,
                              ac_lz: &[Option<crate::entropy_coding::lz77::Lz77Params>],
                              ac_secs: &[Vec<Vec<Token>>],
                              co_parity: bool|
             -> Result<(usize, usize)> {
                let mut ag = BitWriter::with_capacity(4096);
                let active_dq_mask = super::quant::active_slot_mask(ac_strategy);
                self.write_ac_global_with_tuning(
                    num_groups,
                    ac_codes,
                    uo,
                    co_toks,
                    ac_lz,
                    &mut ag,
                    co_parity,
                    params.custom_dequant.as_deref(),
                    active_dq_mask,
                    None,
                )?;
                if single_section {
                    let mut grp = BitWriter::with_capacity(4096);
                    ac_codes[0].write_tokens(&ac_secs[0][0], ac_lz[0].as_ref(), &mut grp)?;
                    Ok((ag.bits_written() + grp.bits_written(), 0))
                } else {
                    ag.zero_pad_to_byte();
                    let ag_len = ag.finish().len();
                    let mut total_bytes = ag_len;
                    let mut total_toc = toc_entry_bits(ag_len);
                    for pass in 0..num_passes {
                        for ac_group in ac_secs[pass].iter().take(num_groups) {
                            let mut grp = BitWriter::with_capacity(1024);
                            ac_codes[pass].write_tokens(
                                ac_group,
                                ac_lz[pass].as_ref(),
                                &mut grp,
                            )?;
                            grp.zero_pad_to_byte();
                            let g_len = grp.finish().len();
                            total_bytes += g_len;
                            total_toc += toc_entry_bits(g_len);
                        }
                    }
                    Ok((total_bytes, total_toc))
                }
            };

            let build_ac_for_ctx = |ac_secs: &[Vec<Vec<Token>>],
                                    ac_lz: &[Option<crate::entropy_coding::lz77::Lz77Params>],
                                    cluster_cap: Option<usize>,
                                    base_ctx: usize,
                                    mode: super::entropy_code::AcCodingMode|
             -> Vec<BuiltEntropyCode> {
                crate::parallel::parallel_map(ac_secs.len(), |pass| {
                    let ac_num_contexts = if ac_lz[pass].is_some() {
                        base_ctx + 1
                    } else {
                        base_ctx
                    };
                    let ac_groups: Vec<&[Token]> =
                        ac_secs[pass].iter().map(|v| v.as_slice()).collect();
                    let ac_use_ans = match mode {
                        super::entropy_code::AcCodingMode::Automatic => self.use_ans
                            && (ac_lz[pass].is_some()
                                || !crate::entropy_coding::encode::prefix_beats_ans_for_token_groups(
                                    &ac_groups,
                                    ac_num_contexts,
                                )),
                        #[cfg(all(feature = "std", feature = "ssim2-loop", feature = "__internal_recon_hook"))]
                        super::entropy_code::AcCodingMode::Ans => true,
                        #[cfg(all(feature = "std", feature = "ssim2-loop", feature = "__internal_recon_hook"))]
                        super::entropy_code::AcCodingMode::Prefix => false,
                    };
                    if ac_use_ans {
                        let accurate_ans = self.profile.entropy_codes_libjxl_parity
                            || (self.lossy_tuning == crate::api::LossyTuning::Ssim2
                                && super::tuning_policy::ssim2_knobs().hf_accurate_ans);
                        let ans_opts = crate::entropy_coding::encode::AnsBuildOptions {
                            enhanced_clustering: self.profile.enhanced_clustering_vardct,
                            optimize_uint_configs: self.profile.optimize_uint_configs_vardct,
                            total_pixel_hint: None,
                            ans_strategy: self.profile.ans_histogram_strategy_vardct,
                            libjxl_params: accurate_ans,
                        };
                        if let Some(max_clusters) = cluster_cap {
                            let (cap, bonus) = if max_clusters >= 32 {
                                (Some(ac_num_contexts.min(max_clusters)), 0.0_f32)
                            } else if ac_num_contexts > 64 {
                                (Some(ac_num_contexts.min(max_clusters)), 240.0_f32)
                            } else if max_clusters <= 16 {
                                (Some(ac_num_contexts.min(max_clusters)), 0.0_f32)
                            } else {
                                (None, 0.0_f32)
                            };
                            BuiltEntropyCode::Ans(
                                crate::entropy_coding::encode_ans::build_entropy_code_ans_from_token_groups_with_cluster_tuning(
                                    &ac_groups,
                                    ac_num_contexts,
                                    ac_lz[pass].as_ref(),
                                    ans_opts,
                                    true,
                                    cap,
                                    bonus,
                                ),
                            )
                        } else {
                            BuiltEntropyCode::Ans(
                                crate::entropy_coding::encode::build_entropy_code_ans_from_token_groups_with_strategy(
                                    &ac_groups,
                                    ac_num_contexts,
                                    ac_lz[pass].as_ref(),
                                    ans_opts,
                                ),
                            )
                        }
                    } else {
                        let ac_clustering = if self.profile.entropy_codes_libjxl_parity {
                            crate::entropy_coding::encode::PrefixClustering::Libjxl(
                                match self.effort {
                                    0..=2 => {
                                        crate::entropy_coding::cluster::ClusteringType::Fastest
                                    }
                                    3..=8 => crate::entropy_coding::cluster::ClusteringType::Fast,
                                    _ => crate::entropy_coding::cluster::ClusteringType::Best,
                                },
                            )
                        } else if self.profile.enhanced_clustering_vardct {
                            crate::entropy_coding::encode::PrefixClustering::Libjxl(
                                crate::entropy_coding::cluster::ClusteringType::Best,
                            )
                        } else {
                            crate::entropy_coding::encode::PrefixClustering::Legacy
                        };
                        let mut ac_code =
                            crate::entropy_coding::encode::build_entropy_code_from_token_groups_with_clustering(
                                &ac_groups,
                                ac_num_contexts,
                                ac_clustering,
                                ac_lz[pass].as_ref(),
                                if self.profile.optimize_uint_configs_vardct {
                                    crate::entropy_coding::encode::UintConfigMethod::Best
                                } else {
                                    crate::entropy_coding::encode::UintConfigMethod::None
                                },
                                128,
                            );
                        ac_code.libjxl_log_alpha = self.profile.entropy_codes_libjxl_parity;
                        BuiltEntropyCode::Huffman(ac_code)
                    }
                })
            };
            let build_ac_for = |ac_secs: &[Vec<Vec<Token>>],
                                ac_lz: &[Option<crate::entropy_coding::lz77::Lz77Params>],
                                cluster_cap: Option<usize>|
             -> Vec<BuiltEntropyCode> {
                build_ac_for_ctx(
                    ac_secs,
                    ac_lz,
                    cluster_cap,
                    base_ac_num_contexts,
                    super::entropy_code::AcCodingMode::Automatic,
                )
            };

            let stock_ans_flat = ans_flat_bytes(&ac_built_codes);
            let (stock_hf_sz, stock_hf_toc) = measure_hf(
                &ac_built_codes,
                used_orders,
                coeff_order_tokens.as_deref(),
                &ac_lz77_params_per_pass,
                &ac_section_tokens_per_pass,
                false,
            )?;
            let mut best_hf_sz = stock_hf_sz;
            let mut best_hf_toc = stock_hf_toc;
            let mut best_ans_flat = stock_ans_flat;

            let ssim2_uncap_ans = self.lossy_tuning == crate::api::LossyTuning::Ssim2
                && super::tuning_policy::ssim2_knobs().hf_uncap_ans;
            let cand_allowed = |cand_flat: usize| -> bool {
                ssim2_uncap_ans || !(cand_flat > ANS_L1D_MAX_BYTES && cand_flat > stock_ans_flat)
            };
            let cand_wins = |cand_sz: usize,
                             cand_toc: usize,
                             cand_flat: usize,
                             cur_sz: usize,
                             cur_toc: usize,
                             cur_flat: usize|
             -> bool {
                if !cand_allowed(cand_flat) {
                    return false;
                }
                if !strictly_beats(cand_sz, cand_toc, stock_hf_sz, stock_hf_toc) {
                    return false;
                }
                if ssim2_uncap_ans {
                    return strictly_beats(cand_sz, cand_toc, cur_sz, cur_toc);
                }
                let cand_fits = cand_flat <= ANS_L1D_MAX_BYTES;
                let cur_fits = cur_flat <= ANS_L1D_MAX_BYTES;
                if cand_fits && !cur_fits {
                    true
                } else if !cand_fits && cur_fits {
                    false
                } else {
                    strictly_beats(cand_sz, cand_toc, cur_sz, cur_toc)
                }
            };
            let ssim2_multi_hf = self.lossy_tuning == crate::api::LossyTuning::Ssim2
                && super::tuning_policy::ssim2_knobs_for_effort(self.effort).hf_multi_trial;

            if ssim2_uncap_ans {
                for cap in [48usize, 64usize] {
                    let cu_codes = build_ac_for(
                        &ac_section_tokens_per_pass,
                        &ac_lz77_params_per_pass,
                        Some(cap),
                    );
                    let cu_flat = ans_flat_bytes(&cu_codes);
                    let (cu_sz, cu_toc) = measure_hf(
                        &cu_codes,
                        used_orders,
                        coeff_order_tokens.as_deref(),
                        &ac_lz77_params_per_pass,
                        &ac_section_tokens_per_pass,
                        true,
                    )?;
                    if cand_wins(
                        cu_sz,
                        cu_toc,
                        cu_flat,
                        best_hf_sz,
                        best_hf_toc,
                        best_ans_flat,
                    ) {
                        ac_built_codes = cu_codes;
                        tuning_hfglobal_parity = true;
                        best_hf_sz = cu_sz;
                        best_hf_toc = cu_toc;
                        best_ans_flat = cu_flat;
                    }
                }
            }

            let c1_codes = build_ac_for(
                &ac_section_tokens_per_pass,
                &ac_lz77_params_per_pass,
                Some(24),
            );
            let c1_flat = ans_flat_bytes(&c1_codes);
            if cand_allowed(c1_flat) {
                let (c1_sz, c1_toc) = measure_hf(
                    &c1_codes,
                    used_orders,
                    coeff_order_tokens.as_deref(),
                    &ac_lz77_params_per_pass,
                    &ac_section_tokens_per_pass,
                    true,
                )?;
                if cand_wins(
                    c1_sz,
                    c1_toc,
                    c1_flat,
                    best_hf_sz,
                    best_hf_toc,
                    best_ans_flat,
                ) {
                    ac_built_codes = c1_codes;
                    tuning_hfglobal_parity = true;
                    best_hf_sz = c1_sz;
                    best_hf_toc = c1_toc;
                    best_ans_flat = c1_flat;
                }
            }
            if c1_flat > ANS_L1D_MAX_BYTES || ssim2_multi_hf {
                let c1l_codes = build_ac_for(
                    &ac_section_tokens_per_pass,
                    &ac_lz77_params_per_pass,
                    Some(16),
                );
                let c1l_flat = ans_flat_bytes(&c1l_codes);
                if cand_allowed(c1l_flat) {
                    let (c1l_sz, c1l_toc) = measure_hf(
                        &c1l_codes,
                        used_orders,
                        coeff_order_tokens.as_deref(),
                        &ac_lz77_params_per_pass,
                        &ac_section_tokens_per_pass,
                        true,
                    )?;
                    if cand_wins(
                        c1l_sz,
                        c1l_toc,
                        c1l_flat,
                        best_hf_sz,
                        best_hf_toc,
                        best_ans_flat,
                    ) {
                        ac_built_codes = c1l_codes;
                        tuning_hfglobal_parity = true;
                        best_hf_sz = c1l_sz;
                        best_hf_toc = c1l_toc;
                        best_ans_flat = c1l_flat;
                    }
                }
            }

            if let Some(ref zc) = tuning_zero_counts {
                let strict_co = self.profile.coeff_orders_libjxl_parity;
                let base_factor = if self.lossy_tuning == crate::api::LossyTuning::Ssim2 {
                    super::tuning_policy::ssim2_knobs()
                        .hf_order_factor_override
                        .unwrap_or(0.40)
                } else {
                    0.40
                };
                let order_factors: &[f64] = if ssim2_multi_hf {
                    &[0.40, 0.72]
                } else {
                    core::slice::from_ref(&base_factor)
                };
                for &order_factor in order_factors {
                    let (cand_orders, mut cand_used) =
                        super::coeff_order::compute_custom_orders_with_tuning(
                            zc,
                            false,
                            false,
                            strict_co,
                            true,
                            Some(order_factor),
                        );
                    if strict_co && self.profile.effort <= 3 {
                        cand_used &= 1;
                    }
                    let cand_order_map = (cand_used != 0).then_some(cand_orders);
                    if cand_used != used_orders || cand_order_map != custom_order_map {
                        let per_group: Vec<Vec<Vec<Token>>> =
                            crate::parallel::parallel_map(num_groups, |g| {
                                tokenize_ac_group_with_salience(
                                    g,
                                    xsize_blocks,
                                    ysize_blocks,
                                    xsize_groups,
                                    quant_ac,
                                    nzeros,
                                    raw_nzeros,
                                    quant_field,
                                    ac_strategy,
                                    &block_ctx_map,
                                    cand_order_map.as_deref(),
                                    cand_used,
                                    &pass_config,
                                    self.salience_prog_plan.as_ref(),
                                )
                            });
                        let mut cand_ac_secs: Vec<Vec<Vec<Token>>> = (0..num_passes)
                            .map(|_| vec![Vec::new(); num_groups])
                            .collect();
                        for (g, gp) in per_group.into_iter().enumerate() {
                            for (pass, toks) in gp.into_iter().enumerate() {
                                cand_ac_secs[pass][g] = toks;
                            }
                        }
                        let mut cand_ac_lz: Vec<Option<crate::entropy_coding::lz77::Lz77Params>> =
                            vec![None; num_passes];
                        if let Some(ac_method) = ac_lz77_method {
                            let ac_num_ctx = block_ctx_map.num_ac_contexts();
                            for pass in 0..num_passes {
                                let mut merged = Vec::new();
                                for sec in &cand_ac_secs[pass] {
                                    merged.extend_from_slice(sec);
                                }
                                if let Some((_lz, lp)) = crate::entropy_coding::lz77::apply_lz77(
                                    &merged,
                                    ac_num_ctx,
                                    false,
                                    ac_method,
                                    ac_distance_multiplier,
                                    self.budget.as_ref(),
                                )? {
                                    cand_ac_lz[pass] = Some(lp);
                                    let mut new_secs = Vec::with_capacity(num_groups);
                                    for toks in &cand_ac_secs[pass] {
                                        if let Some((lz_ac, _)) =
                                            crate::entropy_coding::lz77::apply_lz77(
                                                toks,
                                                ac_num_ctx,
                                                false,
                                                ac_method,
                                                ac_distance_multiplier,
                                                self.budget.as_ref(),
                                            )?
                                        {
                                            new_secs.push(lz_ac);
                                        } else {
                                            new_secs.push(toks.clone());
                                        }
                                    }
                                    cand_ac_secs[pass] = new_secs;
                                }
                            }
                        }
                        let cand_co_toks = if cand_used != 0 {
                            Some(super::coeff_order::tokenize_coeff_orders(
                                cand_order_map
                                    .as_ref()
                                    .expect("cand_order_map present when cand_used != 0"),
                                cand_used,
                            ))
                        } else {
                            None
                        };

                        let mut c2_best: Option<(Vec<BuiltEntropyCode>, usize, usize, usize)> =
                            None;

                        let c2a_codes = build_ac_for(&cand_ac_secs, &cand_ac_lz, None);
                        let c2a_flat = ans_flat_bytes(&c2a_codes);
                        if cand_allowed(c2a_flat) {
                            let (c2a_sz, c2a_toc) = measure_hf(
                                &c2a_codes,
                                cand_used,
                                cand_co_toks.as_deref(),
                                &cand_ac_lz,
                                &cand_ac_secs,
                                true,
                            )?;
                            if cand_wins(
                                c2a_sz,
                                c2a_toc,
                                c2a_flat,
                                best_hf_sz,
                                best_hf_toc,
                                best_ans_flat,
                            ) {
                                c2_best = Some((c2a_codes, c2a_sz, c2a_toc, c2a_flat));
                            }
                        }

                        let c2b_codes = build_ac_for(&cand_ac_secs, &cand_ac_lz, Some(24));
                        let c2b_flat = ans_flat_bytes(&c2b_codes);
                        if cand_allowed(c2b_flat) {
                            let (c2b_sz, c2b_toc) = measure_hf(
                                &c2b_codes,
                                cand_used,
                                cand_co_toks.as_deref(),
                                &cand_ac_lz,
                                &cand_ac_secs,
                                true,
                            )?;
                            let (ref_sz, ref_toc, ref_flat) = match &c2_best {
                                Some((_, sz, toc, fl)) => (*sz, *toc, *fl),
                                None => (best_hf_sz, best_hf_toc, best_ans_flat),
                            };
                            if cand_wins(c2b_sz, c2b_toc, c2b_flat, ref_sz, ref_toc, ref_flat) {
                                c2_best = Some((c2b_codes, c2b_sz, c2b_toc, c2b_flat));
                            }
                        }

                        if c2b_flat > ANS_L1D_MAX_BYTES || ssim2_multi_hf {
                            let c2c_codes = build_ac_for(&cand_ac_secs, &cand_ac_lz, Some(16));
                            let c2c_flat = ans_flat_bytes(&c2c_codes);
                            if cand_allowed(c2c_flat) {
                                let (c2c_sz, c2c_toc) = measure_hf(
                                    &c2c_codes,
                                    cand_used,
                                    cand_co_toks.as_deref(),
                                    &cand_ac_lz,
                                    &cand_ac_secs,
                                    true,
                                )?;
                                let (ref_sz, ref_toc, ref_flat) = match &c2_best {
                                    Some((_, sz, toc, fl)) => (*sz, *toc, *fl),
                                    None => (best_hf_sz, best_hf_toc, best_ans_flat),
                                };
                                if cand_wins(c2c_sz, c2c_toc, c2c_flat, ref_sz, ref_toc, ref_flat) {
                                    c2_best = Some((c2c_codes, c2c_sz, c2c_toc, c2c_flat));
                                }
                            }
                        }

                        if let Some((c2_codes, c2_sz, c2_toc, c2_flat)) = c2_best {
                            custom_order_map = cand_order_map;
                            used_orders = cand_used;
                            coeff_order_tokens = cand_co_toks;
                            ac_section_tokens_per_pass = cand_ac_secs;
                            ac_lz77_params_per_pass = cand_ac_lz;
                            ac_built_codes = c2_codes;
                            tuning_hfglobal_parity = true;
                            best_hf_sz = c2_sz;
                            best_hf_toc = c2_toc;
                            best_ans_flat = c2_flat;
                        }
                    }
                }
            }

            // Snapshot pre-trial `block_ctx_map` so schedule-invariant DC polish
            // (`IMAZEN_JXLRDO_ADAPTIVE_DC=bands-learned-polish-v1`) evaluates
            // identical LF/HF rate normalization across 1-pass and multi-pass
            // progressive schedules.
            #[cfg(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            ))]
            let pre_hf_trial_bcm = (self.adaptive_rdo
                && matches!(
                    dc_pipeline,
                    Some(super::dc_pipeline::Trial::AdaptiveRounding { polish: true, .. })
                ))
            .then(|| block_ctx_map.clone());

            // Weapon 27 (100% pure lossless byte-guarded BlockCtxMap trial):
            // At d >= 4.0 our distance-scaled BCM collapses to 3 contexts while 15-ctx or
            // QF-split maps save ~0.20 b/nz (~1-2 KB/frame). Since `block_ctx_map` is written
            // to LFGlobal below (Pass 2), trial richer/default maps charging exact LFGlobal
            // BCM header bits and adopt strictly on verified total-bit savings!
            if self.lossy_tuning == crate::api::LossyTuning::Ssim2
                && super::tuning_policy::ssim2_knobs_for_effort(self.effort).hf_trial_bcm
            {
                let measure_bcm_bits = |bcm: &super::ac_context::BlockCtxMap| -> Result<usize> {
                    let mut bw = BitWriter::with_capacity(64);
                    write_frame_block_ctx_map(bcm, &mut bw)?;
                    Ok(bw.bits_written())
                };
                let total_bits_with_bcm = |hf_sz: usize, hf_toc: usize, bcm_bits: usize| -> usize {
                    if single_section {
                        hf_sz + bcm_bits
                    } else {
                        hf_sz * 8 + hf_toc + bcm_bits
                    }
                };
                let mut best_bcm_bits = measure_bcm_bits(&block_ctx_map)?;
                let mut best_total_bits =
                    total_bits_with_bcm(best_hf_sz, best_hf_toc, best_bcm_bits);

                let mut bcm_cands = Vec::with_capacity(4);
                bcm_cands.push(super::ac_context::BlockCtxMap::libjxl_default());
                bcm_cands.push(super::ac_context::compute_block_ctx_map_explicit(
                    quant_field,
                    ac_strategy,
                    1.0,
                    xsize_blocks,
                    ysize_blocks,
                    false,
                    self.profile.bcm_qf_zero_based,
                    7,
                    2,
                ));
                bcm_cands.push(super::ac_context::compute_block_ctx_map_explicit(
                    quant_field,
                    ac_strategy,
                    1.0,
                    xsize_blocks,
                    ysize_blocks,
                    false,
                    self.profile.bcm_qf_zero_based,
                    5,
                    1,
                ));
                if block_ctx_map.num_ctxs > 3 {
                    bcm_cands.push(super::ac_context::compute_block_ctx_map_explicit(
                        quant_field,
                        ac_strategy,
                        1.0,
                        xsize_blocks,
                        ysize_blocks,
                        false,
                        self.profile.bcm_qf_zero_based,
                        3,
                        0,
                    ));
                }

                let mut seen: Vec<(usize, Vec<u32>, Vec<u8>)> = vec![(
                    block_ctx_map.num_ctxs,
                    block_ctx_map.qf_thresholds.clone(),
                    block_ctx_map.ctx_map.clone(),
                )];
                let fine_bcm = super::tuning_policy::ssim2_knobs().hf_trial_bcm_fine;
                let caps: &[Option<usize>] = if fine_bcm {
                    &[None, Some(48), Some(24), Some(16), Some(12)]
                } else if ssim2_uncap_ans {
                    &[None, Some(48), Some(24)]
                } else {
                    &[None, Some(24)]
                };

                for cand_bcm in bcm_cands {
                    let key = (
                        cand_bcm.num_ctxs,
                        cand_bcm.qf_thresholds.clone(),
                        cand_bcm.ctx_map.clone(),
                    );
                    if seen.iter().any(|s| s == &key) {
                        continue;
                    }
                    seen.push(key);
                    let cand_bcm_bits = measure_bcm_bits(&cand_bcm)?;
                    let per_group: Vec<Vec<Vec<Token>>> =
                        crate::parallel::parallel_map(num_groups, |g| {
                            tokenize_ac_group_with_salience(
                                g,
                                xsize_blocks,
                                ysize_blocks,
                                xsize_groups,
                                quant_ac,
                                nzeros,
                                raw_nzeros,
                                quant_field,
                                ac_strategy,
                                &cand_bcm,
                                custom_order_map.as_deref(),
                                used_orders,
                                &pass_config,
                                self.salience_prog_plan.as_ref(),
                            )
                        });
                    let mut cand_ac_secs: Vec<Vec<Vec<Token>>> = (0..num_passes)
                        .map(|_| vec![Vec::new(); num_groups])
                        .collect();
                    for (g, gp) in per_group.into_iter().enumerate() {
                        for (pass, toks) in gp.into_iter().enumerate() {
                            cand_ac_secs[pass][g] = toks;
                        }
                    }
                    let mut cand_ac_lz: Vec<Option<crate::entropy_coding::lz77::Lz77Params>> =
                        vec![None; num_passes];
                    let cand_num_ctx = cand_bcm.num_ac_contexts();
                    if let Some(ac_method) = ac_lz77_method {
                        for pass in 0..num_passes {
                            let mut merged = Vec::new();
                            for sec in &cand_ac_secs[pass] {
                                merged.extend_from_slice(sec);
                            }
                            if let Some((_lz, lp)) = crate::entropy_coding::lz77::apply_lz77(
                                &merged,
                                cand_num_ctx,
                                false,
                                ac_method,
                                ac_distance_multiplier,
                                self.budget.as_ref(),
                            )? {
                                cand_ac_lz[pass] = Some(lp);
                                let mut new_secs = Vec::with_capacity(num_groups);
                                for toks in &cand_ac_secs[pass] {
                                    if let Some((lz_ac, _)) =
                                        crate::entropy_coding::lz77::apply_lz77(
                                            toks,
                                            cand_num_ctx,
                                            false,
                                            ac_method,
                                            ac_distance_multiplier,
                                            self.budget.as_ref(),
                                        )?
                                    {
                                        new_secs.push(lz_ac);
                                    } else {
                                        new_secs.push(toks.clone());
                                    }
                                }
                                cand_ac_secs[pass] = new_secs;
                            }
                        }
                    }
                    let mut best_for_bcm: Option<(
                        Vec<BuiltEntropyCode>,
                        usize,
                        usize,
                        usize,
                        usize,
                    )> = None;
                    for &cap in caps {
                        let c_codes = build_ac_for_ctx(
                            &cand_ac_secs,
                            &cand_ac_lz,
                            cap,
                            cand_num_ctx,
                            super::entropy_code::AcCodingMode::Automatic,
                        );
                        let c_flat = ans_flat_bytes(&c_codes);
                        if !cand_allowed(c_flat) {
                            continue;
                        }
                        let (c_sz, c_toc) = measure_hf(
                            &c_codes,
                            used_orders,
                            coeff_order_tokens.as_deref(),
                            &cand_ac_lz,
                            &cand_ac_secs,
                            tuning_hfglobal_parity,
                        )?;
                        let c_tot = total_bits_with_bcm(c_sz, c_toc, cand_bcm_bits);
                        let beat_margin = if single_section { 0 } else { 8 };
                        let ref_tot = match &best_for_bcm {
                            Some((_, _, _, _, t)) => *t,
                            None => best_total_bits.saturating_sub(beat_margin),
                        };
                        if c_tot < ref_tot {
                            best_for_bcm = Some((c_codes, c_sz, c_toc, c_flat, c_tot));
                        }
                    }
                    if let Some((c_codes, c_sz, c_toc, c_flat, c_tot)) = best_for_bcm {
                        block_ctx_map = cand_bcm;
                        ac_section_tokens_per_pass = cand_ac_secs;
                        ac_lz77_params_per_pass = cand_ac_lz;
                        ac_built_codes = c_codes;
                        best_hf_sz = c_sz;
                        best_hf_toc = c_toc;
                        best_ans_flat = c_flat;
                        best_bcm_bits = cand_bcm_bits;
                        best_total_bits = c_tot;
                    }
                }
                let _ = (best_bcm_bits, best_total_bits);
            }
            #[cfg(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            ))]
            if keep_dc_tree
                && dc_lz77_params.is_none()
                && block_ctx_map.num_dc_ctxs == 1
                && let (
                    Some(trial),
                    Some(source),
                    Some(float_dc),
                    Some(tree),
                    BuiltEntropyCode::Ans(code),
                ) = (
                    dc_pipeline,
                    frame.linear_rgb,
                    _float_dc,
                    learned_tree_tokens.as_deref(),
                    &dc_built_code,
                )
            {
                use super::mode2_loop::dc_spatial::SelectedModel;
                let schedule_invariant_polish = self.adaptive_rdo
                    && matches!(
                        trial,
                        super::dc_pipeline::Trial::AdaptiveRounding { polish: true, .. }
                    );
                let lf_measure_bcm = if schedule_invariant_polish {
                    pre_hf_trial_bcm.as_ref().unwrap_or(&block_ctx_map)
                } else {
                    &block_ctx_map
                };
                let measure = |tree: &[(u32, u32)],
                               code: &BuiltEntropyCode<'_>,
                               tokens: &[Vec<Token>],
                               wp: &_| {
                    let (size, toc) = measure_lf(
                        lf_measure_bcm,
                        dc_quant_custom,
                        Some(tree),
                        code,
                        None,
                        tokens,
                        &ac_metadata_tokens_per_group,
                        wp,
                    )?;
                    Ok(if lf_single_section {
                        size
                    } else {
                        size * 8 + toc
                    })
                };
                let original_bits =
                    measure(tree, &dc_built_code, &dc_tokens_per_group, &dc_wp_params)?;
                let hf_bits = if schedule_invariant_polish {
                    // Use a schedule-invariant 1-pass HF rate model so opt-in
                    // pixel-changing DC polish (`bands-learned-polish-v1`) makes
                    // identical DC level decisions across single-pass and
                    // multi-pass progressive schedules.
                    let sp_cfg =
                        ProgressivePassConfig::from_mode(crate::api::ProgressiveMode::Single);
                    let sp_groups: Vec<Vec<Token>> =
                        crate::parallel::parallel_map(num_groups, |g| {
                            tokenize_ac_group_with_salience(
                                g,
                                xsize_blocks,
                                ysize_blocks,
                                xsize_groups,
                                quant_ac,
                                nzeros,
                                raw_nzeros,
                                quant_field,
                                ac_strategy,
                                lf_measure_bcm,
                                None,
                                0,
                                &sp_cfg,
                                None,
                            )
                            .into_iter()
                            .next()
                            .unwrap_or_default()
                        });
                    let sp_secs = [sp_groups];
                    let sp_lz: [Option<crate::entropy_coding::lz77::Lz77Params>; 1] = [None];
                    let sp_codes = build_ac_for_ctx(
                        &sp_secs,
                        &sp_lz,
                        None,
                        lf_measure_bcm.num_ac_contexts(),
                        super::entropy_code::AcCodingMode::Automatic,
                    );
                    let mut ag = BitWriter::with_capacity(4096);
                    let active_dq_mask = super::quant::active_slot_mask(ac_strategy);
                    self.write_ac_global_with_tuning(
                        num_groups,
                        &sp_codes,
                        0,
                        None,
                        &sp_lz,
                        &mut ag,
                        false,
                        params.custom_dequant.as_deref(),
                        active_dq_mask,
                        None,
                    )?;
                    if lf_single_section {
                        let mut grp = BitWriter::with_capacity(4096);
                        sp_codes[0].write_tokens(&sp_secs[0][0], None, &mut grp)?;
                        ag.bits_written() + grp.bits_written()
                    } else {
                        ag.zero_pad_to_byte();
                        let ag_len = ag.finish().len();
                        let mut total_bytes = ag_len;
                        let mut total_toc = toc_entry_bits(ag_len);
                        for ac_group in &sp_secs[0] {
                            let mut grp = BitWriter::with_capacity(1024);
                            sp_codes[0].write_tokens(ac_group, None, &mut grp)?;
                            grp.zero_pad_to_byte();
                            let g_len = grp.finish().len();
                            total_bytes += g_len;
                            total_toc += toc_entry_bits(g_len);
                        }
                        total_bytes * 8 + total_toc
                    }
                } else if single_section {
                    best_hf_sz
                } else {
                    best_hf_sz * 8 + best_hf_toc
                };
                let original = SelectedModel {
                    tree_tokens: tree,
                    wp: &dc_wp_params,
                    dc_tokens: &dc_tokens_per_group,
                    metadata: &ac_metadata_tokens_per_group,
                    code,
                };
                if let Some(chosen) = super::dc_pipeline::refine(
                    trial,
                    self,
                    frame,
                    float_dc,
                    source,
                    original,
                    original_bits,
                    hf_bits,
                    &measure,
                    stop,
                )? {
                    if let Some(tokens) = chosen.tree_tokens {
                        learned_tree_tokens = Some(tokens);
                    }
                    dc_wp_params = chosen.wp;
                    dc_tokens_per_group = chosen.tokens;
                    dc_built_code = chosen.code;
                    if let (Some(dc), Some(levels)) = (written_dc.as_deref_mut(), chosen.levels) {
                        dc.levels = Some(levels);
                    }
                }
            }

            #[cfg(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            ))]
            if self.effort >= 12
                && self.use_ans
                && num_passes == 1
                && frame_options.is_none()
                && !self.profile.entropy_codes_libjxl_parity
                && !self.use_lf_frame
                && extras.is_empty()
                && patches.is_none()
                && splines.is_none()
                && noise_params.is_none()
                && dc_lz77_params.is_none()
                && block_ctx_map.num_dc_ctxs == 1
                && !super::perceptual_loop::recon_hook::capture_enabled()
                && !keep_dc_tree
                && let (Some(source), Some(float_dc), Some(tree), BuiltEntropyCode::Ans(code)) = (
                    frame.linear_rgb,
                    _float_dc,
                    learned_tree_tokens.as_deref(),
                    &dc_built_code,
                )
                && (super::mode2_loop::dc_spatial::enabled()
                    || super::mode2_loop::dc_lattice_final::enabled())
            {
                use super::mode2_loop::{
                    dc_lattice_final,
                    dc_spatial::{self, SelectedModel},
                };
                let (lf, lf_toc) = measure_lf(
                    &block_ctx_map,
                    dc_quant_custom,
                    Some(tree),
                    &dc_built_code,
                    None,
                    &dc_tokens_per_group,
                    &ac_metadata_tokens_per_group,
                    &dc_wp_params,
                )?;
                let frame_bits = if single_section {
                    lf + best_hf_sz
                } else {
                    (lf + best_hf_sz) * 8 + lf_toc + best_hf_toc
                };
                let model = SelectedModel {
                    tree_tokens: tree,
                    wp: &dc_wp_params,
                    dc_tokens: &dc_tokens_per_group,
                    metadata: &ac_metadata_tokens_per_group,
                    code,
                };
                let measure = |weights, code: &BuiltEntropyCode<'_>, tokens: &[Vec<Token>]| {
                    let (size, toc) = measure_lf(
                        &block_ctx_map,
                        weights,
                        Some(tree),
                        code,
                        None,
                        tokens,
                        &ac_metadata_tokens_per_group,
                        &dc_wp_params,
                    )?;
                    let saved = if single_section {
                        lf.saturating_sub(size) / 8 * 8
                    } else {
                        lf.saturating_sub(size + toc.saturating_sub(lf_toc).div_ceil(8)) * 8
                    };
                    Ok((saved > 0).then_some(saved))
                };
                let proposal = if dc_lattice_final::enabled() {
                    if let Some((weights, proposal)) = dc_lattice_final::polish(
                        self,
                        frame,
                        source,
                        model,
                        dc_quant_custom,
                        frame_bits,
                        measure,
                        stop,
                    )? {
                        dc_quant_custom = Some(weights);
                        Some(proposal)
                    } else {
                        None
                    }
                } else {
                    dc_spatial::polish(
                        self,
                        frame,
                        float_dc,
                        source,
                        model,
                        frame_bits,
                        None,
                        |code, tokens| measure(dc_quant_custom, code, tokens),
                        stop,
                    )?
                };
                if let Some(proposal) = proposal {
                    dc_tokens_per_group = proposal.tokens;
                    dc_built_code = proposal.code;
                    if let Some(dc) = written_dc.as_deref_mut() {
                        dc.levels = Some(proposal.levels);
                    }
                }
            }
            #[cfg(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            ))]
            if self.effort >= 12
                && num_passes == 1
                && frame_options.is_none()
                && !self.profile.entropy_codes_libjxl_parity
                && !self.use_lf_frame
                && extras.is_empty()
                && dc_lz77_params.is_none()
                && let BuiltEntropyCode::Ans(old_code) = &dc_built_code
                && std::env::var_os("IMAZEN_JXLRDO_AC_METADATA").as_deref()
                    == Some("partitioned-v1".as_ref())
                && let Some(tree) = learned_tree_tokens.as_deref()
            {
                use super::ac_metadata;
                use crate::entropy_coding::encode::AnsBuildOptions;
                use crate::modular::tree_learn::TreeLearningParams;
                if let Some(candidate) = ac_metadata::propose(
                    frame,
                    tree,
                    &dc_tokens_per_group,
                    old_code,
                    TreeLearningParams::from_profile(&self.profile),
                    AnsBuildOptions {
                        enhanced_clustering: self.profile.enhanced_clustering_vardct,
                        optimize_uint_configs: self.profile.optimize_uint_configs_vardct,
                        total_pixel_hint: None,
                        ans_strategy: self.profile.ans_histogram_strategy_vardct,
                        libjxl_params: false,
                    },
                    self.budget.as_ref(),
                    stop,
                )? {
                    let count = |tree: &[(u32, u32)],
                                 code: &BuiltEntropyCode<'_>,
                                 dc: &[Vec<Token>],
                                 meta: &[Vec<Token>]|
                     -> Result<usize> {
                        let (size, toc) = measure_lf(
                            &block_ctx_map,
                            dc_quant_custom,
                            Some(tree),
                            code,
                            None,
                            dc,
                            meta,
                            &dc_wp_params,
                        )?;
                        Ok(if lf_single_section {
                            size
                        } else {
                            size * 8 + toc
                        })
                    };
                    let before = count(
                        tree,
                        &dc_built_code,
                        &dc_tokens_per_group,
                        &ac_metadata_tokens_per_group,
                    )?;
                    let mut selected = candidate.code;
                    let mut model = "joint";
                    let mut after = count(
                        &candidate.wire_tree,
                        &selected,
                        &candidate.dc,
                        &candidate.metadata,
                    )?;
                    if let Some(fixed_dc) = candidate.fixed_dc {
                        let fixed_bits = count(
                            &candidate.wire_tree,
                            &fixed_dc,
                            &candidate.dc,
                            &candidate.metadata,
                        )?;
                        if fixed_bits < after {
                            selected = fixed_dc;
                            after = fixed_bits;
                            model = "fixed-dc";
                        }
                    }
                    let keep = before.saturating_sub(after) >= 8;
                    if std::env::var_os("IMAZEN_JXLRDO_AC_METADATA_TRACE").is_some() {
                        let old_meta = ac_metadata::metadata_bits(
                            &ac_metadata_tokens_per_group,
                            &dc_built_code,
                        )?;
                        let new_meta = ac_metadata::metadata_bits(&candidate.metadata, &selected)?;
                        eprintln!(
                            "ac_metadata lf={before}->{after} metadata={old_meta}->{new_meta} model={model} contexts={} keep={keep}",
                            candidate.contexts
                        );
                    }
                    if keep {
                        learned_tree_tokens = Some(candidate.wire_tree);
                        dc_tokens_per_group = candidate.dc;
                        ac_metadata_tokens_per_group = candidate.metadata;
                        dc_built_code = selected;
                    }
                }
            }
            #[cfg(feature = "adaptive-rdo")]
            if self.adaptive_rdo
                && num_passes == 1
                && frame_options.is_none()
                && !self.use_lf_frame
                && extras.is_empty()
                && dc_lz77_params.is_none()
                && let Some(exhaustive) =
                    study_arm("IMAZEN_JXLRDO_ADAPTIVE_LF").and_then(|name| match name.to_str()? {
                        "source-partition-v1" => Some(false),
                        "source-exhaustive-v1" => Some(true),
                        _ => None,
                    })
                && let BuiltEntropyCode::Ans(incumbent) = &dc_built_code
            {
                use crate::entropy_coding::encode::extraslow_refine;
                let streams = dc_tokens_per_group
                    .iter()
                    .chain(&ac_metadata_tokens_per_group)
                    .map(Vec::as_slice);
                let source = if exhaustive {
                    extraslow_refine::refine(incumbent, streams, stop)?
                } else {
                    extraslow_refine::build_source_partition_wide(
                        &streams.collect::<Vec<_>>(),
                        incumbent.context_map.len(),
                        self.budget.as_ref(),
                        stop,
                    )?
                };
                if let Some(source) = source {
                    let candidate = BuiltEntropyCode::Ans(source);
                    let measure = |code: &BuiltEntropyCode<'_>| {
                        measure_lf(
                            &block_ctx_map,
                            dc_quant_custom,
                            learned_tree_tokens.as_deref(),
                            code,
                            None,
                            &dc_tokens_per_group,
                            &ac_metadata_tokens_per_group,
                            &dc_wp_params,
                        )
                    };
                    let (before, before_toc) = measure(&dc_built_code)?;
                    let (after, after_toc) = measure(&candidate)?;
                    let keep = lf_strictly_beats(after, after_toc, before, before_toc);
                    if std::env::var_os("IMAZEN_JXLRDO_AC_METADATA_TRACE").is_some() {
                        let arm = if exhaustive {
                            "exhaustive"
                        } else {
                            "partition"
                        };
                        eprintln!(
                            "adaptive_lf_source_{arm} size={before}->{after} toc={before_toc}->{after_toc} keep={keep}",
                        );
                    }
                    if keep {
                        dc_built_code = candidate;
                    }
                }
            }
            #[cfg(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            ))]
            if self.effort >= 12
                && !self.libjxl_compat_exact
                && !self.profile.entropy_codes_libjxl_parity
                && !self.is_grayscale
                && !self.use_lf_frame
                && !single_section
                && num_passes == 1
                && block_ctx_map.dc_thresholds.iter().all(Vec::is_empty)
                && extras.is_empty()
                && frame_options.is_none()
                && ac_lz77_params_per_pass[0].is_none()
                && let Some(joint_scan) =
                    std::env::var_os("IMAZEN_JXLRDO_AC_ENTROPY").and_then(|mode| {
                        match mode.to_str()? {
                            "token-race-v1" => Some(false),
                            "scan-race-v1" => Some(true),
                            _ => None,
                        }
                    })
            {
                use super::ac_token_plan;
                use crate::error::Error;
                let trace = std::env::var_os("IMAZEN_JXLRDO_AC_ENTROPY_TRACE").is_some();
                // LF levels and quantization have already been selected.
                // Only LF global and the HF sections can change in this race.
                let measure_header = |bcm: &BlockCtxMap| {
                    let mut writer = BitWriter::with_capacity(4096);
                    self.write_dc_global(
                        params,
                        num_dc_groups,
                        &dc_built_code,
                        noise_params,
                        dc_lz77_params.as_ref(),
                        bcm,
                        learned_tree_tokens.as_deref(),
                        patches,
                        extras.len(),
                        splines,
                        dc_quant_custom,
                        &mut writer,
                        stop,
                        false,
                    )?;
                    let bytes = writer.bits_written().div_ceil(8);
                    Ok(bytes * 8 + toc_entry_bits(bytes))
                };
                let measure_ac =
                    |codes: &[BuiltEntropyCode],
                     tokens: &[Vec<Vec<Token>>],
                     scan: ac_token_plan::ScanRef<'_>| {
                        let (hf_bytes, hf_toc) = measure_hf(
                            codes,
                            scan.mask,
                            scan.header,
                            &ac_lz77_params_per_pass,
                            tokens,
                            scan.optimized_header,
                        )?;
                        Ok(hf_bytes * 8 + hf_toc)
                    };
                let proposal = ac_token_plan::finalize(
                    ac_token_plan::Trial {
                        map: &block_ctx_map,
                        codes: &ac_built_codes,
                        passes: &ac_section_tokens_per_pass,
                        budget: self.budget.as_ref(),
                        stop,
                        allow_ans: self.use_ans,
                        trace,
                    },
                    ac_token_plan::Scans {
                        current: ac_token_plan::ScanRef {
                            orders: custom_order_map.as_deref(),
                            mask: used_orders,
                            header: coeff_order_tokens.as_deref(),
                            optimized_header: tuning_hfglobal_parity,
                        },
                        alternate: joint_scan
                            .then(|| {
                                ac_token_plan::Scan::alternate(
                                    used_orders,
                                    tuning_zero_counts.as_deref(),
                                )
                            })
                            .flatten(),
                    },
                    quant_field,
                    |map, scan| {
                        crate::parallel::parallel_map(num_groups, |g| {
                            tokenize_ac_group(
                                g,
                                xsize_blocks,
                                ysize_blocks,
                                xsize_groups,
                                quant_ac,
                                nzeros,
                                raw_nzeros,
                                quant_field,
                                ac_strategy,
                                map,
                                scan.orders,
                                scan.mask,
                                &pass_config,
                            )
                            .pop()
                            .expect("one AC pass")
                        })
                    },
                    |passes, contexts, mode| {
                        let mut codes = build_ac_for_ctx(
                            passes,
                            &ac_lz77_params_per_pass,
                            None,
                            contexts,
                            mode,
                        );
                        cand_allowed(ans_flat_bytes(&codes))
                            .then(|| codes.pop().expect("one AC pass"))
                    },
                    measure_header,
                    measure_ac,
                );
                match proposal {
                    Ok(Some(candidate)) => {
                        if let Some(scan) = candidate.scan {
                            custom_order_map = scan.orders;
                            used_orders = scan.mask;
                            coeff_order_tokens = scan.header;
                            tuning_hfglobal_parity = true;
                        }
                        if let Some((map, groups)) = candidate.map_and_groups {
                            block_ctx_map = map;
                            ac_section_tokens_per_pass[0] = groups;
                        }
                        ac_built_codes[0] = candidate.code;
                    }
                    Ok(None) => {}
                    Err(Error::AllocationLimit { .. }) => {
                        if trace {
                            eprintln!("ac_token_plan deferred=memory_budget");
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
            let _ = (
                custom_order_map.is_some(),
                best_hf_sz,
                best_hf_toc,
                best_ans_flat,
            );
        }
        let _ = tuning_zero_counts.is_some();
        #[cfg(feature = "adaptive-rdo")]
        let mut raced_ac_sections: Option<Vec<Vec<u8>>> = None;
        #[cfg(not(feature = "adaptive-rdo"))]
        let raced_ac_sections: Option<Vec<Vec<u8>>> = None;
        #[cfg(feature = "adaptive-rdo")]
        let mut final_ac_context_map: Option<(Vec<u8>, usize)> = None;
        #[cfg(not(feature = "adaptive-rdo"))]
        let final_ac_context_map: Option<(Vec<u8>, usize)> = None;
        #[cfg(feature = "adaptive-rdo")]
        let mut final_ac_context_maps_per_pass: Vec<Option<(Vec<u8>, usize)>> = Vec::new();
        #[cfg(not(feature = "adaptive-rdo"))]
        let final_ac_context_maps_per_pass: Vec<Option<(Vec<u8>, usize)>> = Vec::new();

        #[cfg(feature = "adaptive-rdo")]
        if let Some((ref proposal, mask)) = adaptive_order_proposal
            && extras.is_empty()
            && num_passes == 1
            && ac_lz77_params_per_pass[0].is_none()
        {
            use super::ac_context::extraslow::{Plan, propose};

            // Every arm encodes the same settled coefficients. Account for
            // the signaled context and scan maps and the padded AC sections.
            let trace = super::regional_pipeline::trace_enabled();
            let single = num_groups == 1 && num_dc_groups == 1;
            let active = super::quant::active_slot_mask(ac_strategy);
            let wire_cost = |bits: usize| {
                if single {
                    bits
                } else {
                    let bytes = bits.div_ceil(8);
                    bytes * 8 + toc_entry_bits(bytes)
                }
            };
            let adaptive_policy = adaptive_policy
                .unwrap_or_else(super::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive);
            let allow_spec_default = adaptive_policy.rate_model.spec_default_bcm_marker;
            let measure = |codes: &[BuiltEntropyCode],
                           map: &BlockCtxMap,
                           orders: u32,
                           permutation: Option<&[Token]>,
                           groups: &[Vec<Token>]|
             -> Result<(usize, Option<Vec<Vec<u8>>>)> {
                let mut sections =
                    (adaptive_joint_hf && !single).then(|| Vec::with_capacity(1 + groups.len()));
                let mut wire = BitWriter::with_capacity(1024);
                let mut bits = if adaptive_joint_hf && !single {
                    self.write_dc_global(
                        params,
                        num_dc_groups,
                        &dc_built_code,
                        noise_params,
                        dc_lz77_params.as_ref(),
                        map,
                        learned_tree_tokens.as_deref(),
                        patches,
                        extras.len(),
                        splines,
                        dc_quant_custom,
                        &mut wire,
                        stop,
                        false,
                    )?;
                    wire_cost(wire.bits_written())
                } else {
                    write_frame_block_ctx_map_with_spec_default(
                        map,
                        allow_spec_default,
                        &mut wire,
                    )?;
                    wire.bits_written()
                };
                let mut wire = BitWriter::with_capacity(4096);
                self.write_ac_global_with_tuning(
                    num_groups,
                    codes,
                    orders,
                    permutation,
                    &ac_lz77_params_per_pass,
                    &mut wire,
                    tuning_hfglobal_parity,
                    params.custom_dequant.as_deref(),
                    active,
                    None,
                )?;
                bits += wire_cost(wire.bits_written());
                if let Some(sections) = &mut sections {
                    sections.push(wire.finish_with_padding());
                }
                if let Some(sections) = &mut sections {
                    if let BuiltEntropyCode::Ans(ans_code) = &codes[0]
                        && groups.len() >= 2
                    {
                        let pairs = groups.len().div_ceil(2);
                        let paired = crate::parallel::parallel_map_result(pairs, |pair| {
                            crate::error::check_stop(stop)?;
                            let i0 = 2 * pair;
                            let i1 = i0 + 1;
                            if i1 < groups.len() {
                                let mut w0 = BitWriter::with_capacity(1024);
                                let mut w1 = BitWriter::with_capacity(1024);
                                crate::entropy_coding::encode_ans::write_tokens_ans_pair_stop(
                                    [&groups[i0], &groups[i1]],
                                    ans_code,
                                    None,
                                    [&mut w0, &mut w1],
                                    stop,
                                )?;
                                let c0 = wire_cost(w0.bits_written());
                                let c1 = wire_cost(w1.bits_written());
                                Ok((
                                    (c0, w0.finish_with_padding()),
                                    Some((c1, w1.finish_with_padding())),
                                ))
                            } else {
                                let mut w0 = BitWriter::with_capacity(1024);
                                crate::entropy_coding::encode_ans::write_tokens_ans_stop(
                                    &groups[i0],
                                    ans_code,
                                    None,
                                    &mut w0,
                                    stop,
                                )?;
                                let c0 = wire_cost(w0.bits_written());
                                Ok(((c0, w0.finish_with_padding()), None))
                            }
                        })?;
                        for ((c0, b0), second) in paired {
                            bits += c0;
                            sections.push(b0);
                            if let Some((c1, b1)) = second {
                                bits += c1;
                                sections.push(b1);
                            }
                        }
                    } else {
                        for tokens in groups {
                            crate::error::check_stop(stop)?;
                            let mut wire = BitWriter::with_capacity(1024);
                            codes[0].write_tokens(tokens, None, &mut wire)?;
                            bits += wire_cost(wire.bits_written());
                            sections.push(wire.finish_with_padding());
                        }
                    }
                } else if let BuiltEntropyCode::Ans(ans_code) = &codes[0] {
                    // Single-section or non-joint measurement only needs exact
                    // bit lengths; count via zero-allocation paired rANS chains.
                    let mut i = 0;
                    while i + 1 < groups.len() {
                        crate::error::check_stop(stop)?;
                        let [b0, b1] =
                            crate::entropy_coding::encode_ans::count_tokens_ans_pair_stop(
                                [&groups[i], &groups[i + 1]],
                                ans_code,
                                None,
                                stop,
                            )?;
                        bits += wire_cost(b0) + wire_cost(b1);
                        i += 2;
                    }
                    if i < groups.len() {
                        crate::error::check_stop(stop)?;
                        let b0 = crate::entropy_coding::encode_ans::count_tokens_ans_stop(
                            &groups[i], ans_code, None, stop,
                        )?;
                        bits += wire_cost(b0);
                    }
                } else {
                    for tokens in groups {
                        crate::error::check_stop(stop)?;
                        let mut wire = BitWriter::with_capacity(1024);
                        codes[0].write_tokens(tokens, None, &mut wire)?;
                        bits += wire_cost(wire.bits_written());
                    }
                }
                Ok((bits, sections))
            };
            let collect = |map: &BlockCtxMap, candidate: Option<&[Vec<Vec<u32>>]>, orders| {
                crate::parallel::parallel_map_result(num_groups, |g| {
                    crate::error::check_stop(stop)?;
                    Ok(tokenize_ac_group(
                        g,
                        xsize_blocks,
                        ysize_blocks,
                        xsize_groups,
                        quant_ac,
                        nzeros,
                        raw_nzeros,
                        quant_field,
                        ac_strategy,
                        map,
                        candidate,
                        orders,
                        &pass_config,
                    )
                    .pop()
                    .expect("single AC pass"))
                })
            };
            let (mut best, initial_sections) = measure(
                &ac_built_codes,
                &block_ctx_map,
                used_orders,
                coeff_order_tokens.as_deref(),
                &ac_section_tokens_per_pass[0],
            )?;
            let incumbent_bits = best;
            if adaptive_joint_hf {
                raced_ac_sections = initial_sections;
                let fine = BlockCtxMap::extraslow_price_contexts(quant_field);
                let base = block_ctx_map.clone();
                let old_scan = custom_order_map.clone();
                let old_orders = used_orders;
                let derived = adaptive_derived_orders.as_ref().and_then(|(orders, mask)| {
                    (*mask != 0).then_some((*mask, Some(orders.as_slice())))
                });
                let frequency = (mask != 0).then_some((mask, Some(proposal.as_slice())));
                let current = (old_orders != 0).then_some((old_orders, old_scan.as_deref()));
                let mut scans = Vec::with_capacity(4);
                for scan in core::iter::once((0, None))
                    .chain(derived)
                    .chain(frequency)
                    .chain(current)
                {
                    if !scans.contains(&scan) {
                        scans.push(scan);
                    }
                }
                let token_bytes = ac_section_tokens_per_pass[0]
                    .iter()
                    .map(|t| t.len() as u64)
                    .sum::<u64>()
                    * (3 * size_of::<Token>() + size_of::<u16>()) as u64;
                if let Ok(_budget) =
                    crate::budget::MemoryBudget::reserve_opt(self.budget.as_ref(), token_bytes)
                {
                    for (orders, scan) in scans {
                        crate::error::check_stop(stop)?;
                        let header =
                            scan.map(|map| super::coeff_order::tokenize_coeff_orders(map, orders));
                        let mut arm_bits = usize::MAX;
                        let mut test_context = |map: BlockCtxMap,
                                                groups: Vec<Vec<Token>>|
                         -> Result<()> {
                            let sections = vec![groups];
                            let mut codes = build_ac_codes(
                                map.num_ac_contexts(),
                                &sections,
                                &ac_lz77_params_per_pass,
                            );
                            let (mut cost, mut encoded) =
                                measure(&codes, &map, orders, header.as_deref(), &sections[0])?;
                            if adaptive_exhaustive_hf
                                && cost <= best.saturating_add(best / 1000)
                                && let BuiltEntropyCode::Ans(code) = &codes[0]
                                && let Some(refined) =
                                    crate::entropy_coding::encode::extraslow_refine::refine(
                                        code,
                                        sections[0].iter().map(Vec::as_slice),
                                        stop,
                                    )?
                            {
                                let candidate = BuiltEntropyCode::Ans(refined);
                                let (refined_cost, refined_sections) = measure(
                                    core::slice::from_ref(&candidate),
                                    &map,
                                    orders,
                                    header.as_deref(),
                                    &sections[0],
                                )?;
                                if refined_cost < cost {
                                    codes[0] = candidate;
                                    cost = refined_cost;
                                    encoded = refined_sections;
                                }
                            }
                            if adaptive_source_partition && cost <= best.saturating_add(best / 50) {
                                let streams: Vec<_> =
                                    sections[0].iter().map(Vec::as_slice).collect();
                                let source =
                                        crate::entropy_coding::encode::extraslow_refine::build_source_partition_wide(
                                            &streams,
                                            map.num_ac_contexts(),
                                            self.budget.as_ref(),
                                            stop,
                                        );
                                match source {
                                    Ok(Some(source)) => {
                                        let candidate = BuiltEntropyCode::Ans(source);
                                        let (source_cost, source_sections) = measure(
                                            core::slice::from_ref(&candidate),
                                            &map,
                                            orders,
                                            header.as_deref(),
                                            &sections[0],
                                        )?;
                                        if source_cost < cost {
                                            codes[0] = candidate;
                                            cost = source_cost;
                                            encoded = source_sections;
                                        }
                                    }
                                    Ok(None) | Err(crate::error::Error::AllocationLimit { .. }) => {
                                    }
                                    Err(error) => return Err(error),
                                }
                            }
                            arm_bits = arm_bits.min(cost);
                            if cost < best || (cost == best && orders == 0 && used_orders != 0) {
                                best = cost;
                                raced_ac_sections = encoded;
                                block_ctx_map = map;
                                used_orders = orders;
                                custom_order_map = scan.map(<[_]>::to_vec);
                                coeff_order_tokens = header.clone();
                                ac_section_tokens_per_pass = sections;
                                ac_built_codes = codes;
                            }
                            Ok(())
                        };
                        if orders != old_orders || scan != old_scan.as_deref() {
                            test_context(base.clone(), collect(&base, scan, orders)?)?;
                        }
                        let fine_groups = collect(&fine, scan, orders)?;
                        let learned = match propose(
                            &fine_groups,
                            fine.qf_thresholds[0],
                            self.budget.as_ref(),
                            stop,
                        ) {
                            Ok(candidate) => candidate,
                            Err(crate::error::Error::AllocationLimit { .. }) => None,
                            Err(e) => return Err(e),
                        };
                        for plan in core::iter::once(Plan::baseline()).chain(learned) {
                            let mut groups = fine_groups.clone();
                            for group in &mut groups {
                                for token in group {
                                    token.set_context(plan.remap(token.context()));
                                }
                            }
                            test_context(plan.block_map(), groups)?;
                        }
                        if trace {
                            eprintln!(
                                "adaptive_joint_hf scan={orders:#x} arm_bits={arm_bits} best_bits={best}"
                            );
                        }
                    }
                }
                if trace {
                    eprintln!(
                        "adaptive_joint_hf incumbent_bits={incumbent_bits} winner_bits={best} orders={used_orders:#x} contexts={}",
                        block_ctx_map.num_ctxs
                    );
                }
                if adaptive_context_runs && let BuiltEntropyCode::Ans(code) = &mut ac_built_codes[0]
                {
                    let mut recode_sections = false;
                    let smoothed = if adaptive_policy.rate_model.smooth_context_map {
                        let streams: Vec<_> = ac_section_tokens_per_pass[0]
                            .iter()
                            .map(Vec::as_slice)
                            .collect();
                        let res =
                            crate::entropy_coding::encode::extraslow_refine::smooth_context_map(
                                code, &streams, !single, stop,
                            )?;
                        if res.is_some() {
                            recode_sections = true;
                        }
                        res
                    } else {
                        None
                    };
                    let runs =
                        crate::entropy_coding::encode::extraslow_refine::fill_unused_contexts(
                            code,
                            ac_section_tokens_per_pass[0].iter().map(Vec::as_slice),
                            stop,
                        )?;
                    if adaptive_source_map {
                        final_ac_context_map =
                            crate::entropy_coding::encode::extraslow_refine::source_context_map(
                                code, stop,
                            )?;
                    }
                    // Used contexts only change when `smooth_context_map` adopts
                    // a shorter assignment; in that case re-encode cached AC
                    // sections cleanly with the paired writer.
                    if (smoothed.is_some() || runs.is_some() || final_ac_context_map.is_some())
                        && let Some(sections) = &mut raced_ac_sections
                    {
                        let mut global = BitWriter::with_capacity(sections[0].len());
                        self.write_ac_global_with_tuning(
                            num_groups,
                            &ac_built_codes,
                            used_orders,
                            coeff_order_tokens.as_deref(),
                            &ac_lz77_params_per_pass,
                            &mut global,
                            tuning_hfglobal_parity,
                            params.custom_dequant.as_deref(),
                            active,
                            final_ac_context_map
                                .as_ref()
                                .map(|(bytes, bits)| (bytes.as_slice(), *bits)),
                        )?;
                        sections[0] = global.finish_with_padding();
                        if recode_sections
                            && let BuiltEntropyCode::Ans(ans_code) = &ac_built_codes[0]
                        {
                            let groups = &ac_section_tokens_per_pass[0];
                            let pairs = groups.len().div_ceil(2);
                            let paired = crate::parallel::parallel_map_result(pairs, |pair| {
                                crate::error::check_stop(stop)?;
                                let i0 = 2 * pair;
                                let i1 = i0 + 1;
                                if i1 < groups.len() {
                                    let mut w0 = BitWriter::with_capacity(1024);
                                    let mut w1 = BitWriter::with_capacity(1024);
                                    crate::entropy_coding::encode_ans::write_tokens_ans_pair_stop(
                                        [&groups[i0], &groups[i1]],
                                        ans_code,
                                        None,
                                        [&mut w0, &mut w1],
                                        stop,
                                    )?;
                                    Ok((w0.finish_with_padding(), Some(w1.finish_with_padding())))
                                } else {
                                    let mut w0 = BitWriter::with_capacity(1024);
                                    crate::entropy_coding::encode_ans::write_tokens_ans_stop(
                                        &groups[i0],
                                        ans_code,
                                        None,
                                        &mut w0,
                                        stop,
                                    )?;
                                    Ok((w0.finish_with_padding(), None))
                                }
                            })?;
                            sections.truncate(1);
                            for (b0, b1) in paired {
                                sections.push(b0);
                                if let Some(b1) = b1 {
                                    sections.push(b1);
                                }
                            }
                        }
                    }
                    if trace {
                        if let Some((before, after)) = smoothed {
                            eprintln!("adaptive_hf_smooth_map total_bits={before}->{after}");
                        }
                        if let Some((before, after)) = runs {
                            eprintln!("adaptive_hf_context_runs map_bits={before}->{after}");
                        }
                        if let Some((_, bits)) = &final_ac_context_map {
                            eprintln!("adaptive_hf_source_map map_bits={bits}");
                        }
                    }
                }
            } else {
                let natural = core::iter::once((0, None));
                let frequency = (mask != 0).then_some((mask, Some(proposal.as_slice())));
                for (orders, candidate) in natural.chain(frequency) {
                    if orders == used_orders
                        && (orders == 0 || candidate == custom_order_map.as_deref())
                    {
                        continue;
                    }
                    let sections = vec![collect(&block_ctx_map, candidate, orders)?];
                    let codes = build_ac_codes(
                        block_ctx_map.num_ac_contexts(),
                        &sections,
                        &ac_lz77_params_per_pass,
                    );
                    let order_tokens = candidate
                        .map(|order| super::coeff_order::tokenize_coeff_orders(order, orders));
                    let (cost, _) = measure(
                        &codes,
                        &block_ctx_map,
                        orders,
                        order_tokens.as_deref(),
                        &sections[0],
                    )?;
                    if cost < best {
                        best = cost;
                        used_orders = orders;
                        custom_order_map = candidate.map(|map| map.to_vec());
                        coeff_order_tokens = order_tokens;
                        ac_section_tokens_per_pass = sections;
                        ac_built_codes = codes;
                    }
                }

                let fine = BlockCtxMap::extraslow_price_contexts(quant_field);
                let token_bytes = ac_section_tokens_per_pass[0]
                    .iter()
                    .map(|tokens| {
                        tokens.len() as u64 * (2 * size_of::<Token>() + size_of::<u16>()) as u64
                    })
                    .sum();
                let scan_bits = best;
                if let Ok(_budget) =
                    crate::budget::MemoryBudget::reserve_opt(self.budget.as_ref(), token_bytes)
                {
                    let mut groups = collect(&fine, custom_order_map.as_deref(), used_orders)?;
                    match propose(&groups, fine.qf_thresholds[0], self.budget.as_ref(), stop) {
                        Ok(proposed) => {
                            const PLAN_MARGIN: usize = 256;
                            let mut baseline_bits = usize::MAX;
                            let saved = proposed.as_ref().map(|_| {
                                groups
                                    .iter()
                                    .map(|tokens| {
                                        tokens
                                            .iter()
                                            .map(|token| token.context() as u16)
                                            .collect::<Vec<_>>()
                                    })
                                    .collect::<Vec<_>>()
                            });
                            for (i, plan) in core::iter::once(Plan::baseline())
                                .chain(proposed)
                                .enumerate()
                            {
                                let map = plan.block_map();
                                for (g, tokens) in groups.iter_mut().enumerate() {
                                    for (offset, token) in tokens.iter_mut().enumerate() {
                                        let ctx = saved.as_ref().map_or_else(
                                            || token.context(),
                                            |contexts| u32::from(contexts[g][offset]),
                                        );
                                        token.set_context(plan.remap(ctx));
                                    }
                                }
                                let sections = vec![groups];
                                let codes = build_ac_codes(
                                    map.num_ac_contexts(),
                                    &sections,
                                    &ac_lz77_params_per_pass,
                                );
                                let (cost, _) = measure(
                                    &codes,
                                    &map,
                                    used_orders,
                                    coeff_order_tokens.as_deref(),
                                    &sections[0],
                                )?;
                                if i == 0 {
                                    baseline_bits = cost;
                                }
                                // The LF header is byte-aligned with the rest of LF Global.
                                // Include headroom for its padding and possible TOC step.
                                if cost + 32 < best
                                    && (i == 0 || cost + PLAN_MARGIN < baseline_bits)
                                {
                                    best = cost;
                                    block_ctx_map = map;
                                    let mut incumbent = sections;
                                    core::mem::swap(
                                        &mut ac_section_tokens_per_pass,
                                        &mut incumbent,
                                    );
                                    groups = incumbent.pop().expect("single AC pass");
                                    if i == 0
                                        && let Some(saved) = &saved
                                    {
                                        // The next remap needs the same settled token values.
                                        groups.clone_from(&ac_section_tokens_per_pass[0]);
                                        debug_assert_eq!(groups.len(), saved.len());
                                    }
                                    ac_built_codes = codes;
                                } else {
                                    groups = sections.into_iter().next().expect("single AC pass");
                                }
                            }
                        }
                        Err(crate::error::Error::AllocationLimit { .. }) => {}
                        Err(error) => return Err(error),
                    }
                }
                if trace {
                    eprintln!(
                        "adaptive_hf_entropy incumbent_bits={incumbent_bits} scan_bits={scan_bits} winner_bits={best} contexts={}",
                        block_ctx_map.num_ctxs,
                    );
                }
            }
        }
        #[cfg(feature = "adaptive-rdo")]
        if !adaptive_joint_hf
            && adaptive_context_runs
            && extras.is_empty()
            && num_passes == 1
            && ac_lz77_params_per_pass[0].is_none()
            && let BuiltEntropyCode::Ans(code) = &mut ac_built_codes[0]
        {
            let single = num_groups == 1 && num_dc_groups == 1;
            let active_policy = adaptive_policy
                .unwrap_or_else(super::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive);
            if active_policy.rate_model.smooth_context_map {
                let streams: Vec<_> = ac_section_tokens_per_pass[0]
                    .iter()
                    .map(Vec::as_slice)
                    .collect();
                let _ = crate::entropy_coding::encode::extraslow_refine::smooth_context_map(
                    code, &streams, !single, stop,
                )?;
            }
            let _ = crate::entropy_coding::encode::extraslow_refine::fill_unused_contexts(
                code,
                ac_section_tokens_per_pass[0].iter().map(Vec::as_slice),
                stop,
            )?;
            if adaptive_source_map {
                final_ac_context_map =
                    crate::entropy_coding::encode::extraslow_refine::source_context_map(
                        code, stop,
                    )?;
            }
        }

        #[cfg(feature = "adaptive-rdo")]
        if adaptive_multipass_hf && ac_lz77_params_per_pass.iter().all(Option::is_none) {
            use super::ac_context::extraslow::{Plan, propose_slices};

            let trace = super::regional_pipeline::trace_enabled();
            let active = super::quant::active_slot_mask(ac_strategy);
            let wire_cost = |bits: usize| -> usize {
                let bytes = bits.div_ceil(8);
                bytes * 8 + toc_entry_bits(bytes)
            };
            let adaptive_policy = adaptive_policy
                .unwrap_or_else(super::adaptive_rdo::policy::OperatingPolicy::resolve_adaptive);

            let measure_mp = |codes: &[BuiltEntropyCode],
                              map: &BlockCtxMap,
                              orders: u32,
                              permutation: Option<&[Token]>,
                              per_pass_groups: &[Vec<Vec<Token>>],
                              pass_ctx_maps: &[Option<(Vec<u8>, usize)>]|
             -> Result<usize> {
                crate::error::check_stop(stop)?;
                let mut wire = BitWriter::with_capacity(1024);
                self.write_dc_global(
                    params,
                    num_dc_groups,
                    &dc_built_code,
                    noise_params,
                    dc_lz77_params.as_ref(),
                    map,
                    learned_tree_tokens.as_deref(),
                    patches,
                    extras.len(),
                    splines,
                    dc_quant_custom,
                    &mut wire,
                    stop,
                    false,
                )?;
                let mut bits = wire_cost(wire.bits_written());

                let mut wire = BitWriter::with_capacity(4096);
                let map_refs: Vec<Option<(&[u8], usize)>> = pass_ctx_maps
                    .iter()
                    .map(|m| m.as_ref().map(|(bytes, b)| (bytes.as_slice(), *b)))
                    .collect();
                self.write_ac_global_with_pass_maps(
                    num_groups,
                    codes,
                    orders,
                    permutation,
                    &ac_lz77_params_per_pass,
                    &mut wire,
                    tuning_hfglobal_parity,
                    params.custom_dequant.as_deref(),
                    active,
                    &map_refs,
                )?;
                bits += wire_cost(wire.bits_written());

                for (pass, groups) in per_pass_groups.iter().enumerate() {
                    if let BuiltEntropyCode::Ans(ans_code) = &codes[pass] {
                        let mut i = 0;
                        while i + 1 < groups.len() {
                            crate::error::check_stop(stop)?;
                            let [b0, b1] =
                                crate::entropy_coding::encode_ans::count_tokens_ans_pair_stop(
                                    [&groups[i], &groups[i + 1]],
                                    ans_code,
                                    None,
                                    stop,
                                )?;
                            bits += wire_cost(b0) + wire_cost(b1);
                            i += 2;
                        }
                        if i < groups.len() {
                            crate::error::check_stop(stop)?;
                            let b0 = crate::entropy_coding::encode_ans::count_tokens_ans_stop(
                                &groups[i], ans_code, None, stop,
                            )?;
                            bits += wire_cost(b0);
                        }
                    } else {
                        for tokens in groups {
                            crate::error::check_stop(stop)?;
                            let mut wire = BitWriter::with_capacity(1024);
                            codes[pass].write_tokens(tokens, None, &mut wire)?;
                            bits += wire_cost(wire.bits_written());
                        }
                    }
                }
                Ok(bits)
            };

            let collect_mp = |map: &BlockCtxMap,
                              candidate: Option<&[Vec<Vec<u32>>]>,
                              orders: u32|
             -> Result<Vec<Vec<Vec<Token>>>> {
                let per_group = crate::parallel::parallel_map_result(num_groups, |g| {
                    crate::error::check_stop(stop)?;
                    Ok(tokenize_ac_group_with_salience(
                        g,
                        xsize_blocks,
                        ysize_blocks,
                        xsize_groups,
                        quant_ac,
                        nzeros,
                        raw_nzeros,
                        quant_field,
                        ac_strategy,
                        map,
                        candidate,
                        orders,
                        &pass_config,
                        self.salience_prog_plan.as_ref(),
                    ))
                })?;
                let mut per_pass = vec![Vec::with_capacity(num_groups); num_passes];
                for mut g_passes in per_group {
                    for pass in (0..num_passes).rev() {
                        per_pass[pass].push(g_passes.pop().expect("pass tokens"));
                    }
                }
                Ok(per_pass)
            };

            let mut best = measure_mp(
                &ac_built_codes,
                &block_ctx_map,
                used_orders,
                coeff_order_tokens.as_deref(),
                &ac_section_tokens_per_pass,
                &[],
            )?;
            let incumbent_bits = best;

            let refine_pass_codes = |codes: &mut Vec<BuiltEntropyCode>,
                                     cost: &mut usize,
                                     map: &BlockCtxMap,
                                     orders: u32,
                                     header: Option<&[Token]>,
                                     sections: &[Vec<Vec<Token>>],
                                     best_ref: usize|
             -> Result<()> {
                if adaptive_source_partition && *cost <= best_ref.saturating_add(best_ref / 25) {
                    let candidates = crate::parallel::parallel_map_result(num_passes, |pass| {
                        crate::error::check_stop(stop)?;
                        let streams: Vec<&[Token]> =
                            sections[pass].iter().map(Vec::as_slice).collect();
                        match crate::entropy_coding::encode::extraslow_refine::build_source_partition_wide(
                            &streams,
                            map.num_ac_contexts(),
                            self.budget.as_ref(),
                            stop,
                        ) {
                            Ok(opt) => Ok(opt),
                            Err(crate::error::Error::AllocationLimit { .. }) => Ok(None),
                            Err(e) => Err(e),
                        }
                    })?;
                    for (pass, cand_opt) in candidates.into_iter().enumerate() {
                        if let Some(source) = cand_opt {
                            let prev =
                                core::mem::replace(&mut codes[pass], BuiltEntropyCode::Ans(source));
                            let cand_cost = measure_mp(codes, map, orders, header, sections, &[])?;
                            if cand_cost < *cost {
                                *cost = cand_cost;
                            } else {
                                codes[pass] = prev;
                            }
                        }
                    }
                }
                if adaptive_exhaustive_hf && *cost <= best_ref.saturating_add(best_ref / 100) {
                    for pass in 0..num_passes {
                        crate::error::check_stop(stop)?;
                        if let BuiltEntropyCode::Ans(code) = &codes[pass]
                            && let Some(refined) =
                                crate::entropy_coding::encode::extraslow_refine::refine(
                                    code,
                                    sections[pass].iter().map(Vec::as_slice),
                                    stop,
                                )?
                        {
                            let prev = core::mem::replace(
                                &mut codes[pass],
                                BuiltEntropyCode::Ans(refined),
                            );
                            let cand_cost = measure_mp(codes, map, orders, header, sections, &[])?;
                            if cand_cost < *cost {
                                *cost = cand_cost;
                            } else {
                                codes[pass] = prev;
                            }
                        }
                    }
                }
                Ok(())
            };

            // First optimize the incumbent's per-pass codes in place so every
            // subsequent (scan, BlockCtxMap) candidate competes against a
            // refined baseline (refine_pass_codes only accepts strict wins).
            let best_snapshot = best;
            refine_pass_codes(
                &mut ac_built_codes,
                &mut best,
                &block_ctx_map,
                used_orders,
                coeff_order_tokens.as_deref(),
                &ac_section_tokens_per_pass,
                best_snapshot,
            )?;

            // Bounded multi-pass (scan × BlockCtxMap) trial using
            // BlockCtxMap::extraslow_price_contexts + Plan::baseline()/propose_slices
            // and natural/derived/proposal coeff orders.
            let fine = BlockCtxMap::extraslow_price_contexts(quant_field);
            let base = block_ctx_map.clone();
            let old_scan = custom_order_map.clone();
            let old_orders = used_orders;
            let derived = adaptive_derived_orders
                .as_ref()
                .and_then(|(orders, m)| (*m != 0).then_some((*m, Some(orders.as_slice()))));
            let frequency = adaptive_order_proposal
                .as_ref()
                .and_then(|(orders, m)| (*m != 0).then_some((*m, Some(orders.as_slice()))));
            let current = (old_orders != 0).then_some((old_orders, old_scan.as_deref()));
            let mut scans = Vec::with_capacity(4);
            for scan in core::iter::once((0u32, None))
                .chain(derived)
                .chain(frequency)
                .chain(current)
            {
                if !scans.contains(&scan) {
                    scans.push(scan);
                }
            }

            let total_tokens: u64 = ac_section_tokens_per_pass
                .iter()
                .flat_map(|p| p.iter())
                .map(|t| t.len() as u64)
                .sum();
            let token_bytes = total_tokens * (3 * size_of::<Token>() + size_of::<u16>()) as u64;
            if let Ok(_budget) =
                crate::budget::MemoryBudget::reserve_opt(self.budget.as_ref(), token_bytes)
            {
                for (orders, scan) in scans {
                    crate::error::check_stop(stop)?;
                    let header = scan.map(|m| super::coeff_order::tokenize_coeff_orders(m, orders));
                    let mut test_context = |map: BlockCtxMap,
                                            sections: Vec<Vec<Vec<Token>>>|
                     -> Result<()> {
                        let mut codes = build_ac_codes(
                            map.num_ac_contexts(),
                            &sections,
                            &ac_lz77_params_per_pass,
                        );
                        let mut cost =
                            measure_mp(&codes, &map, orders, header.as_deref(), &sections, &[])?;
                        refine_pass_codes(
                            &mut codes,
                            &mut cost,
                            &map,
                            orders,
                            header.as_deref(),
                            &sections,
                            best,
                        )?;
                        if cost < best || (cost == best && orders == 0 && used_orders != 0) {
                            best = cost;
                            block_ctx_map = map;
                            used_orders = orders;
                            custom_order_map = scan.map(<[_]>::to_vec);
                            coeff_order_tokens = header.clone();
                            ac_section_tokens_per_pass = sections;
                            ac_built_codes = codes;
                        }
                        Ok(())
                    };

                    if orders != old_orders || scan != old_scan.as_deref() {
                        test_context(base.clone(), collect_mp(&base, scan, orders)?)?;
                    }
                    let fine_sections = collect_mp(&fine, scan, orders)?;
                    let all_slices: Vec<&[Token]> = fine_sections
                        .iter()
                        .flat_map(|p| p.iter().map(Vec::as_slice))
                        .collect();
                    let learned = match propose_slices(
                        &all_slices,
                        fine.qf_thresholds[0],
                        self.budget.as_ref(),
                        stop,
                    ) {
                        Ok(candidate) => candidate,
                        Err(crate::error::Error::AllocationLimit { .. }) => None,
                        Err(e) => return Err(e),
                    };
                    for plan in core::iter::once(Plan::baseline()).chain(learned) {
                        let mut sections = fine_sections.clone();
                        for pass_groups in &mut sections {
                            for group in pass_groups {
                                for token in group {
                                    token.set_context(plan.remap(token.context()));
                                }
                            }
                        }
                        test_context(plan.block_map(), sections)?;
                    }
                }
            }

            // Per-pass context-map smoothing, unused-context run-filling, and
            // source-encoded context map selection (each strictly non-increasing
            // on wire bits, with source_context_map verified against measure_mp).
            if adaptive_context_runs {
                let mut pass_ctx_maps: Vec<Option<(Vec<u8>, usize)>> = vec![None; num_passes];
                for pass in 0..num_passes {
                    crate::error::check_stop(stop)?;
                    let mut changed = false;
                    let mut cand_src_map = None;
                    if let BuiltEntropyCode::Ans(code) = &mut ac_built_codes[pass] {
                        let streams: Vec<&[Token]> = ac_section_tokens_per_pass[pass]
                            .iter()
                            .map(Vec::as_slice)
                            .collect();
                        if adaptive_policy.rate_model.smooth_context_map
                            && crate::entropy_coding::encode::extraslow_refine::smooth_context_map(
                                code, &streams, true, stop,
                            )?
                            .is_some()
                        {
                            changed = true;
                        }
                        if crate::entropy_coding::encode::extraslow_refine::fill_unused_contexts(
                            code,
                            ac_section_tokens_per_pass[pass].iter().map(Vec::as_slice),
                            stop,
                        )?
                        .is_some()
                        {
                            changed = true;
                        }
                        if adaptive_source_map {
                            cand_src_map =
                                crate::entropy_coding::encode::extraslow_refine::source_context_map(
                                    code, stop,
                                )?;
                        }
                    }
                    if changed {
                        best = measure_mp(
                            &ac_built_codes,
                            &block_ctx_map,
                            used_orders,
                            coeff_order_tokens.as_deref(),
                            &ac_section_tokens_per_pass,
                            &pass_ctx_maps,
                        )?;
                    }
                    if cand_src_map.is_some() {
                        let prev_map = core::mem::replace(&mut pass_ctx_maps[pass], cand_src_map);
                        let cand_cost = measure_mp(
                            &ac_built_codes,
                            &block_ctx_map,
                            used_orders,
                            coeff_order_tokens.as_deref(),
                            &ac_section_tokens_per_pass,
                            &pass_ctx_maps,
                        )?;
                        if cand_cost < best {
                            best = cand_cost;
                        } else {
                            pass_ctx_maps[pass] = prev_map;
                        }
                    }
                }
                if pass_ctx_maps.iter().any(Option::is_some) {
                    final_ac_context_maps_per_pass = pass_ctx_maps;
                }
            }

            if trace {
                eprintln!(
                    "adaptive_multipass_hf passes={num_passes} incumbent_bits={incumbent_bits} winner_bits={best} orders={used_orders:#x} contexts={}",
                    block_ctx_map.num_ctxs
                );
            }
        }

        if let Some(run) = adaptive
            && num_passes == 1
            && !self.profile.entropy_codes_libjxl_parity
            && self.profile.decoding_speed_tier == 0
            && extras.is_empty()
            && ac_lz77_params_per_pass[0].is_none()
            && raced_ac_sections.is_none()
            && final_ac_context_map.is_none()
            && final_ac_context_maps_per_pass.is_empty()
        {
            let trials = super::effort_trial::Trials {
                run,
                groups: &ac_section_tokens_per_pass[0],
                budget: self.budget.as_ref(),
                stop,
                single_section: num_groups == 1 && num_dc_groups == 1,
                pixels: width * height,
                code_build_time,
                flatness: self
                    .zenanalyze_proxies
                    .map(|proxies| proxies.flat_color_block_ratio),
            };
            trials.refine(
                &mut ac_built_codes[0],
                crate::entropy_coding::encode::AnsBuildOptions {
                    enhanced_clustering: self.profile.enhanced_clustering_vardct,
                    optimize_uint_configs: self.profile.optimize_uint_configs_vardct,
                    total_pixel_hint: Some(width * height),
                    ans_strategy: self.profile.ans_histogram_strategy_vardct,
                    libjxl_params: false,
                },
                |code| {
                    let mut global = BitWriter::with_capacity(4096);
                    self.write_ac_global_with_tuning(
                        num_groups,
                        core::slice::from_ref(code),
                        used_orders,
                        coeff_order_tokens.as_deref(),
                        &ac_lz77_params_per_pass,
                        &mut global,
                        tuning_hfglobal_parity,
                        params.custom_dequant.as_deref(),
                        super::quant::active_slot_mask(ac_strategy),
                        None,
                    )?;
                    Ok(global.bits_written())
                },
                toc_entry_bits,
            )?;
        }

        #[cfg(feature = "std")]
        if let Some(run) = adaptive {
            run.progress_to(crate::api::AdaptivePhase::Output);
            crate::error::check_stop(stop)?;
        }

        // ── Pass 2: Write bitstream ──

        let num_extra_channels = extras.len();

        // W44-200: env-var-gated per-section byte dump. Set
        // `JXL_W44_200_SECTION_DUMP=<file>` to emit a TSV row per encode
        // containing sub-section byte counts (LfGlobal, LfGroup, HfGlobal,
        // AcGroups, frame header + TOC overhead). Bitstream byte-identical
        // with env unset. Used by `examples/w44_200_section_audit.rs` to
        // localize the +6.24% byte overspend on 3637739 cid22 e7 d=4 vs
        // cjxl libjxl reference (W44-198/199 honest-stop follow-on).
        let w44_200_dump_path: Option<String> = std::env::var("JXL_W44_200_SECTION_DUMP").ok();
        let w44_200_label: String =
            std::env::var("JXL_W44_200_LABEL").unwrap_or_else(|_| "unlabeled".into());
        let w44_200_frame_header_start_bits = writer.bits_written();

        // Write frame header
        {
            let mut fh = FrameHeader::lossy();
            fh.x_qm_scale = params.x_qm_scale;
            fh.b_qm_scale = params.b_qm_scale;
            fh.epf_iters = params.epf_iters;
            fh.epf_sigma = if params.epf_iters > 0 {
                params.epf_sigma.map(|sig| sig.to_array())
            } else {
                None
            };
            fh.gaborish = self.enable_gaborish;
            fh.upsampling = self.upsampling;
            // T4: libjxl leaves `kSkipAdaptiveDCSmoothing` clear on every
            // non-JPEG lossy frame (`enc_frame.cc:513` sets it only for
            // `jpeg_data`), which asks the decoder to run adaptive DC
            // smoothing. It is a decoder-side post-filter, so clearing the
            // bit needs no encoder-side work.
            if params.dc_adaptive_smoothing(self.resolved_improvements.dc_adaptive_smoothing) {
                fh.flags &= !crate::headers::frame_header::SKIP_ADAPTIVE_LF_SMOOTHING;
            }
            // T4: libjxl's one-bit frame header. Only reachable once the
            // flag above clears `flags` — a non-zero `flags` is itself a
            // non-default field, so these two gates compose.
            fh.all_default_fast_path = self.resolved_improvements.header_all_default_fast_paths;
            if noise_params.is_some() {
                fh.flags |= crate::headers::frame_header::ENABLE_NOISE;
            }
            if patches.is_some() {
                fh.flags |= crate::headers::frame_header::PATCHES_FLAG;
            }
            if splines.is_some() {
                fh.flags |= crate::headers::frame_header::SPLINES_FLAG;
            }
            if self.use_lf_frame {
                fh.flags |= crate::headers::frame_header::USE_LF_FRAME;
            }
            // Extra channels are coded at the SAME resolution as the colour
            // channels here: the api downsamples alpha by `upsampling`
            // alongside the colour planes (`box_downsample_alpha_u8`), and
            // non-alpha extras are rejected outright at `resampling > 1`.
            // So `ec_upsampling` must equal `upsampling` — a bare `1` next to
            // `upsampling = 2` is not merely wrong-sized, it is an INVALID
            // header the spec forbids and decoders reject ("EC upsampling <
            // color upsampling"). libjxl reaches the same value from the
            // other side: `ec_resampling` defaults to `resampling`
            // (`enc_frame.cc:118-120`), is hard-clamped up to it
            // (`enc_frame.cc:2658-2659`), and fills
            // `extra_channel_upsampling` uniformly (`enc_frame.cc:461-463`).
            fh.ec_upsampling = vec![fh.upsampling.max(1); num_extra_channels];
            fh.ec_blend_modes = vec![BlendMode::Replace; num_extra_channels];

            // Progressive pass configuration
            if pass_config.is_progressive() {
                fh.num_passes = pass_config.num_passes;
                fh.pass_shifts = pass_config.shifts.clone();
                fh.num_ds = pass_config.num_ds;
                fh.ds_downsample = pass_config.ds_downsample.clone();
                fh.ds_last_pass = pass_config.ds_last_pass.clone();
            }

            // Apply animation frame options if provided
            if let Some(opts) = frame_options {
                fh.canvas_size = opts.canvas_size;
                fh.have_animation = opts.have_animation;
                fh.have_timecodes = opts.have_timecodes;
                fh.duration = opts.duration;
                fh.is_last = opts.is_last;
                if let Some(tc) = opts.timecode {
                    fh.timecode = tc;
                }
                if let Some(ref name) = opts.name {
                    fh.name = name.clone();
                }
                if let Some(ref crop) = opts.crop {
                    fh.x0 = crop.x0;
                    fh.y0 = crop.y0;
                    fh.width = crop.width;
                    fh.height = crop.height;
                    fh.blend_mode = BlendMode::Replace;
                    fh.blend_source = 1;
                    // Mirror the main `blend_source` onto every extra
                    // channel. Without this, ec defaults to `source=0`
                    // (the empty initial canvas) — `Replace`-over-
                    // source-0 on a crop resets the canvas alpha to
                    // the encoded pixels and zeros everywhere else.
                    // Mirrors the modular path's fix in
                    // `modular/frame.rs::apply_animation_to_header`.
                    fh.ec_blend_sources = vec![fh.blend_source; num_extra_channels];
                }
                // Per-frame blend override wins over the crop default.
                if let Some(mode) = opts.blend_mode {
                    fh.blend_mode = mode;
                }
                if let Some(source) = opts.blend_source {
                    fh.blend_source = source;
                }
                // For animation, save non-last frames to reference slot 1
                // so crop frames can composite onto the previous canvas.
                if opts.have_animation && !opts.is_last {
                    fh.save_as_reference = 1;
                }
                // Per-frame override wins last.
                if let Some(slot) = opts.save_as_reference {
                    fh.save_as_reference = slot;
                }
                // Chunk-2 `with_auto_delta_frames` RGBA support: when the
                // caller wants the main blend mode to apply to extras too
                // (e.g. `Add`-over-zero on RGBA identity frames so alpha
                // also gets `Add`ed-with-zero = no-op), override the
                // default `Replace`-for-all-extras here AND mirror the
                // main `blend_source` onto every ec so the extras
                // composite against the same reference slot the main
                // frame uses. Without the source mirror the extras
                // would target slot 0 (the empty initial canvas) and
                // decode as the encoded zero instead of preserving the
                // previous-frame alpha. `None` keeps the existing
                // `Replace` + slot-0 default.
                if let Some(ec_mode) = opts.ec_blend_mode_override {
                    fh.ec_blend_modes = vec![ec_mode; num_extra_channels];
                    fh.ec_blend_sources = vec![fh.blend_source; num_extra_channels];
                }
                // Reference-only frames are stored to a save slot but
                // NOT displayed during playback. The bitstream writer
                // (`headers/frame_header.rs::write`) gates duration /
                // is_last / x0,y0 / blending_info on the `normal_frame`
                // predicate (Regular or SkipProgressive), so simply
                // flipping `frame_type = ReferenceOnly` here is enough
                // to emit the correct bitstream layout. We also force
                // `is_last = false` (the spec disallows ReferenceOnly
                // as the last frame — public-API validation rejects
                // that combination), default the save slot to `1` when
                // the caller didn't pick one, and select
                // post-transform storage when a later color blend consumes
                // this layer. Patch dictionaries keep pre-transform storage.
                if opts.reference_only {
                    fh.frame_type = crate::headers::frame_header::FrameType::ReferenceOnly;
                    fh.is_last = false;
                    if opts.save_as_reference.is_none() && fh.save_as_reference == 0 {
                        fh.save_as_reference = 1;
                    }
                    fh.save_before_ct = !opts.reference_only_after_ct;
                }
            }

            fh.write(writer)?;
        }
        let w44_200_frame_header_end_bits = writer.bits_written();

        // A shared strict stream already owns its extras. Otherwise build
        // the optional squeeze transform once and use its partition below.
        let squeeze_pipeline = if !extras.is_empty() && global_stream_state.is_none() {
            self.maybe_build_alpha_squeeze_pipeline(extras, width, height)?
        } else {
            None
        };
        let squeeze_partition = squeeze_pipeline.as_ref().map(|p| p.partition(GROUP_DIM));
        let extras_in_global = num_groups == 1 || global_stream_state.is_some();
        #[cfg(feature = "adaptive-rdo")]
        let race_lf_header = self.adaptive_rdo
            && num_passes == 1
            && extras.is_empty()
            && frame_options.is_none()
            && !self.use_lf_frame
            && dc_lz77_params.is_none()
            && study_arm("IMAZEN_JXLRDO_ADAPTIVE_LF_TREE").as_deref()
                == Some("source-raced-v1".as_ref());
        #[cfg(not(feature = "adaptive-rdo"))]
        let race_lf_header = false;
        let mut dc_global = BitWriter::with_capacity(4096);
        self.write_dc_global(
            params,
            num_dc_groups,
            &dc_built_code,
            noise_params,
            dc_lz77_params.as_ref(),
            &block_ctx_map,
            learned_tree_tokens.as_deref(),
            patches,
            extras.len(),
            splines,
            dc_quant_custom,
            &mut dc_global,
            stop,
            race_lf_header,
        )?;

        #[cfg(feature = "adaptive-rdo")]
        if self.adaptive_rdo
            && num_passes == 1
            && extras.is_empty()
            && frame_options.is_none()
            && !self.use_lf_frame
            && dc_lz77_params.is_none()
            && (race_lf_header
                || study_arm("IMAZEN_JXLRDO_ADAPTIVE_LF_TREE").as_deref()
                    == Some("source-compact-v1".as_ref()))
            && let (Some(wire), BuiltEntropyCode::Ans(code)) =
                (learned_tree_tokens.as_deref(), &mut dc_built_code)
            && let Some(compacted) =
                super::adaptive_rdo::dc_tree_compact::compact(wire, &code.context_map)
        {
            let original_map = core::mem::replace(&mut code.context_map, compacted.context_map);
            let mut candidate = BitWriter::with_capacity(4096);
            self.write_dc_global(
                params,
                num_dc_groups,
                &dc_built_code,
                noise_params,
                None,
                &block_ctx_map,
                Some(&compacted.wire),
                patches,
                0,
                splines,
                dc_quant_custom,
                &mut candidate,
                stop,
                race_lf_header,
            )?;
            let (before, after) = (dc_global.bits_written(), candidate.bits_written());
            if std::env::var_os("IMAZEN_JXLRDO_AC_METADATA_TRACE").is_some() {
                eprintln!("adaptive_lf_tree_compact global_bits={before}->{after}");
            }
            if after < before {
                for tokens in dc_tokens_per_group
                    .iter_mut()
                    .chain(&mut ac_metadata_tokens_per_group)
                {
                    for token in tokens {
                        token.set_context(compacted.leaf_remap[token.context() as usize]);
                    }
                }
                dc_global = candidate;
            } else if let BuiltEntropyCode::Ans(code) = &mut dc_built_code {
                code.context_map = original_map;
            }
        }

        // Channel placement is independent of the TOC layout: a small
        // image still carries extras in LfGlobal when AC is progressive.
        if !extras.is_empty() {
            if let Some((global_tokens, global_transforms)) = global_stream_state.as_ref() {
                // Strict libjxl `EncodeStream(ModularGlobal)`
                // (`enc_modular.cc:1337-1385`): GroupHeader with
                // `use_global_tree = true`, all-default WP header,
                // and the image's transform descriptors (the
                // ChannelCompact `kPalette`s from
                // `build_global_stream_image`), then the stream's
                // tokens under the shared modular code.
                dc_global.write(1, 1)?; // use_global_tree = true
                dc_global.write(1, 1)?; // wp_header all_default
                crate::modular::encode::write_num_transforms(
                    &mut dc_global,
                    global_transforms.len() as u32,
                )?;
                for t in global_transforms {
                    crate::modular::encode::write_palette_transform(
                        &mut dc_global,
                        t.begin_c,
                        1,
                        t.nb_colors,
                        0,
                        0,
                    )?;
                }
                dc_built_code.write_tokens(
                    global_tokens,
                    dc_lz77_params.as_ref(),
                    &mut dc_global,
                )?;
            } else if num_groups == 1 {
                // Normal writer, also used as the exact path's
                // fallback when no shared global stream was prepared.
                // Chunk-2 alpha squeeze opt-in (W14-4 follow-on):
                // route a single alpha extra through the responsive=1
                // squeeze pipeline instead of the raw-pixel quantizer.
                // Engaged when `with_alpha_squeeze(true)` AND
                // `alpha_distance > 0` AND the only extra is alpha.
                // Multi-extra (alpha + depth, alpha + spot, …) and
                // non-alpha-as-only-extra cases fall through to the
                // existing raw-pixel writer until chunk-2.b lands.
                if let Some(pipeline) = squeeze_pipeline.as_ref() {
                    Self::write_modular_extras_alpha_squeezed(pipeline, &mut dc_global)?;
                } else {
                    // Compute per-channel lossy quantizers (libjxl parity).
                    // Alpha-typed extras read `alpha_distance`; others stay
                    // at `q == 1` (lossless) until per-channel `ec_distance`
                    // is wired through the public API. All-1 vector keeps
                    // the lossless bit-identical path, so the default
                    // `alpha_distance = None` is byte-for-byte identical
                    // regardless of how many non-alpha extras follow.
                    let quantizers = self.compute_extras_pixel_quantizers(extras);
                    Self::write_modular_extras_global_with_quant(
                        extras,
                        width,
                        height,
                        &quantizers,
                        &mut dc_global,
                    )?;
                }
            } else if let (Some(pipeline), Some(partition)) =
                (squeeze_pipeline.as_ref(), squeeze_partition.as_ref())
            {
                Self::write_modular_extras_alpha_squeezed_global(
                    pipeline,
                    partition,
                    &mut dc_global,
                )?;
            } else {
                Self::write_modular_empty_global(&mut dc_global)?;
            }
        }

        let num_blocks = xsize_blocks * ysize_blocks;
        // Single combined section: only when 1 group AND 1 pass (non-progressive)
        if num_groups == 1 && num_dc_groups == 1 && num_passes == 1 {
            // Single-group: combine sections at the bit level
            let mut dc_group = BitWriter::with_capacity(num_blocks * 10);
            self.write_dc_group_from_tokens_wp(
                0,
                xsize_blocks,
                ysize_blocks,
                xsize_dc_groups,
                &dc_tokens_per_group[0],
                &ac_metadata_tokens_per_group[0],
                ac_strategy,
                &dc_built_code,
                dc_lz77_params.as_ref(),
                &dc_wp_params,
                &mut dc_group,
            )?;

            let mut ac_global = BitWriter::with_capacity(4096);
            let active_dq_mask = super::quant::active_slot_mask(ac_strategy);
            self.write_ac_global_with_tuning(
                num_groups,
                &ac_built_codes,
                used_orders,
                coeff_order_tokens.as_deref(),
                &ac_lz77_params_per_pass,
                &mut ac_global,
                tuning_hfglobal_parity,
                params.custom_dequant.as_deref(),
                active_dq_mask,
                final_ac_context_map
                    .as_ref()
                    .map(|(bytes, bits)| (bytes.as_slice(), *bits)),
            )?;

            let mut ac_group_writer = BitWriter::with_capacity(num_blocks * 100);
            ac_built_codes[0].write_tokens(
                &ac_section_tokens_per_pass[0][0],
                ac_lz77_params_per_pass[0].as_ref(),
                &mut ac_group_writer,
            )?;

            // W44-200: capture sub-section bit counts BEFORE we consume
            // the BitWriters into the combined buffer. Reported via the
            // env-var dump below. No-op when env unset.
            let w44_200_dc_global_bits = dc_global.bits_written();
            let w44_200_dc_group_bits = dc_group.bits_written();
            let w44_200_ac_global_bits = ac_global.bits_written();
            let w44_200_ac_group_bits = ac_group_writer.bits_written();

            let mut combined = dc_global;
            combined.append_unaligned(&dc_group)?;
            combined.append_unaligned(&ac_global)?;
            combined.append_unaligned(&ac_group_writer)?;
            combined.zero_pad_to_byte();
            let combined_bytes = combined.finish();

            let w44_200_toc_start_bits = writer.bits_written();
            write_toc(&[combined_bytes.len()], writer)?;
            let w44_200_toc_end_bits = writer.bits_written();
            writer.append_bytes(&combined_bytes)?;

            // W44-200 dump emission (single-group path).
            if let Some(path) = w44_200_dump_path.as_ref() {
                let new_file = !std::path::Path::new(path).exists();
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    use std::io::Write as _;
                    if new_file {
                        let _ = writeln!(
                            f,
                            "label\tpath\tnum_groups\tnum_dc_groups\tnum_passes\t\
                             frame_header_bits\ttoc_bits\tdc_global_bits\t\
                             dc_group_bits\tac_global_bits\tac_group_bits\t\
                             combined_section_bytes\ttotal_bytes_at_finish"
                        );
                    }
                    let _ = writeln!(
                        f,
                        "{label}\tsingle_group\t{ng}\t{ndg}\t{np}\t{fh}\t{tc}\t{dcg}\t{dcgr}\t{acg}\t{acgr}\t{csb}\t{tot}",
                        label = w44_200_label,
                        ng = num_groups,
                        ndg = num_dc_groups,
                        np = num_passes,
                        fh = w44_200_frame_header_end_bits - w44_200_frame_header_start_bits,
                        tc = w44_200_toc_end_bits - w44_200_toc_start_bits,
                        dcg = w44_200_dc_global_bits,
                        dcgr = w44_200_dc_group_bits,
                        acg = w44_200_ac_global_bits,
                        acgr = w44_200_ac_group_bits,
                        csb = combined_bytes.len(),
                        tot = writer.bits_written() / 8,
                    );
                }
            }
        } else {
            // Multi-group: byte-aligned sections
            let mut sections: Vec<Vec<u8>> = Vec::with_capacity(num_sections);

            // LfGlobal was assembled above for both TOC layouts.
            dc_global.zero_pad_to_byte();
            sections.push(dc_global.finish());

            // ── Chunk-4 (jxl-encoder#11): per-DC-group emit via
            // `encode_dc_group`. Mirrors libjxl `acc28c0`'s
            // `OutputGroups` shape — each DC group iteration produces
            // its LfGroup section AND the HF group sections for HF
            // groups inside its 8×8-HF-group footprint (across all
            // passes). The caller reassembles into the natural section
            // order (LfGlobal → LfGroups… → HfGlobal → HfGroups
            // pass-major). Byte-identical to the prior inline loop
            // since the same helpers are called with the same data.
            //
            // Chunks 5/6/7 will use `encode_dc_group` as the per-region
            // emit primitive for actual streaming (level-2 buffered
            // output / level-3 streaming output) — at that point the
            // dc_global / ac_global slots get accumulated into
            // `global_group_codes[]` rather than written inline.
            let modular_dc_extras = match (squeeze_pipeline.as_ref(), squeeze_partition.as_ref()) {
                (Some(pipeline), Some(partition)) => Some((pipeline, partition)),
                _ => None,
            };

            // Global channels must not be emitted again in the HF groups.
            let group_extras = if extras_in_global { &[][..] } else { extras };
            // Per-channel lossy quantizers (libjxl parity, all-`1`
            // vector keeps the lossless byte-identical path). Computed
            // once for the whole frame so all HF groups carry the same
            // multipliers; matches libjxl's per-channel `quants_[ch_id]`.
            // Mixed extras: alpha gets `alpha_distance`-derived `q`,
            // every other type stays at `q == 1` until per-channel
            // `ec_distance` is wired through the public API.
            let extras_quantizers: alloc::vec::Vec<u32> = if group_extras.is_empty() {
                alloc::vec::Vec::new()
            } else {
                self.compute_extras_pixel_quantizers(extras)
            };
            // Chunk-2.b: per-HF-group modular extras override. When
            // active, each HF group emits the squeeze HF band cropped
            // to its GROUP_DIM region instead of the raw-pixel extras
            // writer. None = unchanged byte-identical no-squeeze path.
            let modular_hf_extras = match (squeeze_pipeline.as_ref(), squeeze_partition.as_ref()) {
                (Some(pipeline), Some(partition)) => Some((pipeline, partition)),
                _ => None,
            };

            // Per-DC-group encode — parallelizable across DC groups
            // (matches the prior shape, just now bundling DC + this
            // group's HF sections into one `EncodedDcGroup` per
            // iteration). Each `encode_dc_group` call is independent;
            // shared state (tokens, codes, ac_strategy) is borrowed
            // read-only.
            let encoded_dc_groups: Vec<EncodedDcGroup> =
                crate::parallel::parallel_map_result(num_dc_groups, |dc_group_idx| {
                    crate::error::check_stop(stop)?;
                    encode_dc_group(
                        self,
                        dc_group_idx,
                        xsize_blocks,
                        ysize_blocks,
                        xsize_groups,
                        ysize_groups,
                        xsize_dc_groups,
                        &dc_tokens_per_group[dc_group_idx],
                        &ac_metadata_tokens_per_group[dc_group_idx],
                        ac_strategy,
                        &dc_built_code,
                        dc_lz77_params.as_ref(),
                        &dc_wp_params,
                        modular_dc_extras,
                        &ac_section_tokens_per_pass,
                        &ac_built_codes,
                        &ac_lz77_params_per_pass,
                        group_extras,
                        &extras_quantizers,
                        modular_hf_extras,
                        width,
                        height,
                        raced_ac_sections.is_none(),
                        stop,
                    )
                })?;

            #[cfg(feature = "__internal_recon_hook")]
            let local_lf_trial = if self.effort == 12
                && self.lossy_tuning == crate::api::LossyTuning::Ssim2
                && extras.is_empty()
                && !self.use_lf_frame
                && frame_options.is_none()
                && num_passes == 1
            {
                super::local_lf_coding::Trial::from_env()
            } else {
                None
            };

            // Reassemble: LfGroups first (natural DC-group order).
            for (group_index, eg) in encoded_dc_groups.iter().enumerate() {
                #[cfg(feature = "__internal_recon_hook")]
                if let Some(trial) = local_lf_trial {
                    use super::local_lf_coding::{self, Trial};
                    let mut best: Option<Vec<u8>> = None;
                    for coding in trial.candidates() {
                        let image = build_vardct_dc_stream_image(
                            quant_dc,
                            group_index,
                            xsize_dc_groups,
                            xsize_blocks,
                            ysize_blocks,
                        )?;
                        let Some(payload) = local_lf_coding::payload(
                            image,
                            (1 + group_index) as u32,
                            coding,
                            &self.profile,
                            self.budget.as_ref(),
                            stop,
                        )?
                        else {
                            continue;
                        };
                        let mut writer = BitWriter::with_capacity(eg.dc_section.len());
                        self.write_dc_group_from_tokens_inner(
                            group_index,
                            xsize_blocks,
                            ysize_blocks,
                            xsize_dc_groups,
                            &dc_tokens_per_group[group_index],
                            &ac_metadata_tokens_per_group[group_index],
                            ac_strategy,
                            &dc_built_code,
                            dc_lz77_params.as_ref(),
                            &dc_wp_params,
                            None,
                            Some(&payload),
                            &mut writer,
                        )?;
                        writer.zero_pad_to_byte();
                        let candidate = writer.finish();
                        std::eprintln!(
                            "local-lf group={group_index} coding={coding:?} stock={} candidate={} dc_bits={}",
                            eg.dc_section.len(),
                            candidate.len(),
                            payload.bits_written() + 2,
                        );
                        // Shrinking an LF group also cannot enlarge its TOC
                        // entry. Compare after padding the complete group.
                        if matches!(trial, Trial::Force(_))
                            || (trial.chooses_shorter()
                                && candidate.len()
                                    < best.as_ref().map_or(eg.dc_section.len(), Vec::len))
                        {
                            best = Some(candidate);
                        }
                    }
                    if let Some(candidate) = best {
                        sections.push(candidate);
                        continue;
                    }
                }
                let _ = group_index;
                sections.push(eg.dc_section.clone());
            }

            if let Some(ac_sections) = raced_ac_sections {
                debug_assert_eq!(num_passes, 1);
                debug_assert_eq!(ac_sections.len(), 1 + num_groups);
                sections.extend(ac_sections);
            } else {
                // AC Global (HfGlobal) — sits between DC group sections
                // and AC group sections in the natural-order layout.
                let mut ac_global = BitWriter::with_capacity(4096);
                let active_dq_mask = super::quant::active_slot_mask(ac_strategy);
                if !final_ac_context_maps_per_pass.is_empty() {
                    let pass_map_refs: Vec<Option<(&[u8], usize)>> = final_ac_context_maps_per_pass
                        .iter()
                        .map(|m| m.as_ref().map(|(bytes, bits)| (bytes.as_slice(), *bits)))
                        .collect();
                    self.write_ac_global_with_pass_maps(
                        num_groups,
                        &ac_built_codes,
                        used_orders,
                        coeff_order_tokens.as_deref(),
                        &ac_lz77_params_per_pass,
                        &mut ac_global,
                        tuning_hfglobal_parity,
                        params.custom_dequant.as_deref(),
                        active_dq_mask,
                        &pass_map_refs,
                    )?;
                } else {
                    self.write_ac_global_with_tuning(
                        num_groups,
                        &ac_built_codes,
                        used_orders,
                        coeff_order_tokens.as_deref(),
                        &ac_lz77_params_per_pass,
                        &mut ac_global,
                        tuning_hfglobal_parity,
                        params.custom_dequant.as_deref(),
                        active_dq_mask,
                        final_ac_context_map
                            .as_ref()
                            .map(|(bytes, bits)| (bytes.as_slice(), *bits)),
                    )?;
                }
                ac_global.zero_pad_to_byte();
                sections.push(ac_global.finish());

                // AC groups: Section order is pass-major, group-minor.
                // Section index = 2 + num_dc_groups + pass * num_groups + group.
                //
                // The per-DC-group emit produced HF sections in
                // (dc_group_idx, pass, local_hf_idx) order; here we
                // transpose to (pass, global_hf_group_idx) by indexing
                // into the per-DC-group HF window.
                //
                // Per-DC-group HF mapping mirrors `encode_dc_group`'s loop:
                //   hf_per_dc = 8 (DC_GROUP_DIM_IN_BLOCKS / GROUP_DIM_IN_BLOCKS)
                //   hf_x_start = (dc_idx % xsize_dc_groups) * hf_per_dc
                //   hf_y_start = (dc_idx / xsize_dc_groups) * hf_per_dc
                //   local_idx = (hf_gy - hf_y_start) * dc_hf_w + (hf_gx - hf_x_start)
                // where dc_hf_w = min(hf_per_dc, xsize_groups - hf_x_start).
                let hf_per_dc = DC_GROUP_DIM_IN_BLOCKS / GROUP_DIM_IN_BLOCKS;
                for pass in 0..num_passes {
                    let mut pass_sections: Vec<Vec<u8>> = vec![Vec::new(); num_groups];
                    for (dc_group_idx, eg) in encoded_dc_groups.iter().enumerate() {
                        let dc_gx = dc_group_idx % xsize_dc_groups;
                        let dc_gy = dc_group_idx / xsize_dc_groups;
                        let hf_x_start = dc_gx * hf_per_dc;
                        let hf_y_start = dc_gy * hf_per_dc;
                        let hf_x_end = (hf_x_start + hf_per_dc).min(xsize_groups);
                        let hf_y_end = (hf_y_start + hf_per_dc).min(ysize_groups);
                        let dc_hf_w = hf_x_end - hf_x_start;
                        let pass_sections_for_dc = &eg.ac_sections_per_pass[pass];
                        for hf_gy in hf_y_start..hf_y_end {
                            for hf_gx in hf_x_start..hf_x_end {
                                let local_idx =
                                    (hf_gy - hf_y_start) * dc_hf_w + (hf_gx - hf_x_start);
                                let global_idx = hf_gy * xsize_groups + hf_gx;
                                pass_sections[global_idx] = pass_sections_for_dc[local_idx].clone();
                            }
                        }
                    }
                    sections.extend(pass_sections);
                }
            }

            let section_sizes: Vec<usize> = sections.iter().map(|s| s.len()).collect();

            #[cfg(feature = "debug-tokens")]
            {
                eprintln!(
                    "[SECTIONS] num_sections={}, num_passes={}, num_groups={}, num_dc_groups={}",
                    section_sizes.len(),
                    num_passes,
                    num_groups,
                    num_dc_groups
                );
                for (i, sz) in section_sizes.iter().enumerate() {
                    let label = if i == 0 {
                        "LfGlobal"
                    } else if i <= num_dc_groups {
                        "LfGroup"
                    } else if i == num_dc_groups + 1 {
                        "HfGlobal"
                    } else {
                        "HfGroup"
                    };
                    let pass_group = if i > num_dc_groups + 1 {
                        let idx = i - num_dc_groups - 2;
                        let pass = idx / num_groups;
                        let group = idx % num_groups;
                        format!(" (pass={}, group={})", pass, group)
                    } else {
                        String::new()
                    };
                    eprintln!("  section[{}]: {} = {} bytes{}", i, label, sz, pass_group);
                }
            }

            // W44-200 dump emission (multi-group path).
            // Aggregates per-section bytes by kind: LfGlobal, LfGroup (sum),
            // HfGlobal, per-AC-group sizes. The TOC parser in the example
            // reads the same data from the encoded bitstream, but having
            // the dump enables per-AC-group spatial analysis and verifies
            // parity with the TOC-side numbers.
            if let Some(path) = w44_200_dump_path.as_ref() {
                let new_file = !std::path::Path::new(path).exists();
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    use std::io::Write as _;
                    if new_file {
                        let _ = writeln!(
                            f,
                            "label\tpath\tnum_groups\tnum_dc_groups\tnum_passes\t\
                             frame_header_bits\tlf_global_bytes\tlf_groups_sum_bytes\t\
                             hf_global_bytes\tac_groups_sum_bytes\tac_groups_per_section_bytes"
                        );
                    }
                    let lf_global_bytes = section_sizes.first().copied().unwrap_or(0);
                    let lf_groups_sum: usize =
                        section_sizes.iter().skip(1).take(num_dc_groups).sum();
                    let hf_global_bytes =
                        section_sizes.get(1 + num_dc_groups).copied().unwrap_or(0);
                    let ac_section_start = 2 + num_dc_groups;
                    let ac_sizes: Vec<usize> = section_sizes
                        .iter()
                        .skip(ac_section_start)
                        .copied()
                        .collect();
                    let ac_sum: usize = ac_sizes.iter().sum();
                    let ac_per_section_str = ac_sizes
                        .iter()
                        .map(|s| s.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    let _ = writeln!(
                        f,
                        "{label}\tmulti_group\t{ng}\t{ndg}\t{np}\t{fh}\t{lfg}\t{lfgs}\t{hfg}\t{acg}\t{acp}",
                        label = w44_200_label,
                        ng = num_groups,
                        ndg = num_dc_groups,
                        np = num_passes,
                        fh = w44_200_frame_header_end_bits - w44_200_frame_header_start_bits,
                        lfg = lf_global_bytes,
                        lfgs = lf_groups_sum,
                        hfg = hf_global_bytes,
                        acg = ac_sum,
                        acp = ac_per_section_str,
                    );
                }
            }

            // Saliency-first (Tier 1) or center-first TOC group reordering
            // across ALL passes (`1..=num_passes`). Preserves `LfGlobal` at 0
            // and `HfGlobal` at `1 + num_dc_groups` (ahead of all `HfGroups`).
            let toc_orders: Option<(Option<&[u32]>, Vec<u32>)> = if let Some((dc_ord, ac_ord)) =
                self.salience_prog_plan.as_ref().and_then(|plan| {
                    plan.ac_group_order
                        .as_ref()
                        .filter(|ac| ac.len() == num_groups)
                        .map(|ac| {
                            let dc = plan
                                .dc_group_order
                                .as_deref()
                                .filter(|d| d.len() == num_dc_groups);
                            (dc, ac.clone())
                        })
                }) {
                Some((dc_ord, ac_ord))
            } else if self.center_first && num_groups > 1 {
                use crate::vardct::coeff_order::compute_center_first_ac_permutation;
                let cx = self
                    .center_x
                    .map(|x| x.min(width.saturating_sub(1) as u32))
                    .unwrap_or((width as u32) / 2);
                let cy = self
                    .center_y
                    .map(|y| y.min(height.saturating_sub(1) as u32))
                    .unwrap_or((height as u32) / 2);
                Some((
                    None,
                    compute_center_first_ac_permutation(xsize_groups, ysize_groups, cx, cy),
                ))
            } else {
                None
            };

            let permutation = toc_orders.and_then(|(dc_ord, ac_ord)| {
                let perm = crate::vardct::coeff_order::build_multi_pass_toc_permutation(
                    num_dc_groups,
                    num_groups,
                    num_passes,
                    dc_ord,
                    &ac_ord,
                );
                perm.iter()
                    .enumerate()
                    .any(|(i, &p)| p as usize != i)
                    .then_some(perm)
            });

            if let Some(permutation) = permutation {
                use crate::vardct::frame::write_toc_with_permutation;
                let total = permutation.len();
                let mut new_sections: Vec<Vec<u8>> = (0..total).map(|_| Vec::new()).collect();
                for (logical_idx, section_data) in sections.into_iter().enumerate() {
                    let on_disk = permutation[logical_idx] as usize;
                    new_sections[on_disk] = section_data;
                }
                let permuted_sizes: Vec<usize> = new_sections.iter().map(|s| s.len()).collect();
                write_toc_with_permutation(&permuted_sizes, &permutation, self.use_ans, writer)?;
                for section in new_sections {
                    writer.append_bytes(&section)?;
                }
            } else {
                write_toc(&section_sizes, writer)?;
                for section in sections {
                    writer.append_bytes(&section)?;
                }
            }
        }

        let _ms_pass2 = _t_pass2.elapsed().as_secs_f64() * 1000.0;
        if _phase_dbg {
            eprintln!(
                "encode_two_pass: tok_dc={_t_tok_dc:.1} co={_ms_co:.1} bcm={_ms_bcm:.1} ac_tok={_ms_ac_tok:.1} lz77={_ms_lz77:.1} build_codes={_ms_codes:.1} pass2_write={_ms_pass2:.1}",
            );
        }
        if let Some(dc) = written_dc {
            dc.weights = dc_quant_custom;
            #[cfg(all(
                feature = "std",
                feature = "ssim2-loop",
                feature = "__internal_recon_hook"
            ))]
            if dc.levels.is_none() {
                dc.levels = seeded_dc;
            }
        }
        Ok(())
    }

    /// Shared preparation for the exact path's fixed/learned DC trees.
    /// Unsupported cases retain the private extras writer as a fallback
    /// within the exact path; normal strategies always use that writer.
    fn prepare_global_stream(
        &self,
        extras: &[super::extras::VardctExtra<'_>],
        image_width: usize,
        image_height: usize,
        num_dc_groups: usize,
        num_groups: usize,
    ) -> Result<Option<PreparedGlobalStream>> {
        if !self.extras_global_stream_eligible(extras, image_width, image_height, num_dc_groups) {
            return Ok(None);
        }
        let (image, transforms) = Self::build_global_stream_image(
            extras,
            image_width,
            image_height,
            self.effort,
            self.budget.as_ref(),
        )?;
        let options = crate::modular::ma_libjxl::global_stream_options(
            10 - self.effort as i32,
            self.vardct_num_streams(num_dc_groups, num_groups),
            GROUP_DIM,
        );
        Ok(Some(PreparedGlobalStream {
            image,
            transforms,
            options,
        }))
    }

    /// Current exact-path preparation coverage: effort >= 4, one DC group,
    /// and nonempty extras whose coded dimensions fit GROUP_DIM. Effort <= 3,
    /// multiple DC groups and oversized extras retain the private writer.
    ///
    /// The AC-metadata gate is a dependency: it selects the merged exact
    /// tree at e8+. Removing it would change custom gate combinations.
    ///
    /// At e8+, ChannelCompact candidates also pass libjxl's EstimateCost
    /// comparison. Both TOC layouts consume the prepared stream.
    fn extras_global_stream_eligible(
        &self,
        extras: &[super::extras::VardctExtra<'_>],
        image_width: usize,
        image_height: usize,
        num_dc_groups: usize,
    ) -> bool {
        self.profile.extras_global_stream_libjxl
            && self.profile.ac_meta_libjxl_tree
            && self.effort >= 4
            && num_dc_groups == 1
            && !extras.is_empty()
            && extras.iter().all(|ec| {
                ec.channel_width(image_width) <= GROUP_DIM
                    && (image_height >> ec.info.dim_shift) <= GROUP_DIM
            })
    }

    /// `ModularStreamId::Num(frame_dim, passes)` for this frame —
    /// `1 + 3·ndg + NUM_QUANT_TABLES + num_groups·passes`
    /// (dec_modular.h).
    fn vardct_num_streams(&self, num_dc_groups: usize, num_groups: usize) -> usize {
        let num_passes_l = self.resolved_pass_config().num_passes as usize;
        1 + 3 * num_dc_groups
            + crate::modular::ma_libjxl::NUM_QUANT_TABLES
            + num_groups * num_passes_l
    }

    /// Tokenize the Global stream image against a property tree —
    /// default WP params, no offset/budget-WP (libjxl tokenizes
    /// stream 0 with `GroupHeader`'s default WP state,
    /// `enc_modular.cc:1337-1385`).
    fn tokenize_global_stream(
        &self,
        image: &crate::modular::channel::ModularImage,
        tree: &crate::modular::tree::Tree,
    ) -> Result<Vec<Token>> {
        crate::modular::tree_learn::collect_residuals_with_tree_offset_with_budget_wp(
            image,
            tree,
            0,
            0,
            &crate::modular::predictor::WeightedPredictorParams::default(),
            self.budget.as_ref(),
            crate::modular::tree_learn::WpCacheMode::Off,
            None,
        )
    }

    /// Build the Global modular stream image for a single-group VarDCT
    /// frame's extra channels — the libjxl `ModularFrameEncoder::Init`
    /// global path (`enc_modular.cc:740-895`) reduced to what a VarDCT
    /// extras-only Global stream can contain: `do_color == false` and
    /// `cparams_.ec_distance` is `0` for every extra channel
    /// (`cjxl_main.cc` never sets it), so extras are coded losslessly
    /// (`modular_lossy == false`), which means:
    ///   - no lossy quantization and no `responsive` squeeze, and
    ///   - `ch.total_maxval <= max_nb_colors` in `try_palettes`
    ///     (`enc_modular.cc:401-406`) reduces `maybe_do_transform` to
    ///     the ChannelCompact gate `min(nb_pixels/16, 95% of range)
    ///     >= distinct_count` with `channel_colors_percent = 95`;
    ///   - effort >= 8 additionally reverts candidates whose whole-image
    ///     EstimateCost exceeds the original image's cost.
    ///
    /// Each successful transform sorts the channel's distinct values
    /// into a meta channel (w = `nb_colors`, h = 1, `hshift = vshift =
    /// -1`) inserted at the front of the channel list and replaces the
    /// original channel with 0-based palette indices
    /// (`enc_palette.cc:240-278`). Meta channels accumulate in reverse
    /// insertion order (`channel.insert(begin())` per success), so the
    /// last-transformed channel's meta channel sits at index 0.
    ///
    /// Returns the post-transform [`crate::modular::channel::ModularImage`]
    /// plus transform descriptors in apply order. Each `begin_c` names
    /// the channel at that transform's application, before later palettes
    /// prepend more meta channels.
    fn build_global_stream_image(
        extras: &[super::extras::VardctExtra<'_>],
        image_width: usize,
        image_height: usize,
        effort: u8,
        budget: Option<&alloc::sync::Arc<crate::budget::MemoryBudget>>,
    ) -> Result<(
        crate::modular::channel::ModularImage,
        alloc::vec::Vec<GlobalStreamTransform>,
    )> {
        use crate::modular::channel::{Channel, ModularImage};

        // Materialize each extra as an i32 channel at its own
        // resolution (`InitStreamInfo` per-channel dimensions).
        let mut channels: Vec<Channel> = Vec::with_capacity(extras.len());
        let mut bit_depth = 0u32;
        for ec in extras {
            let w = ec.channel_width(image_width);
            let h = image_height >> ec.info.dim_shift;
            let mut data = crate::budget::vec_with_capacity_fallible(
                budget.is_some_and(|b| b.is_fallible()),
                w * h,
            )?;
            for y in 0..h {
                for x in 0..w {
                    data.push(ec.data.sample(y * w + x));
                }
            }
            channels.push(Channel::from_vec(data, w, h)?);
            bit_depth = bit_depth.max(ec.info.bit_depth.bits_per_sample);
        }

        // `nb_pixels` is channel[0]'s pre-transform area
        // (`enc_modular.cc:423`).
        let nb_pixels = channels
            .first()
            .map(|c| c.width() * c.height())
            .unwrap_or(0);

        // libjxl compares every ChannelCompact candidate with the original
        // whole-image cost, not with the cost after the preceding palette.
        let cost_before =
            (effort >= 8).then(|| crate::modular::ma_libjxl::estimate_global_image_cost(&channels));
        let mut metas: Vec<Channel> = Vec::new();
        let mut transforms: Vec<GlobalStreamTransform> = Vec::new();
        for i in 0..channels.len() {
            let ch = &mut channels[i];
            // ChannelCompact gate (`enc_modular.cc:420-426`): the
            // distinct-count cap is `min(nb_pixels/16, 95% of range)`.
            let (mut mn, mut mx) = (0i32, 0i32);
            let mut have_pixel = false;
            for y in 0..ch.height() {
                for x in 0..ch.width() {
                    let v = ch.get(x, y);
                    if !have_pixel {
                        mn = v;
                        mx = v;
                        have_pixel = true;
                    } else {
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                }
            }
            let range = if have_pixel {
                (mx as i64 - mn as i64 + 1) as usize
            } else {
                0
            };
            // `enc_modular.cc:419-422`: `nb_colors = min(nb_pixels/16,
            // channel_colors_percent/100. * colors)` with
            // `channel_colors_percent = 95.f`; both factors truncate via
            // `static_cast<int>`. `FwdPaletteIteration` rejects
            // `nb_colors < 2` on the lossless single-channel path
            // (`enc_palette.cc:182-184`), so a cap below 2 disables the
            // transform entirely — a constant channel (range 1) never
            // compacts.
            let cap = (nb_pixels / 16).min((0.95 * range as f64) as usize);

            // `FwdPaletteIteration` (`enc_palette.cc:196-237`) collects
            // the distinct values into a `std::set` and bails the moment
            // the count exceeds the cap — so an ordered set with early
            // exit is exactly equivalent.
            let mut colors: Option<Vec<i32>> = None;
            if cap >= 2 {
                let mut set = std::collections::BTreeSet::new();
                let mut over = false;
                'scan: for y in 0..ch.height() {
                    for v in ch.row(y) {
                        set.insert(*v);
                        if set.len() > cap {
                            over = true;
                            break 'scan;
                        }
                    }
                }
                if !over {
                    colors = Some(set.into_iter().collect());
                }
            }
            if let Some(pal) = colors {
                // `begin_c` is the transformed channel's index in
                // the channel list at apply time — data index plus
                // the metas already inserted in front
                // (`enc_modular.cc:414`).
                let begin_c = i + metas.len();
                // Indices via `inv_color_lookup` are already sorted.
                // Replace owned samples in place; the palette also lets
                // us restore the original values if EstimateCost rejects it.
                for v in ch.data_mut() {
                    *v = pal.partition_point(|&p| p < *v) as i32;
                }
                let nb_colors = pal.len();
                // Meta channel inserted at position 0
                // (`enc_palette.cc:240-241`). libjxl marks metas
                // with `hshift = vshift = -1`; the u32::MAX sentinel
                // replicates both downstream behaviours it feeds —
                // `PrecomputeReferences` never matches a meta to a
                // real channel, and `CollectPixelSamples` exempts
                // `i < nb_meta_channels` from the `max_chan_size`
                // early break.
                let mut meta = Channel::from_vec(pal, nb_colors, 1)?;
                meta.hshift = u32::MAX;
                meta.vshift = u32::MAX;
                if let Some(cost_before) = cost_before {
                    let cost_after = crate::modular::ma_libjxl::estimate_global_image_cost(
                        core::iter::once(&meta)
                            .chain(metas.iter().rev())
                            .chain(channels.iter()),
                    );
                    if cost_after > cost_before {
                        for v in channels[i].data_mut() {
                            *v = meta.get(*v as usize, 0);
                        }
                        continue;
                    }
                }
                metas.push(meta);
                transforms.push(GlobalStreamTransform { begin_c, nb_colors });
            }
        }

        // Meta channels sit at the front in reverse insertion order.
        metas.reverse();
        let mut all = metas;
        all.extend(channels);

        Ok((
            ModularImage {
                channels: all,
                bit_depth: bit_depth.max(1),
                is_grayscale: true,
                has_alpha: false,
            },
            transforms,
        ))
    }

    /// Write the single-group extras sub-bitstream into the DC global
    /// section. Applies the lossy alpha integer pixel quantizer `q`
    /// when `q > 1`; `q == 1` preserves the lossless path bit-for-bit.
    /// Currently only used for single-extra (alpha) lossy encoding;
    /// callers must enforce that constraint upstream.
    fn write_modular_extras_global_with_quant(
        extras: &[super::extras::VardctExtra<'_>],
        width: usize,
        height: usize,
        quantizers: &[u32],
        writer: &mut BitWriter,
    ) -> Result<()> {
        Self::write_modular_extras_subbitstream(
            extras, width, height, 0, 0, width, height, quantizers, writer,
        )
    }

    /// Write an empty modular global sub-bitstream for multi-group VarDCT frames with alpha.
    ///
    /// For multi-group images (>256×256), the alpha channel is NOT meta_or_small,
    /// so no alpha data belongs in the global section. The decoder reads the GroupHeader
    /// during `FullModularImage::read()`, then calls `decode_modular_subbitstream` with
    /// an empty buffer list (alpha assigned to HfGroups), which returns immediately.
    /// Only the GroupHeader is needed.
    fn write_modular_empty_global(writer: &mut BitWriter) -> Result<()> {
        // GroupHeader: use_global_tree=1, wp_params default=1, nb_transforms=0
        // Then 32-bit ANS initial state (no data follows)
        writer.write(1, 1)?; // use_global_tree = true
        writer.write(1, 1)?; // wp_params all_default = true
        writer.write(2, 0)?; // nb_transforms = 0
        // Initial ANS state: ANS_SIGNATURE << 16 = 0x130000
        writer.write(32, 0x130000)?;
        Ok(())
    }

    /// Write a modular sub-bitstream for N extra channels covering one
    /// rectangular region (used by both the global and per-HF-group paths).
    ///
    /// Format: GroupHeader → local tree → LZ77 header → entropy code →
    /// channel-0 residuals → channel-1 residuals → …
    ///
    /// Uses gradient prediction (predictor 5) with LZ77 RLE for
    /// efficient encoding of mostly-uniform extras (e.g. fully opaque
    /// alpha on a screenshot, or a flat-region depth map). All
    /// channels share one entropy code; the decoder pulls each
    /// channel's `channel_width × channel_height` tokens in the order
    /// the channels appear here.
    ///
    /// Channels must currently have `dim_shift == 0` — otherwise the
    /// per-channel region offsets and dimensions diverge from the
    /// VarDCT group grid and this writer would need to be plumbed with
    /// per-channel coords. `dim_shift > 0` for VarDCT extras is
    /// guarded upstream with an `Unsupported` error until we wire it.
    #[allow(clippy::too_many_arguments)]
    fn write_modular_extras_subbitstream(
        extras: &[super::extras::VardctExtra<'_>],
        image_width: usize,
        image_height: usize,
        x0: usize,
        y0: usize,
        region_width: usize,
        region_height: usize,
        quantizers: &[u32],
        writer: &mut BitWriter,
    ) -> Result<()> {
        use crate::modular::encode::{
            K_LZ77_MIN_LENGTH, K_LZ77_MIN_SYMBOL, Token, build_sparse_histogram,
            decompose_multiplier_pub, encode_hybrid_uint_000, encode_hybrid_uint_lz77_length,
            write_channel_split_tree_tokens, write_gradient_tree_tokens,
            write_gradient_tree_tokens_lossy, write_hybrid_data_histogram, write_num_transforms,
            write_palette_transform, write_sparse_lz77_histogram,
            write_tree_histogram_for_channel_split_lossy, write_tree_histogram_for_gradient,
            write_tree_histogram_for_gradient_lossy,
        };
        use crate::modular::predictor::pack_signed;

        debug_assert!(
            quantizers.is_empty() || quantizers.len() == extras.len(),
            "extras quantizers slice length must equal extras count when non-empty"
        );

        // Per-channel resolved quantizer (treat empty/short slice as
        // all-lossless so an internal caller can't accidentally enable
        // lossy on a channel that didn't opt in).
        let resolved_q = |ch: usize| -> u32 { quantizers.get(ch).copied().unwrap_or(1).max(1) };

        // ChannelCompact for extras — single-channel kPalette transform
        // (libjxl `enc_modular.cc:413-426`, `FwdPaletteIteration` in
        // `modular/transform/enc_palette.cc:177`). Detect channels that
        // contain a single constant value and emit a `kPalette` with
        // `num_c=1, nb_colors=1, predictor=Zero` so the original value
        // survives lossy alpha quantization. Without ChannelCompact,
        // `alpha_distance=5.0` produces `q=7` and snaps a constant
        // `255` alpha to `252` (W13-4 audit gap, `red_night_opaque`
        // case). With ChannelCompact, the meta-palette holds `255`
        // untouched (meta channel, `q=1` leaf) and the index channel is
        // all zeros (the lossy `q` applies to index, but snap(0,q)=0 so
        // the index survives).
        //
        // Limited to the `nb_colors=1` case for now: at `nb_colors>=2`
        // and `q>1` the index channel would carry non-zero indices that
        // round to 0 under lossy quantization, conflating distinct
        // palette entries. The `nb_colors>=2` lossless case is also
        // covered by the existing lossless-modular-path ChannelCompact
        // in `modular/section.rs` for the main color image; the extras
        // sub-bitstream stays narrow on the lossy parity win.
        let constant_values: alloc::vec::Vec<Option<i32>> = extras
            .iter()
            .map(|ec| ec.detect_constant_value(image_width, x0, y0, region_width, region_height))
            .collect();
        // Per-extra: does this extras index get a kPalette transform?
        // We only gate on `is_some(constant_value)` AND the resolved
        // quantizer being >1 — at q=1 the lossless path already
        // preserves the value exactly, so spending bits on a transform
        // descriptor is a regression on the hash-locked lossless cases.
        let extras_compact: alloc::vec::Vec<bool> = (0..extras.len())
            .map(|i| constant_values[i].is_some() && resolved_q(i) > 1)
            .collect();
        let any_compact = extras_compact.iter().any(|&b| b);

        // Build the post-transform "coded channel" plan. Each entry is
        // either a palette meta channel (1×1, q=1) or an "original
        // channel that may have been replaced by an index" (full size,
        // q=original-or-1-if-compacted-zero-index). We use the
        // channel-split tree (one leaf per coded channel) so meta
        // channels get a `q=1` leaf while index/passthrough channels
        // get their per-extras quantizer.
        //
        // libjxl `FwdPalette` inserts each new meta channel at the
        // front (`enc_palette.cc:241`). For multiple extras compacts
        // we'd need to interleave per-transform insert ordering, but
        // today only the single-alpha case fires this path so the
        // ordering simplifies: at most one meta channel, then the
        // possibly-reordered original extras.
        #[derive(Clone, Copy)]
        enum CodedChan {
            /// Palette meta channel for extras index `ec_idx`.
            /// Contains a single constant value (`nb_colors=1`).
            Meta { ec_idx: usize },
            /// Original or index channel for extras index `ec_idx`.
            /// If `is_index`, the channel was compacted and is now an
            /// all-zeros index (W×H over the region).
            Data { ec_idx: usize, is_index: bool },
        }
        let mut coded_chans: alloc::vec::Vec<CodedChan> = alloc::vec::Vec::new();
        let mut num_meta = 0usize;
        for (ec_idx, &compact) in extras_compact.iter().enumerate() {
            if compact {
                coded_chans.push(CodedChan::Meta { ec_idx });
                num_meta += 1;
            }
        }
        for (ec_idx, &compact) in extras_compact.iter().enumerate() {
            coded_chans.push(CodedChan::Data {
                ec_idx,
                is_index: compact,
            });
        }

        // GroupHeader: use_global_tree=0, wp default. Number of
        // transforms equals the count of compacted extras (each is its
        // own num_c=1 kPalette).
        writer.write(1, 0)?; // use_global_tree = false
        writer.write(1, 1)?; // wp_params all_default = true
        write_num_transforms(writer, num_meta as u32)?;
        if any_compact {
            // Emit one kPalette descriptor per compacted extra. begin_c
            // is the post-prior-inserts channel position: the first
            // applied transform sees the original layout (all extras at
            // positions 0..N). Each subsequent transform sees one
            // additional meta-channel inserted at the front, so its
            // `begin_c` shifts.
            //
            // Iterate in reverse insertion order so the *first* applied
            // transform targets the *last* compact extras index, which
            // is what mirrors libjxl: each successful FwdPalette inserts
            // its meta channel at index 0, pushing existing channels
            // (including prior meta channels) up by one. Re-applying
            // the same insertion order on encode means we write
            // descriptors in apply-order and let the decoder MetaPalette
            // pipeline reinsert in the same order.
            let mut prior_inserts = 0usize;
            for (ec_idx, &compact) in extras_compact.iter().enumerate() {
                if compact {
                    // Original position of this extra in the input
                    // channel list (extras are 0-indexed). The decoder
                    // sees prior inserts before this one, so the
                    // effective begin_c at the moment this descriptor
                    // applies is `ec_idx + prior_inserts`.
                    let begin_c = ec_idx + prior_inserts;
                    write_palette_transform(
                        writer, begin_c, /* num_c */ 1, /* nb_colors */ 1,
                        /* nb_deltas */ 0, /* predictor */ 0,
                    )?;
                    prior_inserts += 1;
                }
            }
        }

        let any_lossy = (0..coded_chans.len()).any(|i| {
            let q = match coded_chans[i] {
                CodedChan::Meta { .. } => 1,
                CodedChan::Data { ec_idx, .. } => resolved_q(ec_idx),
            };
            q > 1
        });

        // Local tree shape depends on the (set of) per-coded-channel
        // multipliers:
        //
        // - All coded channels lossless (`all q == 1`): single-leaf
        //   Gradient tree (byte-identical to the pre-pipeline lossless
        //   path).
        // - Exactly one coded channel with `q > 1` AND no
        //   ChannelCompact metas: single-leaf Gradient tree carrying
        //   that multiplier (byte-identical to the W6-3 single-extra
        //   lossy alpha path).
        // - Otherwise (mixed quantizers OR meta channels present):
        //   multi-leaf tree splitting on property 0 (channel index in
        //   coded order) so each coded channel gets its own multiplier.
        //   Mirrors libjxl's per-channel `quants_[ch_id]`
        //   (`enc_modular.cc:1027`) on a decoder-side decision tree.
        let use_channel_split = (any_lossy && coded_chans.len() > 1) || num_meta > 0;
        // Per-coded-channel multiplier vector used by both the tree
        // writer and the residual loop. Length 0 when there are no
        // coded channels.
        let per_coded_q: alloc::vec::Vec<u32> = coded_chans
            .iter()
            .map(|c| match c {
                CodedChan::Meta { .. } => 1, // Meta channels never quantized
                CodedChan::Data { ec_idx, .. } => resolved_q(*ec_idx),
            })
            .collect();
        if use_channel_split {
            let (d, c) = write_tree_histogram_for_channel_split_lossy(writer, &per_coded_q)?;
            write_channel_split_tree_tokens(writer, &d, &c, &per_coded_q)?;
        } else if !any_lossy {
            let (d, c) = write_tree_histogram_for_gradient(writer)?;
            write_gradient_tree_tokens(writer, &d, &c)?;
        } else {
            // Exactly one channel is lossy. Find it and use its
            // multiplier on the (single-leaf) tree.
            let lossy_ch = (0..coded_chans.len())
                .find(|&i| per_coded_q[i] > 1)
                .unwrap_or(0);
            let q_single = per_coded_q[lossy_ch];
            let (mul_log, mul_bits) = decompose_multiplier_pub(q_single);
            let (d, c) = write_tree_histogram_for_gradient_lossy(writer, mul_log, mul_bits)?;
            write_gradient_tree_tokens_lossy(writer, &d, &c, mul_log, mul_bits)?;
        }

        // Collect residuals with LZ77 RLE detection.
        //
        // All channels share one token stream and one entropy code;
        // the decoder pulls each channel's tokens in sequence.
        let mut tokens = Vec::new();
        let mut current_run = 0usize;
        let mut num_decoded = 0usize;
        let mut last_value = u32::MAX; // impossible initial value prevents LZ77 from first pixel

        for (coded_idx, coded) in coded_chans.iter().enumerate() {
            // dim_shift > 0 in lossy is guarded upstream — assert here
            // so a future caller can't silently produce a wrong bitstream.
            // Meta channels are 1×1 and don't carry dim_shift.
            let (ec_idx, is_meta) = match *coded {
                CodedChan::Meta { ec_idx } => (ec_idx, true),
                CodedChan::Data { ec_idx, .. } => (ec_idx, false),
            };
            let ec = &extras[ec_idx];
            if !is_meta {
                debug_assert_eq!(
                    ec.info.dim_shift, 0,
                    "write_modular_extras_subbitstream: dim_shift > 0 not supported yet"
                );
            }
            let _ = image_height; // reserved for dim_shift > 0 plumbing

            let ch_w = ec.channel_width(image_width);
            let ch_x0 = x0 >> ec.info.dim_shift;
            let ch_y0 = y0 >> ec.info.dim_shift;
            let ch_rw = region_width >> ec.info.dim_shift;
            let ch_rh = region_height >> ec.info.dim_shift;

            // Per-coded-channel dimensions. Meta channels are 1×1
            // (single constant value); data channels are the full
            // region.
            let (rw, rh) = if is_meta {
                (1usize, 1usize)
            } else {
                (ch_rw, ch_rh)
            };
            if rw == 0 || rh == 0 {
                continue;
            }

            // Flush any pending run from the *previous* channel before
            // resetting prediction state. Without this the run gets
            // re-attributed to the next channel as Raw(u32::MAX)
            // tokens, which the decoder can't parse.
            if current_run > 0 {
                if current_run > K_LZ77_MIN_LENGTH {
                    tokens.push(Token::Lz77Run(current_run));
                    num_decoded += current_run;
                } else {
                    for _ in 0..current_run {
                        tokens.push(Token::Raw(last_value));
                        num_decoded += 1;
                    }
                }
                current_run = 0;
            }

            // Each channel starts a fresh prediction context: gradient
            // prediction references neighbours within the same
            // channel, never across channels. Reset the LZ77 anchor so
            // a uniform end-of-prev-channel doesn't run into the next.
            last_value = u32::MAX;

            // Per-coded-channel pixel quantizer. The decoder picks this
            // multiplier via the channel-split tree (when present) or
            // via the single-leaf lossy / lossless tree. Lossless
            // (`q_ch == 1`) leaves the scratch buffer empty and falls
            // back to direct sample reads. Meta channels are ALWAYS
            // `q==1` — they encode the original palette values
            // unquantized so ChannelCompact preserves them across
            // lossy alpha encoding.
            let q_ch = per_coded_q[coded_idx];
            let qi = q_ch as i32;
            let half = qi / 2;

            // `read(ry, rx)` returns the value at position (rx, ry)
            // within THIS coded channel:
            // - Meta channels: the single palette value (constant).
            // - Compacted data channels: the index (always 0 for
            //   `nb_colors=1`), then quantized through the same
            //   `snap-to-multiple-of-q` rule (snap(0,q)==0).
            // - Pass-through data channels: the original sample,
            //   optionally lossy-snapped.
            let read_raw = |ry: usize, rx: usize| -> i32 {
                if is_meta {
                    // 1×1 meta channel with the constant value.
                    constant_values[ec_idx].expect("Meta coded chan must have constant_value")
                } else if let CodedChan::Data { is_index: true, .. } = coded_chans[coded_idx] {
                    // ChannelCompact replaced the original data with
                    // an all-zeros index channel.
                    0
                } else {
                    ec.data.sample((ch_y0 + ry) * ch_w + (ch_x0 + rx))
                }
            };

            // Pre-snap to multiples of q_ch so the gradient prediction
            // residual is exactly divisible.
            let snap = |s: i32| -> i32 {
                if q_ch <= 1 {
                    s
                } else if s >= 0 {
                    ((s + half) / qi) * qi
                } else {
                    -(((-s) + half) / qi) * qi
                }
            };
            let read = |ry: usize, rx: usize| -> i32 { snap(read_raw(ry, rx)) };

            for y in 0..rh {
                for x in 0..rw {
                    let pixel = read(y, x);

                    let left = if x > 0 {
                        read(y, x - 1)
                    } else if y > 0 {
                        read(y - 1, 0)
                    } else {
                        0
                    };
                    let top = if y > 0 { read(y - 1, x) } else { left };
                    let topleft = if x > 0 && y > 0 {
                        read(y - 1, x - 1)
                    } else {
                        left
                    };

                    // ClampedGradient prediction
                    let grad = left + top - topleft;
                    let prediction = grad.clamp(left.min(top), left.max(top));
                    // For lossy: `pixel` and `prediction` are both
                    // multiples of q_ch, so the residual is exactly
                    // divisible. Divide so the decoder reconstructs
                    // `prediction + val * q_ch == pixel`.
                    let raw_residual = pixel - prediction;
                    let residual = if q_ch == 1 {
                        raw_residual
                    } else {
                        raw_residual / qi
                    };
                    let packed = pack_signed(residual);

                    // LZ77 RLE: copies the last residual value
                    let can_use_lz77 = num_decoded > 0 && packed == last_value;

                    if can_use_lz77 {
                        current_run += 1;
                    } else {
                        // Flush accumulated run
                        if current_run > K_LZ77_MIN_LENGTH {
                            tokens.push(Token::Lz77Run(current_run));
                            num_decoded += current_run;
                        } else {
                            for _ in 0..current_run {
                                tokens.push(Token::Raw(last_value));
                                num_decoded += 1;
                            }
                        }
                        current_run = 0;
                        tokens.push(Token::Raw(packed));
                        num_decoded += 1;
                        last_value = packed;
                    }
                }
            }
        }

        // Flush final run
        if current_run > K_LZ77_MIN_LENGTH {
            tokens.push(Token::Lz77Run(current_run));
        } else {
            for _ in 0..current_run {
                tokens.push(Token::Raw(last_value));
            }
        }

        // Check if we have LZ77 runs
        let num_lz77_runs = tokens
            .iter()
            .filter(|t| matches!(t, Token::Lz77Run(_)))
            .count();

        if num_lz77_runs > 0 {
            // LZ77-enabled path: sparse alphabet with LZ77 symbols
            let sparse_counts = build_sparse_histogram(&tokens);
            let (depths, codes) = write_sparse_lz77_histogram(writer, &sparse_counts)?;

            // Encode tokens
            for token in &tokens {
                match token {
                    Token::Raw(value) => {
                        let (tok, nbits, extra) = encode_hybrid_uint_000(*value);
                        let symbol = tok as usize;
                        if depths[symbol] > 0 {
                            writer.write(depths[symbol] as usize, codes[symbol] as u64)?;
                        }
                        if nbits > 0 {
                            writer.write(nbits as usize, extra as u64)?;
                        }
                    }
                    Token::Lz77Run(count) => {
                        let adjusted = count - K_LZ77_MIN_LENGTH;
                        let (tok, nbits, extra) = encode_hybrid_uint_lz77_length(adjusted as u32);
                        let symbol = K_LZ77_MIN_SYMBOL + tok as usize;
                        if depths[symbol] > 0 {
                            writer.write(depths[symbol] as usize, codes[symbol] as u64)?;
                        }
                        if nbits > 0 {
                            writer.write(nbits as usize, extra as u64)?;
                        }
                        // Distance symbol for distance=1 (RLE):
                        // SPECIAL_DISTANCES[1] = (1, 0) → distance = dist_multiplier*0 + 1 = 1
                        let (dist_tok, dist_nbits, dist_extra) = encode_hybrid_uint_000(1);
                        if depths[dist_tok as usize] > 0 {
                            writer.write(
                                depths[dist_tok as usize] as usize,
                                codes[dist_tok as usize] as u64,
                            )?;
                        }
                        if dist_nbits > 0 {
                            writer.write(dist_nbits as usize, dist_extra as u64)?;
                        }
                    }
                }
            }
        } else {
            // No LZ77 runs: use the simpler non-LZ77 path with HybridUint {4,2,0}
            use crate::entropy_coding::hybrid_uint::HybridUintConfig;
            let hybrid_config = HybridUintConfig {
                split_exponent: 4,
                split: 16,
                msb_in_token: 2,
                lsb_in_token: 0,
            };

            let mut max_token: u32 = 0;
            let mut histogram_data = Vec::with_capacity(tokens.len());
            for token in &tokens {
                if let Token::Raw(value) = token {
                    let (tok, extra_bits, num_extra) = hybrid_config.encode(*value);
                    max_token = max_token.max(tok);
                    histogram_data.push((tok, extra_bits, num_extra));
                }
            }

            let histogram_size = (max_token + 1) as usize;
            let mut histogram = vec![0u32; histogram_size];
            for &(tok, _, _) in &histogram_data {
                histogram[tok as usize] += 1;
            }

            let (depths, codes) = write_hybrid_data_histogram(writer, &histogram, max_token)?;

            for &(token, extra_bits, num_extra) in &histogram_data {
                let depth = depths[token as usize];
                let code = codes[token as usize];
                writer.write(depth as usize, code as u64)?;
                if num_extra > 0 {
                    writer.write(num_extra as usize, extra_bits as u64)?;
                }
            }
        }

        Ok(())
    }

    /// Write a modular HF group sub-bitstream for the extras in
    /// multi-group VarDCT frames.
    ///
    /// Each HF group gets its own independent modular sub-bitstream
    /// with a fresh GroupHeader, local tree, and entropy code. All
    /// extras share the one entropy code; the decoder pulls each
    /// channel's per-group region in turn.
    /// Write one HF-group extras sub-bitstream for a multi-group
    /// VarDCT frame. Threads a per-channel integer pixel quantizer
    /// slice for lossy encoding; an all-`1` slice preserves the
    /// lossless multi-group path bit-for-bit. Length must equal
    /// `extras.len()`.
    #[allow(clippy::too_many_arguments)]
    fn write_modular_extras_group_with_quant(
        extras: &[super::extras::VardctExtra<'_>],
        image_width: usize,
        image_height: usize,
        x0: usize,
        y0: usize,
        region_width: usize,
        region_height: usize,
        quantizers: &[u32],
        writer: &mut BitWriter,
    ) -> Result<()> {
        Self::write_modular_extras_subbitstream(
            extras,
            image_width,
            image_height,
            x0,
            y0,
            region_width,
            region_height,
            quantizers,
            writer,
        )
    }

    /// Write the modular extras sub-bitstream when the alpha extra is
    /// routed through the chunk-2 squeeze pipeline (W14-4 follow-on).
    ///
    /// Thin convenience wrapper around
    /// [`Self::write_modular_extras_alpha_squeezed_section`] for the
    /// single-group case: writes the kSqueeze transform descriptor
    /// inline and passes every sub-channel uncropped.
    ///
    /// Wire layout (mirrors libjxl `enc_modular.cc:937-1027` for the
    /// extras-only ModularImage that VarDCT emits separately from the
    /// XYB color image):
    ///
    /// 1. `GroupHeader { use_global_tree=0, wp_default=1,
    ///    nb_transforms = 1 }` when the squeeze script is nonempty.
    /// 2. One `kSqueeze` descriptor containing the full parameter list via
    ///    [`crate::modular::encode::write_squeeze_transform`] (already
    ///    spec-compliant — same encoder used by the lossless modular
    ///    path).
    /// 3. Local tree dispatching on property 0 (channel index in the
    ///    post-transform coded-channel sequence). The channel-split
    ///    tree gives each post-squeeze sub-channel its own gradient
    ///    leaf with the sub-channel's integer quantizer baked into the
    ///    leaf multiplier. The decoder picks the right `q` per channel
    ///    automatically.
    /// 4. Shared entropy code over the concatenated residuals (LZ77
    ///    RLE detection on consecutive identical residuals — alpha is
    ///    heavily uniform after squeeze, so this typically dominates).
    pub(crate) fn write_modular_extras_alpha_squeezed(
        pipeline: &super::extras::AlphaSqueezePipeline,
        writer: &mut BitWriter,
    ) -> Result<()> {
        // Single-group ⇒ every sub-channel is written here, uncropped.
        let local_indices: alloc::vec::Vec<usize> = (0..pipeline.sub_channels.len()).collect();
        Self::write_modular_extras_alpha_squeezed_section(
            pipeline,
            &local_indices,
            /* declare_squeeze */ true,
            /* crop_region */ None,
            writer,
        )
    }

    /// LfGlobal entry point for the multi-group alpha squeeze.
    ///
    /// Emits the kSqueeze transform descriptor (so the decoder's
    /// `FullModularImage::Decode` learns the post-transform channel
    /// layout before reading any group sections) plus the ordered prefix
    /// of sub-channels that fit fully in LfGlobal (`w ≤ group_dim AND
    /// h ≤ group_dim`), stopping at the first larger band. The tree is sized to the
    /// **global** sub-channel subset; each per-group section
    /// (LfGroup/HfGroup) emits its own GroupHeader + tree dispatching
    /// on the LOCAL channel indices of its own filtered subset, since
    /// `decode_modular_subbitstream` constructs a fresh sub-image per
    /// section (`dec_modular.cc:341-373`).
    pub(crate) fn write_modular_extras_alpha_squeezed_global(
        pipeline: &super::extras::AlphaSqueezePipeline,
        partition: &super::extras::AlphaSqueezePartition,
        writer: &mut BitWriter,
    ) -> Result<()> {
        Self::write_modular_extras_alpha_squeezed_section(
            pipeline,
            &partition.global_indices,
            /* declare_squeeze */ true,
            /* crop_region */ None,
            writer,
        )
    }

    /// Per-LfGroup (DC group) entry point for the multi-group alpha
    /// squeeze. `dc_gx, dc_gy` are this DC group's coordinates;
    /// channel data is cropped via `Channel::extract_grid_cell` with
    /// `DC_GROUP_DIM` so the per-channel grid sizes match the
    /// decoder's `Rect(rect.x0() >> hshift, ..., rect.xsize() >> hshift,
    /// ...)` slicing in `dec_modular.cc:357`.
    ///
    /// Writes no bits when every selected channel's crop is empty, matching
    /// the decoder's empty-sub-image return before modular header parsing.
    pub(crate) fn write_modular_extras_alpha_squeezed_lf_group(
        pipeline: &super::extras::AlphaSqueezePipeline,
        partition: &super::extras::AlphaSqueezePartition,
        dc_gx: usize,
        dc_gy: usize,
        writer: &mut BitWriter,
    ) -> Result<()> {
        let crop = CropRegion {
            grid_x: dc_gx,
            grid_y: dc_gy,
            group_dim: super::common::DC_GROUP_DIM,
        };
        Self::write_modular_extras_alpha_squeezed_section(
            pipeline,
            &partition.lf_group_indices,
            /* declare_squeeze */ false,
            Some(crop),
            writer,
        )
    }

    /// Per-HfGroup entry point for the multi-group alpha squeeze.
    /// `gx, gy` are this HF group's coordinates; channel data is
    /// cropped to `GROUP_DIM` (= 256). `indices` is the ordered subset
    /// selected by this pass's modular shift bracket.
    pub(crate) fn write_modular_extras_alpha_squeezed_hf_group(
        pipeline: &super::extras::AlphaSqueezePipeline,
        indices: &[usize],
        gx: usize,
        gy: usize,
        writer: &mut BitWriter,
    ) -> Result<()> {
        let crop = CropRegion {
            grid_x: gx,
            grid_y: gy,
            group_dim: super::common::GROUP_DIM,
        };
        Self::write_modular_extras_alpha_squeezed_section(
            pipeline,
            indices,
            /* declare_squeeze */ false,
            Some(crop),
            writer,
        )
    }

    /// Shared body for the four chunk-2 / chunk-2.b alpha squeeze
    /// writers (single-group / LfGlobal / LfGroup / HfGroup).
    ///
    /// `local_indices` selects which sub-channels from `pipeline`
    /// participate in this section. Their order here is the order they
    /// appear in the bitstream and the order the decoder assigns local
    /// channel indices to after removing empty crops. The tree's property-0
    /// range and multipliers use only that compacted surviving sequence.
    ///
    /// `declare_squeeze = true` writes `nb_transforms = 1` + the
    /// kSqueeze descriptor. False writes `nb_transforms = 0` — used
    /// by the per-group sections, which inherit the post-transform
    /// channel layout the decoder built from LfGlobal.
    ///
    /// `crop_region = Some(...)` invokes `Channel::extract_grid_cell`
    /// per sub-channel; `None` writes the full sub-channel data
    /// uncropped (single-group + LfGlobal).
    fn write_modular_extras_alpha_squeezed_section(
        pipeline: &super::extras::AlphaSqueezePipeline,
        local_indices: &[usize],
        declare_squeeze: bool,
        crop_region: Option<CropRegion>,
        writer: &mut BitWriter,
    ) -> Result<()> {
        use crate::modular::encode::{
            K_LZ77_MIN_LENGTH, K_LZ77_MIN_SYMBOL, Token, build_sparse_histogram,
            decompose_multiplier_pub, encode_hybrid_uint_000, encode_hybrid_uint_lz77_length,
            write_channel_split_tree_tokens, write_gradient_tree_tokens,
            write_gradient_tree_tokens_lossy, write_hybrid_data_histogram_with_contexts,
            write_num_transforms, write_sparse_lz77_histogram, write_squeeze_transform,
            write_tree_histogram_for_channel_split_lossy, write_tree_histogram_for_gradient,
            write_tree_histogram_for_gradient_lossy,
        };
        use crate::modular::predictor::pack_signed;

        let num_subs = pipeline.sub_channels.len();
        debug_assert!(num_subs >= 1, "alpha squeeze must produce ≥1 sub-channel");

        // DecodeGroup compacts the nonempty cropped bands into a new local
        // image. Build that same ordered subset before assigning property-0
        // indices or tree multipliers; an empty band consumes neither index.
        let mut section_channels = alloc::vec::Vec::with_capacity(local_indices.len());
        let mut per_sub_q = alloc::vec::Vec::with_capacity(local_indices.len());
        for &index in local_indices {
            let sub = &pipeline.sub_channels[index];
            let view = match crop_region {
                None => sub.channel.clone(),
                Some(crop) => {
                    let Some(view) =
                        sub.channel
                            .extract_grid_cell(crop.grid_x, crop.grid_y, crop.group_dim)
                    else {
                        continue;
                    };
                    view
                }
            };
            if view.width() == 0 || view.height() == 0 {
                continue;
            }
            section_channels.push(view);
            per_sub_q.push(sub.q.max(1));
        }
        // A per-group sub-image with no channels has no modular bitstream.
        // LfGlobal still carries the transform/header even without local data.
        if !declare_squeeze && section_channels.is_empty() {
            return Ok(());
        }

        // ── GroupHeader ────────────────────────────────────────────────
        // GroupHeader layout (libjxl/jxl-rs `headers/modular.rs:160-166`):
        //   use_global_tree (1 bit), wp_header (default → 1 bit),
        //   transforms: Vec<Transform> sized via U32(Val(0), Val(1),
        //   BitsOffset(4,2), BitsOffset(8,18)).
        //
        // In the LfGlobal call we emit either zero or one Transform —
        // always a single `kSqueeze` descriptor that itself carries
        // the param list as its `squeezes: Vec<SqueezeParams>` inner
        // field (via `write_squeeze_transform`). Per-group sections
        // (LfGroup/HfGroup) always carry `nb_transforms = 0` because
        // the post-transform channel layout is built once during the
        // LfGlobal `FullModularImage::Decode` (see libjxl
        // `dec_modular.cc:289` + the comment chain through
        // `decode_modular_subbitstream`).
        writer.write(1, 0)?; // use_global_tree
        writer.write(1, 1)?; // wp_params all_default
        let nb_transforms: u32 = if declare_squeeze && !pipeline.squeeze_params.is_empty() {
            1
        } else {
            0
        };
        write_num_transforms(writer, nb_transforms)?;

        // Emit one kSqueeze descriptor carrying the explicit param list.
        // (We do not rely on the decoder's default-squeeze inference —
        // the explicit form keeps us robust against future libjxl
        // default-param drift.)
        if declare_squeeze && !pipeline.squeeze_params.is_empty() {
            write_squeeze_transform(writer, &pipeline.squeeze_params)?;
        }

        // ── Local tree ─────────────────────────────────────────────────
        // - 0 locally coded channels in LfGlobal: retain its metadata,
        //   a single gradient leaf and an entropy header with zero tokens.
        //   Empty per-group images have already returned without any bits.
        // - 1 sub-channel: single-leaf gradient (lossless or lossy).
        // - ≥2 sub-channels: channel-split tree dispatching on prop 0.
        let n = section_channels.len();
        if n <= 1 {
            let q = if n == 1 { per_sub_q[0] } else { 1 };
            if q == 1 {
                let (d, c) = write_tree_histogram_for_gradient(writer)?;
                write_gradient_tree_tokens(writer, &d, &c)?;
            } else {
                let (mul_log, mul_bits) = decompose_multiplier_pub(q);
                let (d, c) = write_tree_histogram_for_gradient_lossy(writer, mul_log, mul_bits)?;
                write_gradient_tree_tokens_lossy(writer, &d, &c, mul_log, mul_bits)?;
            }
        } else {
            // Channel-split tree: one gradient leaf per LOCAL
            // sub-channel index, each carrying its own integer
            // quantizer. The decoder's per-section tree dispatches
            // on the channel index *within that section's sub-image*,
            // which is exactly the compacted 0..section_channels.len().
            let (d, c) = write_tree_histogram_for_channel_split_lossy(writer, &per_sub_q)?;
            write_channel_split_tree_tokens(writer, &d, &c, &per_sub_q)?;
        }

        // ── Residuals (shared entropy code) ────────────────────────────
        // Same loop shape as `write_modular_extras_subbitstream` but
        // per-sub-channel (each with its own (width, height) and `q`).
        // Within a sub-channel: gradient-predict; divide residual by q
        // (sub-channel data is already pre-snapped to multiples of q
        // via QuantizeChannel — see build_alpha_squeeze_pipeline). For
        // per-group sections we crop each sub-channel via
        // `extract_grid_cell` matching the decoder's
        // `Rect(rect.x0() >> hshift, ..., xsize >> hshift, ...)`
        // (`dec_modular.cc:357`).
        let mut tokens: alloc::vec::Vec<Token> = alloc::vec::Vec::new();
        let mut current_run: usize = 0;
        let mut num_decoded: usize = 0;
        let mut last_value: u32 = u32::MAX;

        for (local_idx, ch) in section_channels.iter().enumerate() {
            let w = ch.width();
            let h = ch.height();
            if w == 0 || h == 0 {
                continue;
            }
            let q = per_sub_q[local_idx].max(1);
            let qi = q as i32;

            // Flush any pending run from the previous sub-channel
            // before resetting prediction state (same discipline as
            // the existing extras writer — gradient prediction is
            // per-channel; an LZ77 run can't span a channel boundary).
            if current_run > 0 {
                if current_run > K_LZ77_MIN_LENGTH {
                    tokens.push(Token::Lz77Run(current_run));
                    num_decoded += current_run;
                } else {
                    for _ in 0..current_run {
                        tokens.push(Token::Raw(last_value));
                        num_decoded += 1;
                    }
                }
                current_run = 0;
            }
            last_value = u32::MAX;

            // No `snap()` wrapper here — the sub-channel was already
            // pre-quantized in `build_alpha_squeeze_pipeline`. Read
            // directly. `q == 1` sub-channels are lossless leaves
            // (multipliers of `1`); residual / 1 == residual.
            let read = |y: usize, x: usize| -> i32 { ch.get(x, y) };

            for y in 0..h {
                for x in 0..w {
                    let pixel = read(y, x);
                    let left = if x > 0 {
                        read(y, x - 1)
                    } else if y > 0 {
                        read(y - 1, 0)
                    } else {
                        0
                    };
                    let top = if y > 0 { read(y - 1, x) } else { left };
                    let topleft = if x > 0 && y > 0 {
                        read(y - 1, x - 1)
                    } else {
                        left
                    };
                    let grad = left + top - topleft;
                    let prediction = grad.clamp(left.min(top), left.max(top));
                    let raw_residual = pixel - prediction;
                    let residual = if q == 1 {
                        raw_residual
                    } else {
                        raw_residual / qi
                    };
                    let packed = pack_signed(residual);

                    let can_use_lz77 = num_decoded > 0 && packed == last_value;
                    if can_use_lz77 {
                        current_run += 1;
                    } else {
                        if current_run > K_LZ77_MIN_LENGTH {
                            tokens.push(Token::Lz77Run(current_run));
                            num_decoded += current_run;
                        } else {
                            for _ in 0..current_run {
                                tokens.push(Token::Raw(last_value));
                                num_decoded += 1;
                            }
                        }
                        current_run = 0;
                        tokens.push(Token::Raw(packed));
                        num_decoded += 1;
                        last_value = packed;
                    }
                }
            }
        }

        // Flush final run.
        if current_run > K_LZ77_MIN_LENGTH {
            tokens.push(Token::Lz77Run(current_run));
        } else {
            for _ in 0..current_run {
                tokens.push(Token::Raw(last_value));
            }
        }

        // Encode tokens via shared LZ77 / non-LZ77 entropy code (same
        // discipline as `write_modular_extras_subbitstream`).
        let num_lz77_runs = tokens
            .iter()
            .filter(|t| matches!(t, Token::Lz77Run(_)))
            .count();

        if num_lz77_runs > 0 {
            let sparse_counts = build_sparse_histogram(&tokens);
            let (depths, codes) = write_sparse_lz77_histogram(writer, &sparse_counts)?;
            for token in &tokens {
                match token {
                    Token::Raw(value) => {
                        let (tok, nbits, extra) = encode_hybrid_uint_000(*value);
                        let symbol = tok as usize;
                        if depths[symbol] > 0 {
                            writer.write(depths[symbol] as usize, codes[symbol] as u64)?;
                        }
                        if nbits > 0 {
                            writer.write(nbits as usize, extra as u64)?;
                        }
                    }
                    Token::Lz77Run(count) => {
                        let adjusted = count - K_LZ77_MIN_LENGTH;
                        let (tok, nbits, extra) = encode_hybrid_uint_lz77_length(adjusted as u32);
                        let symbol = K_LZ77_MIN_SYMBOL + tok as usize;
                        if depths[symbol] > 0 {
                            writer.write(depths[symbol] as usize, codes[symbol] as u64)?;
                        }
                        if nbits > 0 {
                            writer.write(nbits as usize, extra as u64)?;
                        }
                        // RLE distance symbol (= 1, matching the
                        // SPECIAL_DISTANCES[1] = (1, 0) entry).
                        let (dist_tok, dist_nbits, dist_extra) = encode_hybrid_uint_000(1);
                        if depths[dist_tok as usize] > 0 {
                            writer.write(
                                depths[dist_tok as usize] as usize,
                                codes[dist_tok as usize] as u64,
                            )?;
                        }
                        if dist_nbits > 0 {
                            writer.write(dist_nbits as usize, dist_extra as u64)?;
                        }
                    }
                }
            }
        } else {
            // Non-LZ77 fallback: HybridUint {4,2,0} (matches the
            // existing extras non-LZ77 path).
            use crate::entropy_coding::hybrid_uint::HybridUintConfig;
            let hybrid_config = HybridUintConfig {
                split_exponent: 4,
                split: 16,
                msb_in_token: 2,
                lsb_in_token: 0,
            };
            let mut max_token: u32 = 0;
            let mut histogram_data: alloc::vec::Vec<(u32, u32, u32)> =
                alloc::vec::Vec::with_capacity(tokens.len());
            for token in &tokens {
                if let Token::Raw(value) = token {
                    let (tok, extra_bits, num_extra) = hybrid_config.encode(*value);
                    max_token = max_token.max(tok);
                    histogram_data.push((tok, extra_bits, num_extra));
                }
            }
            let histogram_size = (max_token + 1) as usize;
            let mut histogram = alloc::vec![0u32; histogram_size];
            for &(tok, _, _) in &histogram_data {
                histogram[tok as usize] += 1;
            }
            let (depths, codes) =
                write_hybrid_data_histogram_with_contexts(writer, &histogram, max_token, n.max(1))?;
            for &(token, extra_bits, num_extra) in &histogram_data {
                let depth = depths[token as usize];
                let code = codes[token as usize];
                writer.write(depth as usize, code as u64)?;
                if num_extra > 0 {
                    writer.write(num_extra as usize, extra_bits as u64)?;
                }
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_dc_group_from_tokens_wp(
        &self,
        dc_group_idx: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        xsize_dc_groups: usize,
        dc_tokens: &[Token],
        ac_metadata_tokens: &[Token],
        ac_strategy: &AcStrategyMap,
        dc_code: &BuiltEntropyCode,
        dc_lz77_params: Option<&crate::entropy_coding::lz77::Lz77Params>,
        dc_wp_params: &crate::modular::predictor::WeightedPredictorParams,
        writer: &mut BitWriter,
    ) -> Result<()> {
        self.write_dc_group_from_tokens_inner(
            dc_group_idx,
            xsize_blocks,
            ysize_blocks,
            xsize_dc_groups,
            dc_tokens,
            ac_metadata_tokens,
            ac_strategy,
            dc_code,
            dc_lz77_params,
            dc_wp_params,
            /* modular_dc_extras */ None,
            None,
            writer,
        )
    }

    /// Internal DC group writer. `modular_dc_extras = Some((pipeline,
    /// partition))` inserts the chunk-2.b LfGroup alpha-squeeze sub-
    /// bitstream between the VarDCT DC tokens and the AC metadata
    /// header — matching the libjxl decoder's read order
    /// (`dec_frame.cc:322-336`):
    ///
    /// 1. `DecodeVarDCTDC` — VarDCT DC entropy code
    /// 2. `DecodeGroup(ModularStreamId::ModularDC, minShift=3,
    ///    maxShift=∞)` — the modular sub-bitstream for LF channels
    /// 3. `DecodeAcMetadata` — AC metadata tokens
    ///
    /// `modular_dc_extras = None` preserves the byte-for-byte
    /// no-extras path used by every existing call site.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_dc_group_from_tokens_inner(
        &self,
        dc_group_idx: usize,
        xsize_blocks: usize,
        ysize_blocks: usize,
        xsize_dc_groups: usize,
        dc_tokens: &[Token],
        ac_metadata_tokens: &[Token],
        ac_strategy: &AcStrategyMap,
        dc_code: &BuiltEntropyCode,
        dc_lz77_params: Option<&crate::entropy_coding::lz77::Lz77Params>,
        dc_wp_params: &crate::modular::predictor::WeightedPredictorParams,
        modular_dc_extras: Option<(
            &super::extras::AlphaSqueezePipeline,
            &super::extras::AlphaSqueezePartition,
        )>,
        local_dc: Option<&BitWriter>,
        writer: &mut BitWriter,
    ) -> Result<()> {
        let dc_gx = dc_group_idx % xsize_dc_groups;
        let dc_gy = dc_group_idx / xsize_dc_groups;
        let start_bx = dc_gx * DC_GROUP_DIM_IN_BLOCKS;
        let start_by = dc_gy * DC_GROUP_DIM_IN_BLOCKS;
        let end_bx = (start_bx + DC_GROUP_DIM_IN_BLOCKS).min(xsize_blocks);
        let end_by = (start_by + DC_GROUP_DIM_IN_BLOCKS).min(ysize_blocks);
        let region_xsize = end_bx - start_bx;
        let region_ysize = end_by - start_by;

        // When use_lf_frame (dc_tokens empty), skip the VarDCT DC modular sub-bitstream.
        // The decoder skips decode_vardct_lf() when has_lf_frame() is true.
        if !self.use_lf_frame {
            // DC group header
            // W44-AUDIT-8 Phase 5: see `write_dc_group` for narrative.
            let extra_dc_precision = self.profile.extra_dc_precision as u64;
            writer.write(2, extra_dc_precision)?;
            if let Some(local) = local_dc {
                writer.append_unaligned(local)?;
            } else {
                if dc_wp_params.is_default() {
                    writer.write(4, 3)?; // use global tree, default wp, no transforms
                } else {
                    writer.write(1, 1)?; // use_global_tree = true
                    crate::modular::encode_tree::write_wp_header(writer, dc_wp_params)?;
                    writer.write(2, 0)?; // nb_transforms = 0 (u(2) selector 0)
                }

                // Write DC tokens
                #[cfg(feature = "debug-tokens")]
                let _dc_tok_start = writer.bits_written();
                dc_code.write_tokens(dc_tokens, dc_lz77_params, writer)?;
                #[cfg(feature = "debug-tokens")]
                debug_log!(
                    "dc_group {}: dc_tokens={} tokens, {} bits",
                    dc_group_idx,
                    dc_tokens.len(),
                    writer.bits_written() - _dc_tok_start
                );
            }
        }

        // Chunk-2.b: modular DC sub-bitstream (squeeze LfGroup band)
        // sits between the VarDCT DC entropy code and the AC metadata
        // header. Matches libjxl decoder order in
        // `dec_frame.cc:322-336`. Skipped when no chunk-2.b extras
        // partition was passed OR the partition has no LF sub-
        // channels (the no-squeeze path passes None unconditionally).
        if let Some((pipeline, partition)) = modular_dc_extras
            && !partition.lf_group_indices.is_empty()
        {
            Self::write_modular_extras_alpha_squeezed_lf_group(
                pipeline, partition, dc_gx, dc_gy, writer,
            )?;
        }

        // AC metadata sub-header — count first blocks (distinct transforms)
        let num_blocks = region_xsize * region_ysize;
        let mut num_ac_blocks = 0;
        for ry in start_by..end_by {
            for rx in start_bx..end_bx {
                if ac_strategy.is_first(rx, ry) {
                    num_ac_blocks += 1;
                }
            }
        }
        let nb_bits = ceil_log2_nonzero(num_blocks);
        if nb_bits != 0 {
            writer.write(nb_bits as usize, (num_ac_blocks - 1) as u64)?;
        }
        writer.write(4, 3)?; // use global tree, default wp, no transforms

        // Write AC metadata tokens
        #[cfg(feature = "debug-tokens")]
        let _acm_tok_start = writer.bits_written();
        dc_code.write_tokens(ac_metadata_tokens, dc_lz77_params, writer)?;
        #[cfg(feature = "debug-tokens")]
        debug_log!(
            "dc_group {}: ac_meta={} tokens, {} bits",
            dc_group_idx,
            ac_metadata_tokens.len(),
            writer.bits_written() - _acm_tok_start
        );

        Ok(())
    }

    /// Write entropy code (context map + codes/distributions).
    pub(crate) fn write_entropy_code_header(
        &self,
        code: &BuiltEntropyCode,
        writer: &mut BitWriter,
    ) -> Result<()> {
        code.write_header(writer)
    }
}

#[cfg(all(test, feature = "__external_metric"))]
mod photo_ac_uint_tests {
    use super::*;
    use crate::api::EncoderMode;
    use crate::effort::EffortProfile;
    use crate::entropy_coding::encode::{
        AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy,
    };
    use crate::entropy_coding::encode_ans::{verify_ans_roundtrip, verify_ans_roundtrip_parsed};
    use crate::vardct::ac_group::get_coeff_order;
    use crate::vardct::ac_strategy::{RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT16X16, STRATEGY_CODE_LUT};
    use std::ffi::OsStr;

    #[test]
    fn selector_is_exact_and_respects_incumbent_modes() {
        let p = EffortProfile::lossy(8, EncoderMode::Reference);
        let arm = Some(OsStr::new("ac-uint-fast-v1"));
        assert!(photo_ac_uint_trial(&p, 1, false, arm));
        assert!(!photo_ac_uint_trial(&p, 1, false, None));
        assert!(!photo_ac_uint_trial(&p, 1, false, Some(OsStr::new("1"))));
        assert!(!photo_ac_uint_trial(&p, 2, false, arm));
        assert!(!photo_ac_uint_trial(&p, 1, true, arm));
        for edit in [
            (|p: &mut EffortProfile| p.entropy_codes_libjxl_parity = true)
                as fn(&mut EffortProfile),
            |p| p.effort = 7,
            |p| p.effort = 9,
            |p| p.decoding_speed_tier = 1,
            |p| p.optimize_uint_configs_vardct = true,
            |p| p.enhanced_clustering_vardct = true,
        ] {
            let mut other = p.clone();
            edit(&mut other);
            assert!(!photo_ac_uint_trial(&other, 1, false, arm));
        }
    }

    #[test]
    fn scan_preserves_signed_levels_and_omits_all_llf_slots() {
        for (raw, llf) in [(RAW_STRATEGY_DCT8, 1), (RAW_STRATEGY_DCT16X16, 4)] {
            let order = get_coeff_order(STRATEGY_CODE_LUT[raw as usize]);
            let mut quant = vec![0; order.len()];
            for &k in &order[..llf] {
                quant[k as usize] = 777;
            }
            let scan = [1, -1, 0, -16, 16, -1024, 1024];
            for (&q, &k) in scan.iter().zip(&order[llf..]) {
                quant[k as usize] = q;
            }
            let mut tokens = Vec::new();
            collect_ac_coefficients_into(&mut tokens, &quant, raw, 6, 0, 0, 1, None);
            let values: Vec<_> = tokens.iter().map(|t| t.value).collect();
            assert_eq!(values, [6, 2, 1, 0, 31, 32, 2047, 2048]);
            for (&word, &q) in values[1..].iter().zip(&scan) {
                assert_eq!((word >> 1) as i32 ^ -((word & 1) as i32), q);
            }
            let contexts = tokens.iter().map(|t| t.context() as usize).max().unwrap() + 1;
            for optimize in [false, true] {
                let code = build_entropy_code_ans_from_token_groups_with_strategy(
                    &[&tokens],
                    contexts,
                    None,
                    options(optimize),
                );
                verify_ans_roundtrip(&tokens, &code).unwrap();
            }
        }
    }

    fn options(optimize: bool) -> AnsBuildOptions {
        AnsBuildOptions {
            enhanced_clustering: false,
            optimize_uint_configs: optimize,
            total_pixel_hint: None,
            ans_strategy: crate::ANSHistogramStrategy::Precise,
            libjxl_params: false,
        }
    }

    #[test]
    fn nondefault_config_preserves_symbol_extra_bits_and_final_state() {
        // Alternating signed levels straddle a HybridUint exponent boundary.
        // Each repetition makes saving one extra bit observable to the chooser.
        let tokens: Vec<_> = [2047, 2048]
            .into_iter()
            .cycle()
            .take(4096)
            .map(|value| Token::new(0, value))
            .collect();
        for optimize in [false, true] {
            let code = build_entropy_code_ans_from_token_groups_with_strategy(
                &[&tokens],
                1,
                None,
                options(optimize),
            );
            let cfg = code.uint_configs[0];
            assert_eq!(
                (cfg.split_exponent, cfg.msb_in_token, cfg.lsb_in_token) != (4, 2, 0),
                optimize
            );
            verify_ans_roundtrip_parsed(&tokens, &code).unwrap();
        }
    }
}

#[cfg(test)]
mod global_palette_cost_tests {
    use super::*;
    use crate::vardct::extras::{VardctExtra, VardctExtraBuf};

    #[test]
    fn strict_palette_cost_reverts_and_keeps_candidates() {
        let (w, h) = (64, 32);
        let mut reject: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).map(move |x| ((x + y) % 15) as u8))
            .collect();
        reject[w * h - 1] = 255;
        let keep: Vec<u8> = (0..w * h)
            .map(|i| if i & 1 == 0 { 0 } else { 255 })
            .collect();
        let info = ExtraChannelInfo::alpha();
        let extra = |data| VardctExtra {
            info: &info,
            data: VardctExtraBuf::U8(data),
        };
        for effort in [7, 8, 9] {
            let (image, transforms) =
                VarDctEncoder::build_global_stream_image(&[extra(&reject)], w, h, effort, None)
                    .unwrap();
            assert_eq!(transforms.len(), usize::from(effort == 7));
            if effort >= 8 {
                assert_eq!(
                    image.channels[0].data(),
                    reject.iter().map(|&v| i32::from(v)).collect::<Vec<_>>()
                );
            }
            let (image, transforms) =
                VarDctEncoder::build_global_stream_image(&[extra(&keep)], w, h, effort, None)
                    .unwrap();
            assert_eq!(transforms.len(), 1);
            assert_eq!(image.channels[0].data(), &[0, 255]);
            for (i, &v) in image.channels[1].data().iter().enumerate() {
                assert_eq!(image.channels[0].get(v as usize, 0), i32::from(keep[i]));
            }
        }
        // The second palette saves enough that the third is retained against
        // the ORIGINAL whole-image cost, even though it loses on its own.
        let (image, transforms) = VarDctEncoder::build_global_stream_image(
            &[extra(&reject), extra(&keep), extra(&reject)],
            w,
            h,
            8,
            None,
        )
        .unwrap();
        assert_eq!(
            transforms.iter().map(|t| t.begin_c).collect::<Vec<_>>(),
            [1, 3]
        );
        for i in 0..w * h {
            assert_eq!(image.channels[2].data()[i], i32::from(reject[i]));
            assert_eq!(
                image.channels[1].get(image.channels[3].data()[i] as usize, 0),
                i32::from(keep[i])
            );
            assert_eq!(
                image.channels[0].get(image.channels[4].data()[i] as usize, 0),
                i32::from(reject[i])
            );
        }
    }
}

#[cfg(test)]
mod alpha_squeeze_section_tests {
    use super::*;
    use crate::modular::channel::Channel;
    use crate::vardct::extras::{AlphaSqueezePipeline, AlphaSqueezeSubChannel};

    #[test]
    fn progressive_modular_brackets_match_unmodified_v012() {
        let modes = [
            ProgressiveMode::Single,
            ProgressiveMode::QuantizedAcFullAc,
            ProgressiveMode::Quantized3Pass,
        ];
        let mut observed = 0;
        for line in include_str!("progressive_brackets_v012.tsv").lines() {
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let values: Vec<u32> = line.split('\t').map(|v| v.parse().unwrap()).collect();
            assert_eq!(values.len(), 4);
            let config = ProgressivePassConfig::from_mode(modes[values[0] as usize]);
            assert_eq!(
                config.modular_shift_range(values[1] as usize),
                values[2]..values[3] + 1
            );
            observed += 1;
        }
        assert_eq!(observed, 6);
    }

    #[test]
    fn empty_group_alpha_section_preserves_the_writer() {
        // A legal full-image residual band, empty only in the right corner
        // group's cropped sub-image. DecodeGroup skips this substream entirely.
        let mut channel = Channel::new(128, 257).unwrap();
        channel.hshift = 1;
        let pipeline = AlphaSqueezePipeline {
            sub_channels: vec![AlphaSqueezeSubChannel { channel, q: 15 }],
            squeeze_params: Vec::new(),
        };
        let mut writer = BitWriter::new();
        writer.write(3, 5).unwrap();
        VarDctEncoder::write_modular_extras_alpha_squeezed_section(
            &pipeline,
            &[0],
            false,
            Some(CropRegion {
                grid_x: 1,
                grid_y: 1,
                group_dim: 256,
            }),
            &mut writer,
        )
        .unwrap();
        assert_eq!(
            writer.bits_written(),
            3,
            "empty per-group sub-image writes no bits"
        );
        writer.zero_pad_to_byte();
        assert_eq!(writer.finish(), [5]);

        let mut global = BitWriter::new();
        VarDctEncoder::write_modular_extras_alpha_squeezed_section(
            &pipeline,
            &[],
            true,
            None,
            &mut global,
        )
        .unwrap();
        assert!(
            global.bits_written() > 0,
            "global metadata still has its header"
        );
    }
}

#[cfg(test)]
#[path = "progressive_ac_token_tests.rs"]
mod progressive_ac_token_tests;
