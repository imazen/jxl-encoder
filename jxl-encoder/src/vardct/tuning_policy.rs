// Copyright (c) Imazen LLC.
// Clean-room internal perceptual rate-distortion policy table for [`LossyTuning`].
// Pure `no_std + alloc`, `#![forbid(unsafe_code)]`, zero environment reads.
// All non-default variants emit 1-bit `all_default = 1` quantization matrices.

use alloc::vec::Vec;
use std::sync::RwLock;

use crate::api::LossyTuning;
use crate::effort::EntropyMulTable;
use crate::error::{Error, Result};
use crate::f16::f16_roundtrip;
use crate::headers::color_encoding::TransferFunction;

use super::ac_strategy::STRATEGY_CODE_LUT;
use super::encoder::VarDctEncoder;
use super::epf::EpfSigmaParams;
use super::extras::VardctExtra;
use super::frame::DistanceParams;
use super::quant::DC_QUANT;
use super::quantize::adjust_quant_bias;

/// Internal experimental sweep knobs for `LossyTuning::Ssim2` optimization on Open-FIT.
/// Used exclusively by the dev benchmark harness; hardcoded and removed before release.
#[derive(Clone, Copy, Debug)]
pub struct Ssim2TuneKnobs {
    // Pillar 2: Custom Mode-6 DequantMatrices relative to libjxl defaults
    pub use_custom_dequant: bool,
    pub mat_scale: [f32; 3],
    pub mat_tilt: [f32; 3],
    pub mat_mid_bump: [f32; 3],
    pub mat_large_scale: [f32; 3],
    pub mat_large_tilt: [f32; 3],
    pub mat_flatten_pow: [f32; 3],
    pub mat_lf_boost: [f32; 3],
    pub mat_hf_knee_drop: [f32; 3],
    pub mat_dist_adapt: f32,
    pub mat_32x8_scale: f32,
    pub mat_skip_dct64: bool,
    // Clean-room knot-interpolated Mode-6 DequantMatrices (Open-FIT optimized)
    pub use_knot_dequant: bool,
    pub use_persize_knots: bool,
    pub knot_y: [f32; 5],
    pub knot_y_16: [f32; 5],
    pub knot_y_32: [f32; 5],
    pub knot_x: [f32; 3],
    pub knot_b: [f32; 3],
    pub knot_b_16: [f32; 3],
    pub knot_b_32: [f32; 3],
    pub knot_slot_scale: [f32; 6],
    pub knot_dist_slope: [f32; 3],
    pub mode6_keep_bands: bool,
    pub x_qm_scale: Option<u32>,
    pub b_qm_scale: Option<u32>,
    // Pillar 3: AC strategy search
    pub ssim2_ac_no_x_pen: bool,
    pub ac_loss_norm_pow: u8,
    pub ac_loss_scale: f32,
    pub ac_mask_pow: f32,
    pub ac_x_loss_scale: f32,
    pub ac_b_loss_scale: f32,
    pub ac_dist_scale: f32,
    pub disable_dct64: bool,
    pub disable_dct32: bool,
    pub pre_ac_qf_pow: f32,
    pub ent_mul_16x8: f32,
    pub ent_mul_16x16: f32,
    pub ent_mul_32x16: f32,
    pub ent_mul_32x32: f32,
    pub ent_mul_64: f32,
    pub enable_dct32x8: bool,
    pub ent_mul_32x8: f32,
    pub ac_no_avoid_small: bool,
    // Weapon 2: Clean-room exact-RD multi-block AC strategy selector
    pub rd_acs_enable: bool,
    pub rd_acs_lambda_mul: f32,
    pub rd_acs_meta_bits: f32,
    pub rd_acs_allow_small: bool,
    pub rd_acs_allow_64: bool,
    pub rd_acs_d_slope: f32,
    pub rd_acs_use_s4: bool,
    pub rd_acs_s3_scale: f32,
    pub rd_acs_small_max_d: f32,
    pub rd_acs_max_d: f32,
    pub rd_acs_shifted: bool,
    pub rd_acs_refine_iters: usize,
    pub rd_acs_epf_s0_damp: f32,
    pub rd_acs_local_epf: bool,
    pub rd_acs_strip_bonus: f32,
    pub rd_acs_exact_lambda: bool,
    // Weapon 19B: Exact per-image Ssim2Ref + AnsCostTable spectral/QM/DC optimizer
    pub frame_opt_qm: bool,
    pub frame_opt_mode6: u8,
    pub frame_opt_dc: bool,
    pub frame_opt_dc_smooth: bool,
    pub frame_opt_dc_wide: bool,
    pub frame_opt_min_d: f32,
    pub frame_opt_qm_min_d: f32,
    pub frame_opt_dc_min_d: f32,
    pub frame_opt_max_d: f32,
    pub frame_opt_lam_mul: f32,
    pub frame_opt_pass1_epf: bool,
    pub frame_opt_polish_iters: usize,
    pub frame_opt_with_trellis: bool,
    pub rdo_pass1_iters: usize,
    // Pillar 4: Quantization, RDOQ, EPF, DC
    pub disable_aqba: bool,
    pub disable_dc_smooth: bool,
    pub dc_smooth_all_d: bool,
    pub dc_smooth_min_d: f32,
    pub dc_nl_wp: bool,
    pub dc_nl_wp_snap: i32,
    pub dc_nl_wp_dz: f32,
    pub chroma_trim_min_d: f32,
    pub ac_rdoq_lambda: f32,
    pub uniform_epf_all_d: bool,
    pub epf_quant_mul_mid: f32,
    pub epf_pass0_mid: f32,
    pub epf_disable_below: f32,
    pub dc_step_mul: [f32; 3],
    pub dc_dist_exp: f32,
    pub dc_qf_adapt: f32,
    pub dc_y_price_lambda: f32,
    pub dc_chroma_price_lambda: f32,
    pub dc_lf_cfl_opt: bool,
    pub dc_rd_opt_lambda: f32,
    pub lf_dc_wp_opt: bool,
    pub lf_dc_tree_ultra: bool,
    /// Enable clean-room post-learning MA-tree leaf offset optimization
    /// (`predictor_offset != 0` and `Predictor::Zero + offset`), byte-guarded
    /// against exact serialized `LFGlobal + LFGroups` wire size.
    pub lf_leaf_offsets: bool,
    pub cfl_rd_lambda: f32,
    pub cfl_spatial_smooth: bool,
    pub cfl_ytox_only: bool,
    pub cfl_ytob_lf: bool,
    pub cfl_ytob_lf_min_d: f32,
    pub cfl_post_y: bool,
    pub cfl_dist_opt: bool,
    pub cfl_dist_max_d: f32,
    pub cfl_hdr_mul: f32,
    // Pillar 1: SSIM2 RDO loop
    pub rdo_c_base: f64,
    pub rdo_c_base_flat: bool,
    pub rdo_rate_pow: f64,
    pub rdo_soft_floor: f64,
    pub rdo_smooth_w: f32,
    pub rdo_qf_init_pow: f32,
    pub rdo_alpha_ssim: f64,
    pub rdo_alpha_edge: f64,
    pub rdo_qf_bound: f32,
    pub rdo_qf_up_bound: f32,
    pub rdo_ac_ctrl_dc_w: f32,
    pub rdo_skip_loop: bool,
    pub rdo_inloop_trellis: bool,
    pub rdo_epf_plus: bool,
    pub rdo_damping: f64,
    pub rdo_iters_override: usize,
    pub rdo_trace_stderr: bool,
    pub enable_gaborish: bool,
    pub qf_target_scale: f32,
    pub qf_target_min_d: f32,
    pub rdo_zero_qf_snap: u8,
    pub rdo_qf_1d_snap_tol: f32,
    pub rdo_horiz_smooth_w: f32,
    pub rdo_dead_flat_damp: f32,
    pub rdo_dead_flat_all_qf: bool,
    // Weapon A: Learned ACMetadata MA tree + aggressive custom coeff orders + richer BlockCtxMap
    pub lf_learn_ac_meta: bool,
    pub lf_dc_tree_rich: bool,
    pub hf_order_factor_override: Option<f64>,
    pub hf_multi_trial: bool,
    pub hf_trial_bcm: bool,
    pub hf_uncap_ans: bool,
    pub hf_accurate_ans: bool,
    pub bcm_no_dist_scale: bool,
    pub bcm_max_qf_segs: u8,
    pub bcm_15_ctx: bool,
    pub bcm_rich_min: u8,
    pub bcm_rich_max_d: f32,
    pub cfl_exact_rdo: bool,
    // Clean-room contrast-masked visibility RDO blends (from private diffmap discovery)
    pub rdo_ba_blend: f32,
    pub rdo_local_vis_blend: f32,
    // Weapon B: Scale-controllability, exact post-clamp rate anchor, free EPF picker, in-loop split, 2-pass AC
    pub rdo_s3_w8: f64,
    pub rdo_s4_w8: f64,
    pub rdo_exact_rate_anchor: bool,
    pub rdo_pick_epf: bool,
    pub rdo_pick_epf_wide: bool,
    pub rdo_post_trellis_epf: bool,
    pub rdo_per_block_epf: bool,
    pub rdo_epf_sparse: bool,
    pub rdo_epf_sharp_rate_mul: f32,
    pub rdo_split_thresh: f64,
    pub rdo_two_pass_ac: bool,
    // Weapon C: Multi-pass exact-ANS SSIM2 AC Trellis RDOQ (quant-space + contrast boost + Parseval SSIM + Backward Viterbi DP)
    pub trellis_lambda: f32,
    pub trellis_ans_passes: usize,
    pub trellis_contrast_boost: f32,
    pub trellis_parseval_ssim: bool,
    pub trellis_parseval_det_w: f32,
    pub trellis_viterbi: bool,
    pub trellis_ssim2_exact: bool,
    pub trellis_ssim2_lambda_mul: f32,
    pub trellis_ssim2_det_w: f32,
    pub trellis_ssim2_art_w: f32,
    pub trellis_ssim2_l4_floor: f32,
    pub trellis_d_prime_pow: f32,
    pub trellis_qf_comp_pow: f32,
    pub trellis_y_hf_w: f32,
    pub trellis_y_nyq_w: f32,
    pub trellis_x_w: f32,
    pub trellis_x_hf_w: f32,
    pub trellis_b_lf_w: f32,
    pub trellis_b_hf_w: f32,
    pub trellis_y_shrink_pen: f32,
    pub trellis_init_dz_y: f32,
    // Weapon 19A: Exact closed-form SSIM variance-preserving AC contrast restoration
    pub psy_var_strength: f32,
    pub psy_var_max_boost: f32,
    pub psy_var_mode: u8,
    pub psy_var_max_cb: usize,
    pub psy_var_s2_w: f32,
    pub psy_var_skip_lf: bool,
    pub hf_trial_bcm_fine: bool,
    // Breakthrough #1: Exact Adjoint-Gradient Multi-Scale SSIMULACRA2 Coefficient RDOQ (AC + DC)
    pub adj_iters: usize,
    pub adj_lambda_mul: f32,
    pub adj_lam_d_slope: f32,
    pub adj_kappa: f32,
    pub adj_max_step: i32,
    pub adj_dc: bool,
    pub adj_dc_rate_w: f32,
    pub adj_dc_stiff: f32,
    pub adj_dc_emp_bits: bool,
    pub adj_dc_step: i32,
    pub adj_cfl: bool,
    pub adj_revive_lf: u8,
    pub adj_epf_backprop: bool,
    pub adj_revive_zero: bool,
    pub adj_use_exact_lam: bool,
    pub adj_color_mode: u8,
    pub adj_h_scale: f32,
    pub adj_post_qf_snap: bool,
    pub adj_post_epf: bool,
    pub adj_trace: bool,
    // Breakthrough #2: Exact Multi-Scale Adjoint Quadratic Transform Selection (all distances)
    pub rd_acs_adjoint: bool,
    pub rd_acs_adj_kappa: f32,
    pub rd_acs_adj_min_d: f32,
    // Structural Unlock #1b: DC/LLF-priced exact-RD AC strategy + Level-6 DCT128
    pub rd_acs_allow_128: bool,
    pub rd_acs_upgrade_large: bool,
    pub rd_acs_price_dc: bool,
    pub rd_acs_dc_rate_mul: f32,
    pub rd_acs_large_meta_bits: f32,
    pub rd_acs_large_meta_extra: f32,
    /// Minimum distance for `rd_acs_upgrade_large` (`DCT64`/`DCT128` upgrade pass; `0.0` = all distances).
    pub rd_acs_large_min_d: f32,
    /// QF homogeneity gate (`max_qf <= ratio * min_qf`) for `DCT64`/`DCT128` tile promotion
    /// inside `upgrade_ac_strategy_64_128_rd` (`0.0` = disabled; e.g. `1.35..1.60` restricts large
    /// transforms to genuinely smooth/homogeneous regions without flooding textured edges).
    pub rd_acs_large_qf_ratio: f32,
    // Breakthrough #3: Exact 6-Scale + EPF^T Adjoint quant_field Refinement (zero DC bleed)
    pub rdo_adjoint_qf: bool,
    /// Scale-matched blend weight (`0.0..=1.0`) combining exact 6-scale + `EPF^T` + `jxl_psy`
    /// adjoint `d_ac` into `compare_and_block_grad` `block_d_prime` while preserving the
    /// calibrated `out_global_lambda` scale and smooth-block stability. `0.0` = disabled.
    pub rdo_adjoint_qf_blend: f32,
    // Calibrated WP DC bit scaling in frame_opt_dc (default 0.80)
    pub frame_opt_dc_rate_scale: f32,
    // Clean-room differentiable JXL-native XYB perceptual IQA (`jxl_psy.rs`)
    pub psy_y_art_w: f32,
    pub psy_l8_w: f32,
    pub psy_haar_xb_w: f32,
    pub psy_haar_y_w: f32,
    /// `s0..s1` asymmetric `C^1` luma Gradient Magnitude Similarity (`GMS_Y`, L1+L4) weight.
    pub psy_gms_w: f32,
    /// `s0..s1` `C^1` bounded Laplacian HF overshoot (`HF_gain`, L1) weight.
    pub psy_hf_gain_w: f32,
    /// `s0..s2` lightly-masked `X`/`B` `2×2` `LL` chroma fidelity (`L1+L4`) weight.
    pub psy_xb_ll_w: f32,
    /// `s1..s4` coarse-scale `X`/`B` DC chroma SSIM (`L1+L4`) weight (zero extra RAM/blurs).
    pub psy_chroma_dc_w: f32,
    /// Independent `s0..s2` `B`-channel `2×2` Haar AC + `LL` chroma fidelity weight with
    /// gentle luma masking (`0.4 + 0.6 * mc`, zero extra RAM; closes `SSIM2`'s `B` `s0..s2` blind spot).
    pub psy_b_haar_w: f32,
    /// Zero-RAM fine-scale `s0..s1` `Y` `L1` SSIM weight (closes `SSIM2`'s `w1_s(Y, s0..s1) ≈ 0` blind spot).
    pub psy_y_s01_w: f32,
    /// Global multiplier on base `SSIM2_WEIGHTS` inside `compare_and_block_grad_with_sens` and
    /// `eval_and_xyb_grad` (`1.0` = default bit-identical `LossyTuning::Ssim2`; `< 1.0`, e.g. `0.25..0.60`,
    /// promotes `jxl_psy` into a perceptual-primary objective instead of an SSIM2 sidecar).
    pub psy_ssim2_scale: f32,
    /// Chroma (`X`/`B`) DC bit-rate multiplier inside Phase-3 `adj_dc` (`1.0` = default bit-identical;
    /// `0.0..1.0` softens chroma DC bit pricing; `< 0.0` skips `adj_dc` on chroma while keeping `Y` `adj_dc`).
    pub adj_dc_chroma_rate_mul: f32,
    /// Weight scaling `jxl_psy` terms inside `compare_and_block_grad_with_sens`
    /// (`frame_opt_qm`, `frame_opt_mode6`, `frame_opt_dc`, EPF, AC strategy, QF RDO).
    /// `0.0` = disabled (bit-identical to Phase-3-only `jxl_psy`); `1.0` = exact
    /// mathematical parity between Phase 1/1.5/2 and Phase 3 adjoint.
    pub psy_frame_w: f32,
    // Zero-dep no_std multi-channel Haar+Weber visibility map replacing ButteraugliReference
    pub rdo_psy_vis_blend: f32,
    /// Weber-Fechner contrast masking floor `c` for `compute_fast_psy_block_err`
    /// (`weber_inv = c / (sigma + c)`, giving true quadratic `(c / (sigma + c))^2` after `v^2` L4 pooling).
    /// `0.0` = legacy `1 / (1 + 6 * sigma)` (bit-identical); e.g. `0.03..0.06` protects smooth gradients
    /// without starving sharp sparse-subject edges.
    pub psy_vis_weber_floor: f32,
}

impl Default for Ssim2TuneKnobs {
    fn default() -> Self {
        Self {
            use_custom_dequant: false,
            mat_scale: [1.0, 1.0, 1.0],
            mat_tilt: [0.0, 0.0, 0.0],
            mat_mid_bump: [0.0, 0.0, 0.0],
            mat_large_scale: [1.0, 1.0, 1.0],
            mat_large_tilt: [0.0, 0.0, 0.0],
            mat_flatten_pow: [1.0, 1.0, 1.0],
            mat_lf_boost: [0.0, 0.0, 0.0],
            mat_hf_knee_drop: [0.0, 0.0, 0.0],
            mat_dist_adapt: 0.0,
            mat_32x8_scale: 1.0,
            mat_skip_dct64: false,
            use_knot_dequant: false,
            use_persize_knots: false,
            knot_y: [0.0; 5],
            knot_y_16: [0.0; 5],
            knot_y_32: [0.0; 5],
            knot_x: [0.0; 3],
            knot_b: [0.0; 3],
            knot_b_16: [0.0; 3],
            knot_b_32: [0.0; 3],
            knot_slot_scale: [1.0; 6],
            knot_dist_slope: [0.0; 3],
            mode6_keep_bands: false,
            x_qm_scale: None,
            b_qm_scale: Some(3),
            ssim2_ac_no_x_pen: false,
            ac_loss_norm_pow: 8,
            ac_loss_scale: 1.0,
            ac_mask_pow: 1.0,
            ac_x_loss_scale: 1.0,
            ac_b_loss_scale: 1.0,
            ac_dist_scale: 1.0,
            disable_dct64: false,
            disable_dct32: false,
            pre_ac_qf_pow: 1.0,
            ent_mul_16x8: 1.0,
            ent_mul_16x16: 1.0,
            ent_mul_32x16: 1.0,
            ent_mul_32x32: 1.0,
            ent_mul_64: 1.0,
            enable_dct32x8: false,
            ent_mul_32x8: 1.0,
            ac_no_avoid_small: false,
            rd_acs_enable: false,
            rd_acs_lambda_mul: 1.0,
            rd_acs_meta_bits: 4.0,
            rd_acs_allow_small: true,
            rd_acs_allow_64: false,
            rd_acs_d_slope: 0.0,
            rd_acs_use_s4: false,
            rd_acs_s3_scale: 1.0,
            rd_acs_small_max_d: 100.0,
            rd_acs_max_d: 100.0,
            rd_acs_shifted: false,
            rd_acs_refine_iters: 4,
            rd_acs_epf_s0_damp: 0.0,
            rd_acs_local_epf: false,
            rd_acs_strip_bonus: 0.0,
            rd_acs_exact_lambda: false,
            frame_opt_qm: false,
            frame_opt_mode6: 0,
            frame_opt_dc: false,
            frame_opt_dc_smooth: false,
            frame_opt_dc_wide: false,
            frame_opt_min_d: 0.0,
            frame_opt_qm_min_d: -1.0,
            frame_opt_dc_min_d: -1.0,
            frame_opt_max_d: 100.0,
            frame_opt_lam_mul: 1.0,
            frame_opt_pass1_epf: true,
            frame_opt_polish_iters: 6,
            frame_opt_with_trellis: false,
            rdo_pass1_iters: 6,
            disable_aqba: false,
            disable_dc_smooth: false,
            dc_smooth_all_d: false,
            dc_smooth_min_d: -1.0,
            dc_nl_wp: false,
            dc_nl_wp_snap: 2,
            dc_nl_wp_dz: 0.62,
            chroma_trim_min_d: 1000.0,
            ac_rdoq_lambda: 0.045,
            uniform_epf_all_d: false,
            epf_quant_mul_mid: 0.36,
            epf_pass0_mid: 2.8,
            epf_disable_below: 0.0,
            dc_step_mul: [1.35, 0.65, 0.58],
            dc_dist_exp: 0.0,
            dc_qf_adapt: 0.0,
            dc_y_price_lambda: 0.0,
            dc_chroma_price_lambda: 0.0,
            dc_lf_cfl_opt: false,
            dc_rd_opt_lambda: 0.0,
            lf_dc_wp_opt: false,
            lf_dc_tree_ultra: false,
            lf_leaf_offsets: false,
            cfl_rd_lambda: 0.0,
            cfl_spatial_smooth: false,
            cfl_ytox_only: false,
            cfl_ytob_lf: false,
            cfl_ytob_lf_min_d: 100.0,
            cfl_post_y: false,
            cfl_dist_opt: false,
            cfl_dist_max_d: 100.0,
            cfl_hdr_mul: 0.0,
            rdo_c_base: 4.0,
            rdo_c_base_flat: false,
            rdo_rate_pow: 1.0,
            rdo_soft_floor: 0.06,
            rdo_smooth_w: 0.10,
            rdo_qf_init_pow: 0.65,
            rdo_alpha_ssim: 2.0,
            rdo_alpha_edge: 1.0,
            rdo_qf_bound: 5.0,
            rdo_qf_up_bound: 0.0,
            rdo_ac_ctrl_dc_w: 0.0,
            rdo_skip_loop: false,
            rdo_inloop_trellis: false,
            rdo_epf_plus: false,
            rdo_damping: 0.72,
            rdo_iters_override: 0,
            rdo_trace_stderr: false,
            enable_gaborish: false,
            qf_target_scale: 1.0,
            qf_target_min_d: 0.0,
            rdo_zero_qf_snap: 0,
            rdo_qf_1d_snap_tol: 0.0,
            rdo_horiz_smooth_w: 0.0,
            rdo_dead_flat_damp: 0.0,
            rdo_dead_flat_all_qf: false,
            lf_learn_ac_meta: false,
            lf_dc_tree_rich: false,
            hf_order_factor_override: None,
            hf_multi_trial: false,
            hf_trial_bcm: false,
            hf_uncap_ans: false,
            hf_accurate_ans: false,
            bcm_no_dist_scale: false,
            bcm_max_qf_segs: 0,
            bcm_15_ctx: false,
            bcm_rich_min: 0,
            bcm_rich_max_d: 100.0,
            cfl_exact_rdo: false,
            rdo_ba_blend: 0.0,
            rdo_local_vis_blend: 0.0,
            rdo_s3_w8: 1.0,
            rdo_s4_w8: 1.0,
            rdo_exact_rate_anchor: false,
            rdo_pick_epf: false,
            rdo_pick_epf_wide: false,
            rdo_post_trellis_epf: false,
            rdo_per_block_epf: false,
            rdo_epf_sparse: false,
            rdo_epf_sharp_rate_mul: 1.0,
            rdo_split_thresh: 0.0,
            rdo_two_pass_ac: false,
            trellis_lambda: 0.0,
            trellis_ans_passes: 1,
            trellis_contrast_boost: 0.0,
            trellis_parseval_ssim: false,
            trellis_parseval_det_w: 1.0,
            trellis_viterbi: false,
            trellis_ssim2_exact: false,
            trellis_ssim2_lambda_mul: 1.0,
            trellis_ssim2_det_w: 1.0,
            trellis_ssim2_art_w: 1.0,
            trellis_ssim2_l4_floor: 0.35,
            trellis_d_prime_pow: 0.0,
            trellis_qf_comp_pow: 0.0,
            trellis_y_hf_w: 0.45,
            trellis_y_nyq_w: 1.0,
            trellis_x_w: 1.0,
            trellis_x_hf_w: 0.20,
            trellis_b_lf_w: 1.25,
            trellis_b_hf_w: 0.15,
            trellis_y_shrink_pen: 1.0,
            trellis_init_dz_y: 0.45,
            psy_var_strength: 0.0,
            psy_var_max_boost: 1.35,
            psy_var_mode: 0,
            psy_var_max_cb: 16,
            psy_var_s2_w: 0.0,
            psy_var_skip_lf: false,
            hf_trial_bcm_fine: false,
            adj_iters: 0,
            adj_lambda_mul: 1.0,
            adj_lam_d_slope: 0.0,
            adj_kappa: 1.0,
            adj_max_step: 1,
            adj_dc: false,
            adj_dc_rate_w: 1.0,
            adj_dc_stiff: 1.5,
            adj_dc_emp_bits: false,
            adj_dc_step: 1,
            adj_cfl: false,
            adj_revive_lf: 0,
            adj_epf_backprop: true,
            adj_revive_zero: true,
            adj_use_exact_lam: false,
            adj_color_mode: 2,
            adj_h_scale: 1.0,
            adj_post_qf_snap: false,
            adj_post_epf: false,
            adj_trace: false,
            rd_acs_adjoint: false,
            rd_acs_adj_kappa: 1.0,
            rd_acs_adj_min_d: 0.0,
            rd_acs_allow_128: false,
            rd_acs_upgrade_large: false,
            rd_acs_price_dc: false,
            rd_acs_dc_rate_mul: 1.0,
            rd_acs_large_meta_bits: 2.5,
            rd_acs_large_meta_extra: 0.0,
            rd_acs_large_min_d: 0.0,
            rd_acs_large_qf_ratio: 0.0,
            rdo_adjoint_qf: false,
            rdo_adjoint_qf_blend: 0.0,
            frame_opt_dc_rate_scale: 0.80,
            psy_y_art_w: 0.0,
            psy_l8_w: 0.0,
            psy_haar_xb_w: 0.0,
            psy_haar_y_w: 0.0,
            psy_gms_w: 0.0,
            psy_hf_gain_w: 0.0,
            psy_xb_ll_w: 0.0,
            psy_chroma_dc_w: 0.0,
            psy_b_haar_w: 0.0,
            psy_y_s01_w: 0.0,
            psy_ssim2_scale: 1.0,
            adj_dc_chroma_rate_mul: 1.0,
            psy_frame_w: 0.0,
            rdo_psy_vis_blend: 0.0,
            psy_vis_weber_floor: 0.0,
        }
    }
}

static SSIM2_KNOBS: std::sync::OnceLock<RwLock<Ssim2TuneKnobs>> = std::sync::OnceLock::new();

#[inline]
pub(crate) fn ssim2_knobs() -> Ssim2TuneKnobs {
    *SSIM2_KNOBS
        .get_or_init(|| RwLock::new(Ssim2TuneKnobs::default()))
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Effort-scaled [`Ssim2TuneKnobs`] delivering a smooth `e8 -> e9 -> e10 -> e11 -> e12`
/// wall-time × BD-rate Pareto ladder without a cliff from `e7`.
///
/// `effort >= 12` returns `ssim2_knobs()` verbatim (bit-identical to existing `e12`).
pub(crate) fn ssim2_knobs_for_effort(effort: u8) -> Ssim2TuneKnobs {
    let mut k = ssim2_knobs();
    if effort >= 12 {
        return k;
    }
    match effort {
        11 => {
            k.adj_iters = k.adj_iters.min(10);
            k.rdo_pass1_iters = k.rdo_pass1_iters.min(5);
            k.frame_opt_polish_iters = k.frame_opt_polish_iters.min(4);
            k.rd_acs_refine_iters = k.rd_acs_refine_iters.min(4);
            k.lf_dc_tree_ultra = false;
        }
        10 => {
            k.rd_acs_enable = false;
            k.rd_acs_upgrade_large = false;
            k.rdo_two_pass_ac = false;
            k.frame_opt_mode6 = 0;
            k.rdo_per_block_epf = false;
            k.rdo_pick_epf_wide = false;
            k.rdo_pass1_iters = k.rdo_pass1_iters.min(4);
            k.frame_opt_polish_iters = k.frame_opt_polish_iters.min(2);
            k.adj_iters = k.adj_iters.min(5);
            k.lf_dc_tree_ultra = false;
            k.hf_multi_trial = false;
            k.hf_trial_bcm = false;
        }
        9 => {
            k.rd_acs_enable = false;
            k.rd_acs_upgrade_large = false;
            k.rdo_two_pass_ac = false;
            k.frame_opt_qm = false;
            k.frame_opt_mode6 = 0;
            k.frame_opt_dc = false;
            k.rdo_per_block_epf = false;
            k.rdo_pick_epf_wide = false;
            if k.rdo_ba_blend > 0.0 && k.rdo_psy_vis_blend == 0.0 {
                k.rdo_psy_vis_blend = (k.rdo_ba_blend * 0.6).min(0.12);
                k.rdo_ba_blend = 0.0;
            }
            k.rdo_iters_override = if k.rdo_iters_override > 0 {
                k.rdo_iters_override.min(4)
            } else {
                4
            };
            k.rdo_pass1_iters = k.rdo_pass1_iters.min(4);
            k.trellis_ans_passes = k.trellis_ans_passes.min(1);
            k.adj_iters = k.adj_iters.min(2);
            k.adj_cfl = false;
            k.hf_multi_trial = false;
            k.hf_trial_bcm = false;
            k.lf_dc_tree_rich = false;
            k.lf_dc_tree_ultra = false;
            k.cfl_dist_opt = false;
        }
        _ => {
            // effort <= 8: fast perceptual mode (~1.5s on 1 MP, 2 fast RDO iters with zero-RAM
            // Weber visibility + knot dequant + custom DC steps + 1-pass Viterbi trellis).
            k.rd_acs_enable = false;
            k.rd_acs_upgrade_large = false;
            k.rdo_two_pass_ac = false;
            k.frame_opt_qm = false;
            k.frame_opt_mode6 = 0;
            k.frame_opt_dc = false;
            k.rdo_pick_epf = false;
            k.rdo_pick_epf_wide = false;
            k.rdo_post_trellis_epf = false;
            k.rdo_per_block_epf = false;
            if k.rdo_ba_blend > 0.0 && k.rdo_psy_vis_blend == 0.0 {
                k.rdo_psy_vis_blend = (k.rdo_ba_blend * 0.6).min(0.12);
                k.rdo_ba_blend = 0.0;
            }
            k.rdo_iters_override = if k.rdo_iters_override > 0 {
                k.rdo_iters_override.min(2)
            } else {
                2
            };
            k.rdo_pass1_iters = k.rdo_pass1_iters.min(2);
            k.trellis_ans_passes = k.trellis_ans_passes.min(1);
            k.adj_iters = 0;
            k.adj_cfl = false;
            k.cfl_exact_rdo = false;
            k.cfl_dist_opt = false;
            k.hf_multi_trial = false;
            k.hf_trial_bcm = false;
            k.lf_learn_ac_meta = false;
            k.lf_dc_tree_rich = false;
            k.lf_dc_tree_ultra = false;
            k.lf_dc_wp_opt = false;
            k.lf_leaf_offsets = false;
        }
    }
    k
}

#[cfg(any(test, feature = "__internals"))]
pub fn set_ssim2_tune_knobs(knobs: Ssim2TuneKnobs) {
    *SSIM2_KNOBS
        .get_or_init(|| RwLock::new(Ssim2TuneKnobs::default()))
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = knobs;
}

#[cfg(test)]
pub(crate) fn lock_ssim2_knobs_for_test() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
pub(crate) struct Ssim2KnobsTestGuard {
    previous: Ssim2TuneKnobs,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl Ssim2KnobsTestGuard {
    pub(crate) fn replace(knobs: Ssim2TuneKnobs) -> Self {
        let lock = lock_ssim2_knobs_for_test();
        let previous = ssim2_knobs();
        set_ssim2_tune_knobs(knobs);
        Self {
            previous,
            _lock: lock,
        }
    }
}

#[cfg(test)]
impl Drop for Ssim2KnobsTestGuard {
    fn drop(&mut self) {
        set_ssim2_tune_knobs(self.previous);
    }
}

/// Per-encode cost-aware AC RDOQ configuration carried into quantization.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AcRdoqConfig {
    pub(crate) lambda: f32,
}

/// Resolved internal tuning policy for a single eligible VarDCT encode (`E8`..=`E13`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TuningPolicy {
    pub(crate) tuning: LossyTuning,
    pub(crate) effort: u8,
    pub(crate) ac_rdoq: AcRdoqConfig,
}

impl TuningPolicy {
    /// Final-pass AC RDOQ configuration (active across `E8`..=`E13`).
    #[inline]
    pub(crate) fn ac_rdoq_final_pass(self) -> AcRdoqConfig {
        self.ac_rdoq
    }

    /// In-loop AC RDOQ configuration: final-pass-only at `E8`..=`E10` for fast
    /// encode wall-time, in-loop + final at `E11`..=`E13`.
    #[cfg_attr(not(feature = "butteraugli-loop"), allow(dead_code))]
    #[inline]
    pub(crate) fn ac_rdoq_in_loop(self) -> Option<AcRdoqConfig> {
        (self.effort >= 11).then_some(self.ac_rdoq)
    }

    /// Byte-guarded lossless LF/HF entropy coding trials (`E9`..=`E13`).
    #[inline]
    pub(crate) fn use_wire_trials(self) -> bool {
        self.effort >= 9
    }

    /// Calibrated no-gaborish IQF distance multiplier per tuning target.
    #[inline]
    pub(crate) fn nogab_iqf_mul(self) -> f32 {
        match self.tuning {
            LossyTuning::Balanced | LossyTuning::Zensim => 0.88,
            LossyTuning::Butteraugli => 0.92,
            LossyTuning::Ssim2 | LossyTuning::Cvvdp | LossyTuning::AdaptiveRdo => 0.85,
            LossyTuning::Standard => 0.62,
        }
    }

    /// Custom per-channel `LFGlobal.lf_quant` step multipliers `[X, Y, B]`.
    #[inline]
    pub(crate) fn net_dc_step_mul(self, distance: f32) -> Option<[f32; 3]> {
        match self.tuning {
            LossyTuning::Balanced => {
                if distance < 8.0 {
                    Some([1.25, 0.78, 0.72])
                } else if distance < 12.0 {
                    Some([1.15, 0.90, 0.86])
                } else {
                    None
                }
            }
            LossyTuning::Butteraugli | LossyTuning::Standard => None,
            LossyTuning::Ssim2 | LossyTuning::AdaptiveRdo => {
                let k = ssim2_knobs();
                if k.dc_dist_exp.abs() > 1e-6 {
                    let s = distance.max(1.0).powf(-k.dc_dist_exp);
                    Some([
                        (k.dc_step_mul[0] * s).max(0.08),
                        (k.dc_step_mul[1] * s).max(0.05),
                        (k.dc_step_mul[2] * s).max(0.05),
                    ])
                } else {
                    Some(k.dc_step_mul)
                }
            }
            LossyTuning::Zensim => Some([1.25, 0.78, 0.72]),
            LossyTuning::Cvvdp => Some([1.15, 0.88, 0.82]),
        }
    }

    /// Whether large-transform entropy multiplier scaling is active at `(distance, pixels)`.
    #[inline]
    pub(crate) fn use_xform_large_strong(self, distance: f32, pixels: usize) -> bool {
        match self.tuning {
            LossyTuning::Balanced | LossyTuning::Cvvdp => true,
            LossyTuning::Zensim => pixels < 4_000_000 || distance <= 2.0,
            LossyTuning::Ssim2 | LossyTuning::AdaptiveRdo => true,
            LossyTuning::Butteraugli | LossyTuning::Standard => false,
        }
    }

    /// Zero-bit `b_qm_scale` override (`4` = 1.5625x finer B AC, `3` = 1.25x finer).
    #[inline]
    pub(crate) fn b_qm_scale_override(self) -> Option<u32> {
        match self.tuning {
            LossyTuning::Zensim => Some(4),
            LossyTuning::Balanced | LossyTuning::Cvvdp => Some(3),
            LossyTuning::Ssim2 | LossyTuning::AdaptiveRdo => ssim2_knobs().b_qm_scale,
            LossyTuning::Butteraugli | LossyTuning::Standard => None,
        }
    }

    /// Causal WP chroma-DC residual pricing using exact `params.inv_dc_quant`.
    #[inline]
    pub(crate) fn use_chroma_price(self) -> bool {
        self.tuning != LossyTuning::Standard
    }

    /// Distance-gated custom EPF sigma parameters (stock EPF preserved for `d < 2.0`).
    #[inline]
    pub(crate) fn epf_sigma_override(self, distance: f32) -> Option<EpfSigmaParams> {
        if self.tuning == LossyTuning::Standard || distance < 2.0 {
            None
        } else if distance < 8.0 {
            let (qm, p0) = if self.tuning == LossyTuning::Ssim2 {
                let k = ssim2_knobs();
                (k.epf_quant_mul_mid, k.epf_pass0_mid)
            } else {
                (0.36, 2.8)
            };
            Some(EpfSigmaParams {
                quant_mul: qm,
                pass0_sigma_scale: p0,
                pass2_sigma_scale: 6.5,
                border_sad_mul: 2.0 / 3.0,
            })
        } else {
            Some(EpfSigmaParams {
                quant_mul: 0.22,
                pass0_sigma_scale: 1.6,
                pass2_sigma_scale: 6.5,
                border_sad_mul: 2.0 / 3.0,
            })
        }
    }
}

/// Exact `1.25f32.powi(scale as i32 - 2)` lookup table for ISO/IEC 18181-1 3-bit `qm_scale`.
#[inline]
pub(crate) fn qm_scale_mul(scale: u32) -> f32 {
    const LUT: [f32; 8] = [
        0.64,
        0.8,
        1.0,
        1.25,
        1.5625,
        1.953_125,
        2.441_406_3,
        3.051_757_8,
    ];
    LUT[(scale as usize).min(7)]
}

#[inline]
fn ac_rdoq_lambda_for(tuning: LossyTuning, distance: f32) -> f32 {
    match tuning {
        LossyTuning::Butteraugli => {
            if distance >= 8.0 {
                0.045
            } else {
                0.060
            }
        }
        LossyTuning::Ssim2 | LossyTuning::AdaptiveRdo => {
            let k = ssim2_knobs();
            if k.trellis_lambda > 0.0 || k.trellis_ssim2_exact {
                0.0
            } else {
                k.ac_rdoq_lambda
            }
        }
        _ => 0.045,
    }
}

/// Whether ISO/IEC 18181-1 adaptive DC smoothing is enabled (`SKIP_ADAPTIVE_LF_SMOOTHING` clear).
#[inline]
fn use_dc_adaptive_smoothing_for(tuning: LossyTuning, distance: f32) -> bool {
    match tuning {
        LossyTuning::Zensim => distance >= 16.0,
        LossyTuning::Ssim2 | LossyTuning::AdaptiveRdo => {
            let k = ssim2_knobs();
            if k.disable_dc_smooth {
                false
            } else if k.dc_smooth_min_d >= 0.0 {
                distance >= k.dc_smooth_min_d
            } else {
                k.dc_smooth_all_d || distance >= 2.0
            }
        }
        LossyTuning::Balanced | LossyTuning::Butteraugli | LossyTuning::Cvvdp => distance >= 2.0,
        LossyTuning::Standard => false,
    }
}

/// Uniform EPF sharpness (`7`) is enabled only for `distance >= 2.0` (stock EPF at `d < 2.0`),
/// or at all distances when `LossyTuning::Ssim2` opts in.
#[inline]
pub(crate) fn use_uniform_epf(distance: f32) -> bool {
    distance >= 2.0
}

#[inline]
pub(crate) fn use_uniform_epf_for(tuning: LossyTuning, distance: f32) -> bool {
    if tuning == LossyTuning::Ssim2 && ssim2_knobs().uniform_epf_all_d {
        true
    } else {
        use_uniform_epf(distance)
    }
}

#[inline]
fn is_eligible(enc: &VarDctEncoder, has_extras: bool) -> bool {
    enc.lossy_tuning != LossyTuning::Standard
        && enc.effort >= 8
        && enc.profile.decoding_speed_tier == 0
        && !enc.profile.quant_weights_libjxl
        && !enc.profile.dct_pass_order_libjxl
        && !enc.resolved_improvements.dc_encode_libjxl_parity
        && (enc.adaptive_rdo
            || enc.lossy_tuning == LossyTuning::AdaptiveRdo
            || (!enc.use_lf_frame && !enc.has_progressive_ac()))
        && enc.upsampling == 1
        && !enc.is_grayscale
        && !enc.bit_depth_16
        && enc.source_bit_depth.is_none()
        && enc.bits_per_sample_override.is_none_or(|bits| bits == 8)
        && !enc.error_diffusion
        && !has_extras
        && !enc.color_encoding.as_ref().is_some_and(|ce| {
            matches!(
                ce.transfer_function,
                TransferFunction::Pq | TransferFunction::Hlg
            )
        })
}

/// Apply pre-encode gaborish and adaptive DC smoothing switches.
/// Forces `enc.lossy_tuning = LossyTuning::Standard` on any ineligible route.
pub(crate) fn apply_encoder_switches(enc: &mut VarDctEncoder, has_extras: bool) {
    if !is_eligible(enc, has_extras) {
        enc.lossy_tuning = LossyTuning::Standard;
        return;
    }
    enc.enable_gaborish = enc.lossy_tuning == LossyTuning::Ssim2 && ssim2_knobs().enable_gaborish;
    enc.enable_adaptive_gaborish = false;
    if enc.lossy_tuning == LossyTuning::Ssim2 && ssim2_knobs().disable_dc_smooth {
        enc.resolved_improvements.dc_adaptive_smoothing = false;
    } else if use_dc_adaptive_smoothing_for(enc.lossy_tuning, enc.distance) {
        enc.resolved_improvements.dc_adaptive_smoothing = true;
    }
    if enc.lossy_tuning == LossyTuning::Ssim2 && ssim2_knobs().dc_nl_wp && enc.distance < 2.0 {
        enc.profile.extra_dc_precision = 1;
    }
}

/// Resolve active [`TuningPolicy`] once per encode (`None` = byte-identical standard behavior).
#[inline]
pub(crate) fn resolve_tuning(
    enc: &VarDctEncoder,
    extras: &[VardctExtra<'_>],
) -> Option<TuningPolicy> {
    if !is_eligible(enc, !extras.is_empty()) {
        return None;
    }
    Some(TuningPolicy {
        tuning: enc.lossy_tuning,
        effort: enc.effort,
        ac_rdoq: AcRdoqConfig {
            lambda: ac_rdoq_lambda_for(enc.lossy_tuning, enc.distance),
        },
    })
}

/// Apply large-transform entropy multiplier scaling in-place.
pub(crate) fn apply_entropy_mul(table: &mut EntropyMulTable) {
    table.dct16x8 *= 0.80;
    table.dct16x16 *= 0.80;
    table.dct16x32 *= 0.72;
    table.dct32x32 *= 0.72;
    table.dct64x32 *= 0.72;
    table.dct64x64 *= 0.72;
}

/// Apply SSIM2-specific entropy multiplier & channel loss scaling in-place.
pub(crate) fn apply_ssim2_ac_table(table: &mut EntropyMulTable) {
    let k = ssim2_knobs();
    table.dct16x8 *= k.ent_mul_16x8;
    table.dct16x16 *= k.ent_mul_16x16;
    table.dct16x32 *= k.ent_mul_32x16;
    table.dct32x32 *= k.ent_mul_32x32;
    table.dct64x32 *= k.ent_mul_64;
    table.dct64x64 *= k.ent_mul_64;
    if k.ac_x_loss_scale != 1.0 {
        table.channel_loss_mul[0] *= (k.ac_x_loss_scale as f64).powi(8);
    }
    if k.ac_b_loss_scale != 1.0 {
        table.channel_loss_mul[2] *= (k.ac_b_loss_scale as f64).powi(8);
    }
}

/// Apply tuning adjustments to [`DistanceParams`] (EPF cap/sigma, `b_qm_scale`, custom DC quant).
pub(crate) fn apply_dc_and_epf_params(
    enc: &VarDctEncoder,
    policy: Option<TuningPolicy>,
    params: &mut DistanceParams,
) -> Result<()> {
    let Some(cfg) = policy else {
        return Ok(());
    };

    if enc.epf_level_override.is_none() {
        if cfg.tuning == LossyTuning::Ssim2 && enc.distance < ssim2_knobs().epf_disable_below {
            params.epf_iters = 0;
        } else if enc.distance < 2.0 {
            params.epf_iters = params.epf_iters.min(1);
        } else {
            params.epf_iters = params.epf_iters.min(2);
        }
    }

    if params.epf_iters > 0
        && let Some(raw_sigma) = cfg.epf_sigma_override(enc.distance)
    {
        params.epf_sigma = Some(raw_sigma.f16_roundtripped()?);
    }

    if let Some(b_qm) = cfg.b_qm_scale_override() {
        params.b_qm_scale = b_qm;
    }

    if cfg.tuning == LossyTuning::Ssim2 {
        let k = ssim2_knobs();
        if let Some(x_qm) = k.x_qm_scale {
            params.x_qm_scale = x_qm;
        }
        if enc.distance >= k.chroma_trim_min_d {
            params.x_qm_scale = params.x_qm_scale.min(3);
            params.b_qm_scale = params.b_qm_scale.min(2);
        }
        if k.use_knot_dequant {
            let (yk16, yk32, bk16, bk32) = if k.use_persize_knots {
                (k.knot_y_16, k.knot_y_32, k.knot_b_16, k.knot_b_32)
            } else {
                (k.knot_y, k.knot_y, k.knot_b, k.knot_b)
            };
            params.custom_dequant = Some(super::quant::build_ssim2_persize_knot_dequant(
                k.knot_y,
                yk16,
                yk32,
                k.knot_x,
                k.knot_b,
                bk16,
                bk32,
                k.knot_slot_scale,
                k.knot_dist_slope,
                enc.distance,
                k.mat_skip_dct64,
            ));
        } else if k.use_custom_dequant {
            params.custom_dequant = Some(super::quant::build_ssim2_custom_dequant(
                k.mat_scale,
                k.mat_tilt,
                k.mat_mid_bump,
                k.mat_large_scale,
                k.mat_large_tilt,
                k.mat_flatten_pow,
                k.mat_lf_boost,
                k.mat_hf_knee_drop,
                enc.distance,
                k.mat_dist_adapt,
                k.mat_32x8_scale,
                k.mat_skip_dct64,
            ));
        }
    }

    if let Some(net_mul) = cfg.net_dc_step_mul(enc.distance) {
        let dc_mul = (1u32 << params.extra_dc_precision) as f32;
        let mut dq_rt = [0.0f32; 3];
        let mut inv_rt = [0.0f32; 3];
        for c in 0..3 {
            let scaled = DC_QUANT[c] * net_mul[c] * dc_mul * 128.0;
            if !scaled.is_finite() || !(1e-3..=65000.0).contains(&scaled) {
                return Err(Error::InvalidInput(alloc::format!(
                    "tuning dc_quant[{c}]*128={scaled} outside safe normal F16 range"
                )));
            }
            let rt_dq = f16_roundtrip(scaled)? / 128.0;
            if !rt_dq.is_finite() || rt_dq <= 0.0 {
                return Err(Error::InvalidInput(alloc::format!(
                    "tuning f16 roundtrip produced non-positive dc_quant[{c}]={rt_dq}"
                )));
            }
            dq_rt[c] = rt_dq;
            inv_rt[c] = 1.0 / rt_dq;
        }
        params.dc_quant_custom = Some(dq_rt);
        params.inv_dc_quant = inv_rt;
    }

    Ok(())
}

/// Pure `no_std` base-2 logarithm for positive integers (exact table for `<= 16`,
/// `< 2e-6` IEEE-754 mantissa series for `>= 17`).
#[inline]
fn log2_u32(m: u32) -> f32 {
    const SMALL_LOG2: [f32; 17] = [
        0.0,
        0.0,
        1.0,
        1.584_962_5,
        2.0,
        2.321_928,
        2.584_962_5,
        2.807_355,
        3.0,
        3.169_925,
        core::f32::consts::LOG2_10,
        3.459_431_6,
        3.584_962_5,
        3.700_439_7,
        3.807_355,
        3.906_890_6,
        4.0,
    ];
    if (m as usize) < SMALL_LOG2.len() {
        SMALL_LOG2[m as usize]
    } else {
        let bits = (m as f32).to_bits();
        let exp = (((bits >> 23) & 0xff) as i32 - 127) as f32;
        let mant = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
        let t = (mant - 1.0) / (mant + 1.0);
        let t2 = t * t;
        let poly = 1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0))));
        exp + 2.885_39 * t * poly
    }
}

/// Cost-aware AC RDOQ operating on flat `(cx*8) x (cy*8)` quantized AC blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_block_flat(
    dct_coeffs: &[f32],
    weights: &[f32],
    qac_qm: f32,
    channel: usize,
    raw_strategy: u8,
    covered_blocks: usize,
    size: usize,
    flat: &mut [i32],
    cfg: AcRdoqConfig,
    nz_scratch: &mut Vec<(u16, f32, i32)>,
) {
    let strategy_code = STRATEGY_CODE_LUT[raw_strategy as usize];
    let order = super::ac_group::get_coeff_order(strategy_code);
    let scan_end = size.min(order.len());
    if scan_end <= covered_blocks {
        return;
    }

    let lambda = cfg.lambda;
    if lambda <= 0.0 {
        return;
    }
    nz_scratch.clear();

    for (k, &pos_u32) in order[covered_blocks..scan_end].iter().enumerate() {
        let scan_k = covered_blocks + k;
        let idx = pos_u32 as usize;
        let q0 = flat[idx];
        if q0 == 0 {
            continue;
        }

        let val = (1.0_f32 / weights[idx]) * qac_qm * dct_coeffs[idx];
        let e0 = val - adjust_quant_bias(q0, channel);
        let abs_q0 = q0.unsigned_abs();
        let q1 = if q0 > 0 { q0 - 1 } else { q0 + 1 };
        let e1 = val - adjust_quant_bias(q1, channel);
        let delta_d = e1 * e1 - e0 * e0;

        let delta_r = if abs_q0 == 1 {
            2.9_f32
        } else {
            2.0_f32 * (log2_u32(abs_q0) - log2_u32(abs_q0 - 1))
        };

        let q_sel = if delta_d < lambda * delta_r {
            flat[idx] = q1;
            q1
        } else {
            q0
        };
        if q_sel != 0 {
            nz_scratch.push((scan_k as u16, val, q_sel));
        }
    }

    let m = nz_scratch.len();
    if m > 0 {
        let mut suffix_gain = 0.0_f32;
        let mut best_gain = 0.0_f32;
        let mut best_keep = m;

        for j in (0..m).rev() {
            let (k_u16, val_j, q_j) = nz_scratch[j];
            let k_j = k_u16 as usize;
            let zeros_before = if j == 0 {
                k_j - covered_blocks
            } else {
                k_j - (nz_scratch[j - 1].0 as usize) - 1
            };

            let err_keep = val_j - adjust_quant_bias(q_j, channel);
            let delta_d = val_j * val_j - err_keep * err_keep;
            let token_bits = 3.2_f32 + 2.0_f32 * log2_u32(q_j.unsigned_abs());
            let zero_run_bits = 0.85_f32 * (zeros_before as f32);
            let all_zero_bonus = if j == 0 { 2.0_f32 } else { 0.0_f32 };
            let delta_r = token_bits + zero_run_bits + all_zero_bonus;

            suffix_gain += lambda * delta_r - delta_d;
            if suffix_gain > best_gain {
                best_gain = suffix_gain;
                best_keep = j;
            }
        }

        if best_keep < m {
            for &(k_u16, _, _) in &nz_scratch[best_keep..m] {
                let idx = order[k_u16 as usize] as usize;
                flat[idx] = 0;
            }
        }
    }
}
