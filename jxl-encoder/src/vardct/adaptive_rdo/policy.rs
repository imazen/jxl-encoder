// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Typed internal operating-point policies for VarDCT seed replay and closed-loop RDO.
//!
//! Parameterizes candidate rosters, pass budgets, entropy rate models, and judge
//! metrics as explicit private values so Adaptive-family operating points
//! (`UltraFast`..`ExtraSlow`) and native frontier variants share one pipeline
//! without env-string sprawl or public API churn.

use super::dc_policy::Policy as DcPolicy;

/// Named Adaptive-family operating tiers plus the minimal seed-only baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::vardct) enum PresetTier {
    SeedOnly,
    UltraFast,
    Fastest,
    Fast,
    Medium,
    MediumSlow,
    Slow,
    ExtraSlow,
}

/// AC transform candidate roster enabled for an operating point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::vardct) struct CandidateRoster {
    pub square_merges: bool,
    pub merge_32: bool,
    pub rectangles: bool,
    pub dct64: bool,
    pub dct128: bool,
    pub fine_mosaic: bool,
    pub strips: bool,
    pub layout_retile: bool,
    pub layout_crossing: bool,
    pub matrix_overhead: bool,
}

/// RDO quantization method for AC coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::vardct) enum RdoqMode {
    None,
    Beam,
    Trellis,
}

/// Pass and search work budgets for an operating point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::vardct) struct PassBudgets {
    pub qf_refine: bool,
    pub rdoq: RdoqMode,
    pub coeff_orders: bool,
    pub joint_hf_race: bool,
    pub closed_loop_qf: bool,
    pub closed_loop_layout: bool,
    pub coef_polish: bool,
    pub dc_polish: bool,
    pub dc_refit: bool,
    pub epf_fit: bool,
    pub chroma_policy: bool,
    pub clip_continuation: bool,
}

/// Modular MA tree learning budget for VarDCT DC + AC metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::vardct) enum MaDcBudget {
    /// Fixed pruned WP DC tree only (no MA tree learning).
    None,
    /// Compact 63-node DC / 15-node metadata MA trial.
    XLite,
    /// Medium 127-node DC / 31-node metadata MA trial.
    Lite,
    /// Full ExtraSlow 799-node DC / 127-node metadata MA trial.
    Full,
}

/// Entropy pricing, clustering, and header serialization policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::vardct) struct RateModelPolicy {
    pub learned_pilot_rate: bool,
    pub ans_exhaustive: bool,
    pub fast_ans: bool,
    pub ma_dc_budget: MaDcBudget,
    pub source_partition: bool,
    pub context_map_runs: bool,
    pub source_context_map: bool,
    /// Reference Adaptive Viterbi context-map run smoothing after AC
    /// tables settle, guarded by exact serialized header + payload bits.
    pub smooth_context_map: bool,
    /// Reference Adaptive 1-bit `all_default = 1` marker when the
    /// settled `BlockCtxMap` equals the format's default 15-context map.
    pub spec_default_bcm_marker: bool,
    /// Reference Adaptive pruned small DC/AC-metadata tree when
    /// `total_dc_pixels < 16384`.
    pub prune_small_dc_tree: bool,
    /// Reference Adaptive `COARSE_SHIFT = 3` ANS
    /// clustering cost model (prices cluster merges at shift-3 header+data
    /// cost without greedy rebalances or full-precision overcharging).
    pub coarse_ans_clustering: bool,
    pub paired_ans_sections: bool,
}

/// Multi-metric optimization target for closed-loop RDO stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::vardct) enum MetricTarget {
    /// Balanced SSIMULACRA2 primary ranker + ColorVideoVDP display-aware veto
    /// (prevents single-metric overfitting on either SSIM2 or CVVDP).
    BalancedSsim2Cvvdp,
    /// Pure SSIMULACRA2 targeting (skips secondary veto build & judging).
    Ssim2Only,
    /// Stronger ColorVideoVDP display-aware targeting (tighter CVVDP veto weight).
    CvvdpFocus,
}

/// Viewing environment preset for ColorVideoVDP judging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::vardct) enum DisplayTarget {
    MacbookPro16,
    Standard4k,
    StandardFhd,
}

/// Perceptual metric and veto configuration for closed-loop stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::vardct) struct MetricPolicy {
    pub target: MetricTarget,
    pub display: DisplayTarget,
    pub ssim2_ranker: bool,
    pub cvvdp_veto: bool,
    pub polish_slopes: bool,
    pub dc_policy: Option<DcPolicy>,
}

impl MetricPolicy {
    /// Multiplier applied to secondary veto slopes for cross-metric balance.
    #[allow(dead_code)]
    pub(in crate::vardct) const fn veto_scale(self) -> f32 {
        match self.target {
            MetricTarget::BalancedSsim2Cvvdp => 1.0,
            MetricTarget::Ssim2Only => 0.0,
            MetricTarget::CvvdpFocus => 1.35,
        }
    }

    /// Alias preserved for existing CVVDP-veto callers.
    #[allow(dead_code)]
    pub(in crate::vardct) const fn cvvdp_veto_scale(self) -> f32 {
        self.veto_scale()
    }

    /// Whether any secondary cross-metric veto is active.
    #[allow(dead_code)]
    pub(in crate::vardct) const fn has_veto(self) -> bool {
        self.cvvdp_veto && self.veto_scale() > 0.0
    }
}

/// Complete typed private operating policy for one VarDCT encode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::vardct) struct OperatingPolicy {
    pub tier: PresetTier,
    pub candidates: CandidateRoster,
    pub budgets: PassBudgets,
    pub rate_model: RateModelPolicy,
    pub metric: MetricPolicy,
}

impl OperatingPolicy {
    /// Construct the typed policy corresponding to a Adaptive-family tier.
    #[allow(dead_code)]
    pub(in crate::vardct) const fn for_tier(tier: PresetTier) -> Self {
        match tier {
            PresetTier::SeedOnly => Self {
                tier,
                candidates: CandidateRoster {
                    square_merges: true,
                    merge_32: true,
                    rectangles: true,
                    dct64: true,
                    dct128: false,
                    fine_mosaic: true,
                    strips: true,
                    layout_retile: false,
                    layout_crossing: false,
                    matrix_overhead: true,
                },
                budgets: PassBudgets {
                    qf_refine: true,
                    rdoq: RdoqMode::None,
                    coeff_orders: false,
                    joint_hf_race: false,
                    closed_loop_qf: false,
                    closed_loop_layout: false,
                    coef_polish: false,
                    dc_polish: false,
                    dc_refit: false,
                    epf_fit: false,
                    chroma_policy: true,
                    clip_continuation: false,
                },
                rate_model: RateModelPolicy {
                    learned_pilot_rate: true,
                    ans_exhaustive: false,
                    fast_ans: false,
                    ma_dc_budget: MaDcBudget::Full,
                    source_partition: false,
                    context_map_runs: false,
                    source_context_map: false,
                    smooth_context_map: false,
                    spec_default_bcm_marker: false,
                    prune_small_dc_tree: false,
                    coarse_ans_clustering: false,
                    paired_ans_sections: true,
                },
                metric: MetricPolicy {
                    target: MetricTarget::BalancedSsim2Cvvdp,
                    display: DisplayTarget::MacbookPro16,
                    ssim2_ranker: false,
                    cvvdp_veto: false,
                    polish_slopes: false,
                    dc_policy: None,
                },
            },
            PresetTier::UltraFast => Self {
                tier,
                candidates: CandidateRoster {
                    square_merges: false,
                    merge_32: false,
                    rectangles: false,
                    dct64: false,
                    dct128: false,
                    fine_mosaic: false,
                    strips: false,
                    layout_retile: false,
                    layout_crossing: false,
                    matrix_overhead: false,
                },
                budgets: PassBudgets {
                    qf_refine: false,
                    rdoq: RdoqMode::None,
                    coeff_orders: false,
                    joint_hf_race: false,
                    closed_loop_qf: false,
                    closed_loop_layout: false,
                    coef_polish: false,
                    dc_polish: false,
                    dc_refit: false,
                    epf_fit: false,
                    chroma_policy: false,
                    clip_continuation: false,
                },
                rate_model: RateModelPolicy {
                    learned_pilot_rate: false,
                    ans_exhaustive: false,
                    fast_ans: true,
                    ma_dc_budget: MaDcBudget::None,
                    source_partition: false,
                    context_map_runs: false,
                    source_context_map: false,
                    smooth_context_map: false,
                    spec_default_bcm_marker: true,
                    prune_small_dc_tree: true,
                    coarse_ans_clustering: true,
                    paired_ans_sections: true,
                },
                metric: MetricPolicy {
                    target: MetricTarget::BalancedSsim2Cvvdp,
                    display: DisplayTarget::MacbookPro16,
                    ssim2_ranker: false,
                    cvvdp_veto: false,
                    polish_slopes: false,
                    dc_policy: None,
                },
            },
            PresetTier::Fastest => Self {
                tier,
                candidates: CandidateRoster {
                    square_merges: true,
                    merge_32: true,
                    ..Self::for_tier(PresetTier::UltraFast).candidates
                },
                ..Self::for_tier(PresetTier::UltraFast)
            },
            PresetTier::Fast => Self {
                tier,
                candidates: CandidateRoster {
                    rectangles: true,
                    layout_crossing: true,
                    ..Self::for_tier(PresetTier::Fastest).candidates
                },
                budgets: PassBudgets {
                    coeff_orders: true,
                    ..Self::for_tier(PresetTier::Fastest).budgets
                },
                rate_model: RateModelPolicy {
                    fast_ans: false,
                    ma_dc_budget: MaDcBudget::None,
                    context_map_runs: true,
                    coarse_ans_clustering: false,
                    ..Self::for_tier(PresetTier::Fastest).rate_model
                },
                metric: MetricPolicy {
                    dc_policy: Some(DcPolicy::Control),
                    ..Self::for_tier(PresetTier::Fastest).metric
                },
            },
            PresetTier::Medium => Self {
                tier,
                candidates: CandidateRoster {
                    fine_mosaic: true,
                    ..Self::for_tier(PresetTier::Fast).candidates
                },
                budgets: PassBudgets {
                    rdoq: RdoqMode::Beam,
                    chroma_policy: true,
                    clip_continuation: true,
                    dc_refit: true,
                    ..Self::for_tier(PresetTier::Fast).budgets
                },
                rate_model: RateModelPolicy {
                    ma_dc_budget: MaDcBudget::XLite,
                    ..Self::for_tier(PresetTier::Fast).rate_model
                },
                metric: MetricPolicy {
                    dc_policy: Some(DcPolicy::BandsLearned),
                    ..Self::for_tier(PresetTier::Fast).metric
                },
            },
            PresetTier::MediumSlow => Self {
                tier,
                candidates: CandidateRoster {
                    dct64: true,
                    strips: true,
                    layout_retile: true,
                    matrix_overhead: true,
                    ..Self::for_tier(PresetTier::Medium).candidates
                },
                budgets: PassBudgets {
                    qf_refine: true,
                    rdoq: RdoqMode::Trellis,
                    ..Self::for_tier(PresetTier::Medium).budgets
                },
                rate_model: RateModelPolicy {
                    learned_pilot_rate: true,
                    ma_dc_budget: MaDcBudget::Lite,
                    source_context_map: true,
                    smooth_context_map: true,
                    ..Self::for_tier(PresetTier::Medium).rate_model
                },
                ..Self::for_tier(PresetTier::Medium)
            },
            PresetTier::Slow => Self {
                tier,
                candidates: CandidateRoster {
                    layout_retile: true,
                    ..Self::for_tier(PresetTier::MediumSlow).candidates
                },
                budgets: PassBudgets {
                    epf_fit: true,
                    joint_hf_race: true,
                    ..Self::for_tier(PresetTier::MediumSlow).budgets
                },
                rate_model: RateModelPolicy {
                    ma_dc_budget: MaDcBudget::Full,
                    ..Self::for_tier(PresetTier::MediumSlow).rate_model
                },
                ..Self::for_tier(PresetTier::MediumSlow)
            },
            PresetTier::ExtraSlow => Self {
                tier,
                candidates: CandidateRoster {
                    dct128: true,
                    ..Self::for_tier(PresetTier::Slow).candidates
                },
                budgets: PassBudgets {
                    closed_loop_qf: true,
                    closed_loop_layout: true,
                    coef_polish: true,
                    dc_polish: true,
                    ..Self::for_tier(PresetTier::Slow).budgets
                },
                rate_model: RateModelPolicy {
                    ans_exhaustive: true,
                    ..Self::for_tier(PresetTier::Slow).rate_model
                },
                metric: MetricPolicy {
                    target: MetricTarget::BalancedSsim2Cvvdp,
                    display: DisplayTarget::MacbookPro16,
                    ssim2_ranker: true,
                    cvvdp_veto: cfg!(feature = "adaptive-rdo-cvvdp"),
                    polish_slopes: cfg!(feature = "adaptive-rdo-polish"),
                    dc_policy: Some(DcPolicy::BandsLearned),
                },
            },
        }
    }

    /// Resolve the active operating policy for a AdaptiveRdo encode.
    ///
    /// Preserves exact pinned ExtraSlow behavior by default while allowing
    /// isolated A/B evaluation of individual upstream candidates (`smooth_context_map`,
    /// `spec_default_bcm_marker`) without altering neutral defaults.
    pub(in crate::vardct) fn resolve_adaptive() -> Self {
        let base_tier = match std::env::var("IMAZEN_JXLRDO_ADAPTIVE_PROFILE").as_deref() {
            Ok("seed-v1") => PresetTier::SeedOnly,
            Ok("ultrafast-v1") => PresetTier::UltraFast,
            Ok("fastest-v1") => PresetTier::Fastest,
            Ok("fast-v1") => PresetTier::Fast,
            Ok("medium-v1") => PresetTier::Medium,
            Ok("mediumslow-v1") => PresetTier::MediumSlow,
            Ok("slow-v1") => PresetTier::Slow,
            Ok("extraslow-v1") => PresetTier::ExtraSlow,
            _ if cfg!(feature = "adaptive-rdo-polish") => PresetTier::ExtraSlow,
            _ => PresetTier::SeedOnly,
        };
        let mut policy = Self::for_tier(base_tier);
        if std::env::var_os("IMAZEN_JXLRDO_ADAPTIVE_DC").is_some() {
            policy.metric.dc_policy = DcPolicy::from_env();
        }
        if let Ok(target) = std::env::var("IMAZEN_JXLRDO_METRIC_TARGET") {
            match target.as_str() {
                "ssim2" => {
                    policy.metric.target = MetricTarget::Ssim2Only;
                    policy.metric.cvvdp_veto = false;
                }
                "cvvdp" => {
                    policy.metric.target = MetricTarget::CvvdpFocus;
                    policy.metric.cvvdp_veto = cfg!(feature = "adaptive-rdo-cvvdp");
                }
                "balanced" => {
                    policy.metric.target = MetricTarget::BalancedSsim2Cvvdp;
                    policy.metric.cvvdp_veto = cfg!(feature = "adaptive-rdo-cvvdp");
                }
                _ => {}
            }
        }
        if let Ok(display) = std::env::var("IMAZEN_JXLRDO_CVVDP_DISPLAY") {
            match display.as_str() {
                "standard_4k" => policy.metric.display = DisplayTarget::Standard4k,
                "standard_fhd" => policy.metric.display = DisplayTarget::StandardFhd,
                "macbook_pro_16" => policy.metric.display = DisplayTarget::MacbookPro16,
                _ => {}
            }
        }
        if let Ok(hf) = std::env::var("IMAZEN_JXLRDO_ADAPTIVE_HF") {
            match hf.as_str() {
                "joint-source-partition-v1" => {
                    policy.budgets.joint_hf_race = true;
                    policy.rate_model.ans_exhaustive = true;
                    policy.rate_model.source_partition = true;
                }
                "joint-source-v1" => {
                    policy.budgets.joint_hf_race = true;
                }
                "joint-exhaustive-v1" => {
                    policy.budgets.joint_hf_race = true;
                    policy.rate_model.ans_exhaustive = true;
                }
                "joint-context-runs-v1" => {
                    policy.budgets.joint_hf_race = true;
                    policy.rate_model.ans_exhaustive = true;
                    policy.rate_model.context_map_runs = true;
                }
                "joint-source-map-v1" => {
                    policy.budgets.joint_hf_race = true;
                    policy.rate_model.ans_exhaustive = true;
                    policy.rate_model.context_map_runs = true;
                    policy.rate_model.source_context_map = true;
                    policy.rate_model.smooth_context_map = false;
                    policy.rate_model.spec_default_bcm_marker = false;
                    policy.rate_model.prune_small_dc_tree = false;
                }
                "joint-source-map-smooth-v1" => {
                    policy.budgets.joint_hf_race = true;
                    policy.rate_model.ans_exhaustive = true;
                    policy.rate_model.context_map_runs = true;
                    policy.rate_model.source_context_map = true;
                    policy.rate_model.smooth_context_map = true;
                    policy.rate_model.spec_default_bcm_marker = false;
                }
                "joint-source-map-bcm1-v1" => {
                    policy.budgets.joint_hf_race = true;
                    policy.rate_model.ans_exhaustive = true;
                    policy.rate_model.context_map_runs = true;
                    policy.rate_model.source_context_map = true;
                    policy.rate_model.smooth_context_map = false;
                    policy.rate_model.spec_default_bcm_marker = true;
                }
                "joint-source-map-smooth-bcm1-v1" => {
                    policy.budgets.joint_hf_race = true;
                    policy.rate_model.ans_exhaustive = true;
                    policy.rate_model.context_map_runs = true;
                    policy.rate_model.source_context_map = true;
                    policy.rate_model.smooth_context_map = true;
                    policy.rate_model.spec_default_bcm_marker = true;
                }
                _ => {}
            }
        }
        policy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_family_tiers_are_monotonic_in_candidate_and_budget_gates() {
        let ladder = [
            PresetTier::UltraFast,
            PresetTier::Fastest,
            PresetTier::Fast,
            PresetTier::Medium,
            PresetTier::MediumSlow,
            PresetTier::Slow,
            PresetTier::ExtraSlow,
        ];
        for pair in ladder.windows(2) {
            let a = OperatingPolicy::for_tier(pair[0]);
            let b = OperatingPolicy::for_tier(pair[1]);
            assert!(!a.candidates.square_merges || b.candidates.square_merges);
            assert!(!a.candidates.merge_32 || b.candidates.merge_32);
            assert!(!a.candidates.rectangles || b.candidates.rectangles);
            assert!(!a.candidates.dct64 || b.candidates.dct64);
            assert!(!a.candidates.dct128 || b.candidates.dct128);
            assert!(!a.candidates.fine_mosaic || b.candidates.fine_mosaic);
            assert!(!a.budgets.qf_refine || b.budgets.qf_refine);
            assert!(!a.budgets.coeff_orders || b.budgets.coeff_orders);
            assert!(!a.budgets.joint_hf_race || b.budgets.joint_hf_race);
            assert!(!a.budgets.closed_loop_qf || b.budgets.closed_loop_qf);
            assert!(!a.budgets.closed_loop_layout || b.budgets.closed_loop_layout);
            assert!(!a.budgets.coef_polish || b.budgets.coef_polish);
            assert!(!a.rate_model.learned_pilot_rate || b.rate_model.learned_pilot_rate);
            assert!(!a.rate_model.source_context_map || b.rate_model.source_context_map);
            assert!(!a.candidates.layout_retile || b.candidates.layout_retile);
        }
    }

    #[test]
    fn extraslow_default_enables_verified_lossless_flags() {
        let p = OperatingPolicy::for_tier(PresetTier::ExtraSlow);
        assert!(p.candidates.dct128);
        assert!(p.budgets.closed_loop_qf);
        assert!(p.budgets.closed_loop_layout);
        assert!(p.rate_model.paired_ans_sections);
        assert!(p.rate_model.smooth_context_map);
        assert!(p.rate_model.spec_default_bcm_marker);
        assert!(p.rate_model.prune_small_dc_tree);
        assert!(!p.rate_model.coarse_ans_clustering);
        assert_eq!(p.metric.target, MetricTarget::BalancedSsim2Cvvdp);
        assert_eq!(p.metric.display, DisplayTarget::MacbookPro16);
        assert_eq!(p.metric.cvvdp_veto_scale(), 1.0);
    }

    #[test]
    fn fast_tiers_use_coarse_ans_and_mediumslow_keeps_retile() {
        let uf = OperatingPolicy::for_tier(PresetTier::UltraFast);
        let ms = OperatingPolicy::for_tier(PresetTier::MediumSlow);
        assert!(uf.rate_model.coarse_ans_clustering);
        assert!(ms.candidates.layout_retile);
        assert!(!ms.rate_model.coarse_ans_clustering);
    }
}
