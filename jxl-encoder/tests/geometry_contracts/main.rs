//! Shared integration harness; select a former target with `<module>::`.
//! Sources retain their paths, feature gates, fixtures and assertions.

#[cfg(feature = "__expert")]
#[path = "../support/decoded_extras.rs"]
mod decoded_extras;
#[cfg(feature = "__expert")]
#[path = "../support/decoded_frames.rs"]
mod decoded_frames;
#[path = "../support/decoder_level.rs"]
mod decoder_level;
#[cfg(feature = "__expert")]
#[path = "../support/encoder_policies.rs"]
mod encoder_policies;
#[cfg(feature = "__expert")]
#[path = "../support/frame_level_helpers.rs"]
mod frame_level_helpers;
#[cfg(feature = "__expert")]
#[path = "../support/pfm.rs"]
mod pfm;

#[path = "../animation_clock_contract.rs"]
mod animation_clock_contract;
#[path = "../animation_contract.rs"]
mod animation_contract;
#[path = "../animation_crop_reference_contract.rs"]
mod animation_crop_reference_contract;
#[path = "../animation_delta_candidate_contract.rs"]
mod animation_delta_candidate_contract;
#[path = "../animation_level_contract.rs"]
mod animation_level_contract;
#[path = "../animation_resampling_contract.rs"]
mod animation_resampling_contract;
#[path = "../animation_zero_area_contract.rs"]
mod animation_zero_area_contract;
#[path = "../container_policy_contract.rs"]
mod container_policy_contract;
#[path = "../extra_metadata_contract.rs"]
mod extra_metadata_contract;
#[path = "../frame_header_contract.rs"]
mod frame_header_contract;
#[path = "../frame_level_auxiliary_contract.rs"]
mod frame_level_auxiliary_contract;
#[path = "../frame_level_delta_contract.rs"]
mod frame_level_delta_contract;
#[path = "../lossless_config_limits_contract.rs"]
mod lossless_config_limits_contract;
#[path = "../modular_width_level_contract.rs"]
mod modular_width_level_contract;
#[path = "../progressive_ac_contract.rs"]
mod progressive_ac_contract;
#[path = "../progressive_dispatch.rs"]
mod progressive_dispatch;
#[path = "../request_cancellation.rs"]
mod request_cancellation;
#[path = "../shifted_extra_edges.rs"]
mod shifted_extra_edges;
#[path = "../spline_admission_contract.rs"]
mod spline_admission_contract;
#[path = "../squeeze_contract.rs"]
mod squeeze_contract;
#[path = "../squeeze_count_matrix.rs"]
mod squeeze_count_matrix;
#[path = "../squeeze_f32_routes.rs"]
mod squeeze_f32_routes;
#[path = "../squeeze_group_geometry.rs"]
mod squeeze_group_geometry;
#[path = "../squeeze_layouts.rs"]
mod squeeze_layouts;
#[path = "../squeeze_lf_count.rs"]
mod squeeze_lf_count;
#[path = "../squeeze_reference.rs"]
mod squeeze_reference;
