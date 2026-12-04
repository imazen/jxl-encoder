//! Shared integration harness; select a former target with `<module>::`.
//! Sources retain their paths, feature gates, fixtures and assertions.

#[cfg(any(feature = "__expert", feature = "__external_metric"))]
#[path = "../../examples/distance_targeting_probe/decode.rs"]
mod decode;
#[cfg(feature = "__expert")]
#[path = "../support/decoded_extras.rs"]
mod decoded_extras;
#[cfg(feature = "__expert")]
#[path = "../support/decoded_frames.rs"]
mod decoded_frames;
#[cfg(feature = "__expert")]
#[path = "../support/encoder_policies.rs"]
mod encoder_policies;
#[cfg(feature = "__expert")]
#[path = "../support/icc_contract.rs"]
mod icc_contract;
#[cfg(feature = "__expert")]
#[path = "../support/pfm.rs"]
mod pfm;

#[path = "../black_profile_contract.rs"]
mod black_profile_contract;
#[path = "../cmyk_animation_layers_contract.rs"]
mod cmyk_animation_layers_contract;
#[path = "../cmyk_prepared_contract.rs"]
mod cmyk_prepared_contract;
#[path = "../cmyk_source_contract.rs"]
mod cmyk_source_contract;
#[path = "../color_profile_contract.rs"]
mod color_profile_contract;
#[path = "../gain_map_color_contract.rs"]
mod gain_map_color_contract;
#[path = "../gain_map_duplicate_contract.rs"]
mod gain_map_duplicate_contract;
#[path = "../icc_tag_contract.rs"]
mod icc_tag_contract;
#[path = "../jpeg_sampling_contract.rs"]
mod jpeg_sampling_contract;
#[path = "../lf_caller_contract.rs"]
mod lf_caller_contract;
#[path = "../metric_color_domain.rs"]
mod metric_color_domain;
#[path = "../progressive_cmyk_contract.rs"]
mod progressive_cmyk_contract;
#[path = "../request_rate_control_patch_contract.rs"]
mod request_rate_control_patch_contract;
#[path = "../source_color_contract.rs"]
mod source_color_contract;
#[path = "../tc17_normalization_contract.rs"]
mod tc17_normalization_contract;
