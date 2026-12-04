//! Shared integration harness; select a former target with `<module>::`.
//! Sources retain their paths, feature gates, fixtures and assertions.

#[cfg(feature = "__expert")]
#[path = "../support/alpha_samples.rs"]
mod alpha_samples;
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
#[path = "../support/pfm.rs"]
mod pfm;

#[path = "../alpha_large_multiplier_contract.rs"]
mod alpha_large_multiplier_contract;
#[path = "../alpha_squeeze_contract.rs"]
mod alpha_squeeze_contract;
#[path = "../alpha_squeeze_matrix.rs"]
mod alpha_squeeze_matrix;
#[path = "../alpha_squeeze_progressive.rs"]
mod alpha_squeeze_progressive;
#[path = "../animation_alpha_contract.rs"]
mod animation_alpha_contract;
#[path = "../animation_alpha_layers_contract.rs"]
mod animation_alpha_layers_contract;
