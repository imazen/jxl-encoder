//! Shared integration harness; select a former target with `<module>::`.
//! Sources retain their paths, feature gates, fixtures and assertions.

#[path = "../../examples/distance_targeting_probe/decode.rs"]
mod decode;

#[path = "../hdr_intensity.rs"]
mod hdr_intensity;
#[path = "../hdr_loop_override.rs"]
mod hdr_loop_override;
#[path = "../hdr_metadata_validation.rs"]
mod hdr_metadata_validation;
#[path = "../native_orientation.rs"]
mod native_orientation;
#[path = "../nl_dc_conformance_issue94.rs"]
mod nl_dc_conformance_issue94;
#[path = "../nl_dc_roundtrip_issue18.rs"]
mod nl_dc_roundtrip_issue18;
#[path = "../prepublish_matrix.rs"]
mod prepublish_matrix;
#[path = "../prepublish_perf_roundtrip.rs"]
mod prepublish_perf_roundtrip;
#[path = "../production_resources.rs"]
mod production_resources;
#[path = "../subsampled_metadata.rs"]
mod subsampled_metadata;
#[path = "../subsampled_odd_shapes.rs"]
mod subsampled_odd_shapes;
