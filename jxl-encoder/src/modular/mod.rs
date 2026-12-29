// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Modular encoding for JPEG XL.
//!
//! The modular mode encodes images using prediction and entropy coding,
//! without DCT transforms. This is the primary mode for lossless encoding.

pub(crate) mod channel;
pub(crate) mod encode;
mod encode_primitives;
mod encode_transforms;
pub(crate) mod encode_tree;
// Float-sample packing (imazen/jxl-encoder#109). `float_to_int_sample` is the
// production f32 path (`ModularImage::from_float_native`).
// `int_to_float_sample` and `is_valid_float_format` are the decoder-side
// inverse and the format validator: both are exercised by this module's golden
// vectors, and the validator becomes load-bearing when #95 lifts
// `with_bits_per_sample` past 16 and arbitrary widths become reachable.
#[allow(dead_code)]
pub(crate) mod float_pack;
pub(crate) mod frame;
pub(crate) mod fuzz_safety;
pub(crate) mod inline_add_sample;
pub(crate) mod inline_dedup_table;
pub(crate) mod lossy;
pub(crate) mod lossy_multi_group;
pub(crate) mod lossy_tree;
mod lz77_keep_best;
// Strict `EncoderStrategy::Libjxl` adaptive MA-tree learner — a line-level
// port of libjxl `enc_ma.cc`/`enc_encoding.cc` used only by the strict path.
pub(crate) mod ma_libjxl;
pub(crate) mod palette;
pub(crate) mod predictor;
pub(crate) mod predictor_prune;
mod prefix_rle;
pub(crate) mod quantize;
pub(crate) mod rct;
pub(crate) mod section;
pub(crate) mod squeeze;
pub(crate) mod tree;
pub(crate) mod tree_learn;
pub(crate) mod tree_learn_split;
#[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
pub(crate) mod tree_revisit;
#[cfg(all(
    feature = "std",
    feature = "ssim2-loop",
    feature = "__internal_recon_hook"
))]
pub(crate) mod tree_trellis;

// #76 (0.4.0): every re-export below except `RctType` is crate-internal
// (`pub(crate) use`). `RctType` is the one modular type on the supported
// surface — `LosslessConfig::with_rct_type` takes it, and the crate root
// re-exports it. The 207 pub item lines this module used to leak
// (GlobalModularState, ModularImage, FrameEncoder, the tree/predictor
// machinery, the section writers) are implementation detail; the
// `GlobalModularState` variant-field semver break from
// docs/RELEASE_SEMVER_0.3.1_to_0.3.2.md dies here.
pub(crate) use channel::Channel;
pub(crate) use predictor::Predictor;
pub use rct::RctType;

#[cfg(all(test, feature = "__expert", feature = "std"))]
mod forced_wp_tests;

#[cfg(all(test, feature = "__expert", feature = "std"))]
mod reference_property_contract;

#[cfg(all(test, feature = "__expert", feature = "std"))]
mod delta_palette_contract;

#[cfg(all(test, feature = "corpus-tests"))]
mod lz77_keep_best_tests;

#[cfg(all(test, feature = "__expert", feature = "std"))]
pub(crate) use crate::contract_decoded_frames;

#[cfg(all(test, feature = "__expert", feature = "std"))]
use crate::contract_pfm;
