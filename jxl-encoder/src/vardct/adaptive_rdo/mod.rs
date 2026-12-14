// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Initial XYB conversion, adaptive quantization, coefficient layout, and
//! entropy-policy seed machinery for the adaptive RDO operating point.

#![allow(clippy::too_many_arguments)]
pub(super) mod ac_quant;
mod aq;
#[cfg(feature = "adaptive-rdo")]
pub(super) mod rdoq;
#[cfg(all(
    feature = "std",
    feature = "ssim2-loop",
    feature = "__internal_recon_hook"
))]
pub(super) use aq::aggregate as aggregate_quant;
mod cfl;
mod chroma;
#[cfg(feature = "adaptive-rdo")]
pub(super) mod clip_continuation;
#[cfg(feature = "adaptive-rdo-polish")]
pub(super) use chroma::polish_area_budget;
pub(super) mod dc_correlation;
pub(super) mod dc_lattice;
pub(super) mod dc_policy;
pub(super) mod dc_price;
#[cfg(feature = "adaptive-rdo")]
pub(super) mod dc_rounding;
pub(super) mod dc_smoothing;
#[cfg(feature = "adaptive-rdo")]
pub(super) mod dc_tree_compact;
#[cfg(feature = "adaptive-rdo")]
pub(super) mod epf_fit;
#[cfg(feature = "adaptive-rdo")]
pub(super) mod inverse;
pub(super) mod layout;
mod layout_cost;
#[cfg(feature = "adaptive-rdo")]
pub(super) mod llf;
#[cfg(feature = "adaptive-rdo-polish")]
pub(super) mod ma_metadata;
mod matrices;
mod opsin;
pub(in crate::vardct) mod policy;
mod reconstruction;
pub(super) mod x_dc;

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::ac_strategy::AcStrategyMap;
use super::chroma_from_luma::CflMap;
use super::frame::DistanceParams;
use crate::budget::MemoryBudget;
pub(super) use opsin::Opsin;

use super::quant::DC_QUANT;
use crate::error::{Error, Result};
use crate::f16::{f16_bits_to_f32, f32_to_f16_bits};

pub(super) fn install(distance: f32, params: &mut super::frame::DistanceParams) -> Result<()> {
    let [
        _,
        global,
        dc,
        scale,
        scale_dc,
        x_qm,
        epf,
        epf0,
        _,
        _,
        _,
        x,
        y,
        b,
    ] = distance_words(distance)?;
    params.global_scale = global as i32;
    params.quant_dc = dc as i32;
    params.scale = f32::from_bits(scale);
    params.inv_scale = params.scale.recip();
    params.scale_dc = f32::from_bits(scale_dc);
    params.fixed_quantizer = true;
    params.x_qm_scale = x_qm;
    params.epf_iters = epf;
    params.extra_dc_precision = 0;
    let steps = [x, y, b].map(|word| f16_bits_to_f32(word as u16) / 128.0);
    params.dc_quant_custom = Some(steps);
    params.inv_dc_quant = steps.map(f32::recip);
    params.epf_sigma = if epf0 == 0 {
        None
    } else {
        let sigma = super::epf::EpfSigmaParams::default();
        let [quant, pass0, pass2, border] = [
            sigma.quant_mul,
            f32::from_bits(epf0),
            sigma.pass2_sigma_scale,
            sigma.border_sad_mul,
        ];
        let wire = |v| nearest_half(v).map(f16_bits_to_f32);
        Some(super::epf::EpfSigmaParams {
            quant_mul: wire(quant)?,
            pass0_sigma_scale: wire(pass0)?,
            pass2_sigma_scale: wire(pass2)?,
            border_sad_mul: wire(border)?,
        })
    };
    Ok(())
}

/// Frame-local policy fixed before the adaptive AC field and color tiles.
#[derive(Clone, Copy)]
pub(super) struct InitialQuantization {
    chroma: chroma::Chroma,
}

impl InitialQuantization {
    pub(super) fn prepare(
        image: Opsin<'_>,
        params: &mut DistanceParams,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        let chroma = chroma::Chroma::classify(image, params.distance, params.x_qm_scale, stop)?;
        chroma.apply_scales(params);
        params.custom_dequant = Some(matrices::initial_tables(params.distance, chroma)?);
        Ok(Self { chroma })
    }

    pub(super) fn apply(
        self,
        image: Opsin<'_>,
        params: &DistanceParams,
        quant: &mut [f32],
        masking: &mut [f32],
        budget: Option<&Arc<MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Vec<u8>> {
        let raw = aq::initial_field(
            image,
            self.chroma,
            quant,
            params.distance,
            params.inv_scale,
            budget,
            stop,
        )?;
        // The native layout policy also accepts a separate masking input.
        // Keep it anchored to the quant field that entered that policy.
        for (mask, &q) in masking.iter_mut().zip(quant.iter()) {
            *mask = 1.0 / (q + 0.001);
        }
        Ok(raw)
    }

    pub(super) fn x_heavy(self) -> bool {
        self.chroma.x_heavy
    }
}

pub(super) fn apply_layout_quant(
    layout: &AcStrategyMap,
    quant: &mut [u8],
    floats: &mut [f32],
    params: &DistanceParams,
) {
    aq::apply_layout(layout, quant, floats, params.distance, params.scale);
}

pub(super) fn initial_cfl(
    opsin: Opsin<'_>,
    quant: &[u8],
    params: &DistanceParams,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<CflMap> {
    cfl::initial(
        cfl::Frame {
            opsin,
            quant,
            params,
        },
        budget,
        stop,
    )
}

pub(super) fn refit_cfl(
    opsin: Opsin<'_>,
    quant: &[u8],
    params: &DistanceParams,
    layout: &AcStrategyMap,
    map: CflMap,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<CflMap> {
    cfl::fit(
        cfl::Frame {
            opsin,
            quant,
            params,
        },
        Some(layout),
        map,
        budget,
        stop,
    )
}

#[inline(always)]
fn horizontal_sum(values: [f32; 8]) -> f32 {
    values.iter().sum()
}

/// Unfused multiply-add, so adaptive decisions are identical on every target.
#[inline(always)]
pub(super) fn madd(a: f32, b: f32, c: f32) -> f32 {
    a * b + c
}

/// Resolve a private study override for the native ExtraSlow research path.
/// The complete polish feature defaults to the measured source policy.
#[cfg(all(
    feature = "std",
    feature = "ssim2-loop",
    feature = "__internal_recon_hook"
))]
pub(in crate::vardct) fn study_arm(
    key: &str,
) -> Option<std::borrow::Cow<'static, std::ffi::OsStr>> {
    use std::{borrow::Cow, ffi::OsStr};
    std::env::var_os(key).map(Cow::Owned).or_else(|| {
        if !cfg!(feature = "adaptive-rdo-polish")
            || std::env::var_os("IMAZEN_JXLRDO_ADAPTIVE_PROFILE").as_deref()
                == Some("seed-v1".as_ref())
        {
            return None;
        }
        let default = match key {
            "IMAZEN_JXLRDO_ADAPTIVE_128" => "source-priced-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_CFL" => "source-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_CLIP" => "source-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_DC_POLISH" => "source-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_DC_REFIT" => "source-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_HF" => "joint-source-map-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_LF" => "source-exhaustive-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_LF_TREE" => "source-raced-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_MATRICES" => "source-default-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_MA_META" => "source-parts-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_QF" => "prefilter-source-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_QF_JUDGE" => "cross-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_QF_PROBES" => "cross-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_QF_TILES" => "source-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_QM" => "source-priced-v1",
            "IMAZEN_JXLRDO_ADAPTIVE_SMALL" => "source-roster-v2",
            _ => return None,
        };
        Some(Cow::Borrowed(OsStr::new(default)))
    })
}

fn low_quality_position(distance: f32) -> f32 {
    ((distance - 8.0) / 7.0).clamp(0.0, 1.0)
}

fn dc_strength(distance: f32) -> f32 {
    let refine = if distance <= 3.0 {
        1.35
    } else if distance >= 5.0 {
        1.0
    } else {
        madd(1.0 - 1.35, (distance - 3.0) * 0.5, 1.35)
    };
    let effective = (2.9 * (distance / 2.9).powf(0.57)).clamp(0.5 * distance, distance);
    let low_quality = madd(low_quality_position(distance), 0.7 - 1.0, 1.0);
    (1.12 / effective).min(50.0) * refine * low_quality
}

fn luma_step(distance: f32) -> f32 {
    let position = if distance <= 1.25 || distance >= 5.0 {
        0.0
    } else if distance < 1.75 {
        (distance - 1.25) / 0.5
    } else if distance <= 4.25 {
        1.0
    } else {
        (5.0 - distance) / 0.75
    };
    madd(position, 1.15 - 1.0, 1.0)
}

/// The pinned reference dispatches to F16C round-to-nearest-even for these weights.
/// The existing libjxl-compatible packer gives the adjacent lower half.
fn nearest_half(value: f32) -> Result<u16> {
    let low = f32_to_f16_bits(value)?;
    let high = low + 1;
    let low_distance = value - f16_bits_to_f32(low);
    let high_distance = f16_bits_to_f32(high) - value;
    Ok(
        if high_distance < low_distance || (high_distance == low_distance && low & 1 != 0) {
            high
        } else {
            low
        },
    )
}

/// Exact f32 and codestream words for the seed, before AQ and content choices.
pub fn distance_words(distance: f32) -> Result<[u32; 14]> {
    if !distance.is_finite() || !(0.01..=100.0).contains(&distance) {
        return Err(Error::InvalidInput(
            "distance outside the adaptive seed replay range".into(),
        ));
    }
    let qdc_fine = dc_strength(distance);
    let coarsen = luma_step(distance);
    let global = (65536.0 * 0.8 / (distance * 10.0))
        .round()
        .clamp(1.0, 32768.0) as u32;
    let scale = global as f32 / 65536.0;
    let quant_dc = ((qdc_fine / coarsen / scale + 0.5) as u32).clamp(1, 65536);
    let scale_dc = quant_dc as f32 * scale;
    let x_scale =
        2 + u32::from(distance >= 1.25) + u32::from(distance > 9.0) + u32::from(distance < 0.299);
    let low_quality = low_quality_position(distance);
    let epf0 = if distance >= 2.5 && low_quality < 0.5 {
        madd(2.0 * low_quality, 0.9 - 3.6, 3.6)
    } else {
        0.0
    };
    let epf = if epf0 != 0.0 || low_quality >= 0.5 {
        3
    } else {
        u32::from(distance >= 0.7) + u32::from(distance >= 1.5)
    };

    let growth = (dc_strength(3.5) / qdc_fine).max(1.0);
    let multipliers = [
        2.0 * growth.powf(-0.25) / coarsen,
        1.0,
        growth.powf(-0.5) / coarsen,
    ];
    let mut step_words = [0; 3];
    let mut wire_words = [0; 3];
    for (channel, multiplier) in multipliers.into_iter().enumerate() {
        let unit = DC_QUANT[channel] * 128.0;
        let step = f16_bits_to_f32(nearest_half(unit * multiplier)?) / unit;
        step_words[channel] = step.to_bits();
        wire_words[channel] = u32::from(nearest_half(unit * step)?);
    }
    let [x, y, b] = step_words;
    let [dx, dy, db] = wire_words;
    Ok([
        distance.to_bits(),
        global,
        quant_dc,
        scale.to_bits(),
        scale_dc.to_bits(),
        x_scale,
        epf,
        epf0.to_bits(),
        x,
        y,
        b,
        dx,
        dy,
        db,
    ])
}

#[cfg(test)]
mod leaf_property_tests;

#[cfg(test)]
mod tests {
    use super::{DistanceParams, install};

    #[test]
    fn seed_quantizer_survives_adaptive_field_refinement() {
        // Pinned reference distance parameters, then the writer-side
        // quant-field inputs that previously replaced its DC word.
        for (distance, global, dc, dc_scale_bits) in [
            (1.0, 5243, 19, 1069715584),
            (2.0, 2621, 16, 1059311616),
            (4.0, 1311, 16, 1050927104),
            (6.0, 874, 19, 1048689664),
            (8.0, 655, 22, 1046554624),
        ] {
            let mut seed = DistanceParams::compute(distance);
            install(distance, &mut seed).unwrap();
            for field in [[0.02, 0.08, 0.01, 0.03], [0.11, 0.19, 0.1, 0.13]] {
                let refined = seed.with_quant_field(&field);
                assert_eq!(refined.global_scale, global);
                assert_eq!(refined.quant_dc, dc);
                assert_eq!(refined.scale_dc.to_bits(), dc_scale_bits);
            }
        }
    }
}
