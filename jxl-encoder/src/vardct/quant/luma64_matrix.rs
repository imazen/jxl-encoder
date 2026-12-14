// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Signaled luma frequency shaping for 64-family layout candidates.

use alloc::sync::Arc;

use super::{
    CustomDequantTables, DCT32X64_BAND_PARAMS, DCT64X64_BAND_PARAMS, Mode6SlotParams, band_mult,
};
use crate::budget::MemoryBudget;
use crate::error::Result;
use crate::f16::{f16_bits_to_f32, f32_to_f16_bits};
use crate::vardct::frame::DistanceParams;

fn shape(default: &[[f64; 8]; 3], middle: f64) -> Result<Mode6SlotParams> {
    let mut f16_bits = [[0; 8]; 3];
    let mut params = [[0.0; 8]; 3];
    for c in 0..3 {
        let base = default[c][0];
        f16_bits[c][0] = f32_to_f16_bits((base / 64.0) as f32)?;
        params[c][0] = f16_bits_to_f32(f16_bits[c][0]) * 64.0;
        let mut source = base;
        let mut rounded = f64::from(params[c][0]);
        for k in 1..8 {
            source *= band_mult(default[c][k]);
            let target = if c == 1 && k <= 3 {
                source * middle
            } else {
                source
            };
            let ratio = target / rounded;
            let coded = if ratio >= 1.0 {
                ratio - 1.0
            } else {
                1.0 - 1.0 / ratio
            };
            f16_bits[c][k] = f32_to_f16_bits(coded as f32)?;
            params[c][k] = f16_bits_to_f32(f16_bits[c][k]);
            rounded *= band_mult(f64::from(params[c][k]));
        }
    }
    Ok(Mode6SlotParams {
        num_bands: 8,
        f16_bits,
        params,
    })
}

pub(in crate::vardct) fn install(
    params: &mut DistanceParams,
    budget: Option<&Arc<MemoryBudget>>,
) -> Result<()> {
    if params.custom_dequant.is_some() {
        return Ok(());
    }
    let (label, middle) = match std::env::var_os("IMAZEN_JXLRDO_LAYOUT_MATRIX").as_deref() {
        Some(s) if s == "mode6-control-v1" => ("control", 1.0),
        Some(s) if s == "low-mid-7-8-v1" => ("seven-eighths", 7.0 / 8.0),
        Some(s) if s == "low-mid-3-4-v1" => ("three-quarters", 3.0 / 4.0),
        _ => return Ok(()),
    };
    if !crate::vardct::rdo_oracle::current_rdo_objective().is_some_and(|objective| {
        let objective = objective
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        objective.mode2_enable && objective.terms.is_empty()
    }) {
        return Ok(());
    }
    let mut slots = core::array::from_fn(|_| None);
    slots[11] = Some(shape(&DCT64X64_BAND_PARAMS, middle)?);
    slots[12] = Some(shape(&DCT32X64_BAND_PARAMS, middle)?);
    // There are four 3-channel table copies per strategy (planar/packed,
    // forward/inverse), including both orientations of the 32x64 slot.
    let retained = (64 * 64 + 2 * 32 * 64) * 3 * 4 * size_of::<f32>();
    MemoryBudget::reserve_permanent_opt(budget, retained as u64)?;
    let tables = CustomDequantTables::from_slots(slots);
    if std::env::var_os("IMAZEN_JXLRDO_DC_ENTROPY_REFIT_TRACE").is_some_and(|v| v == "1") {
        eprintln!("layout_luma_matrix policy={label} slots=11,12 bands=8");
    }
    params.custom_dequant = Some(Arc::new(tables));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{DCT32X64_BAND_PARAMS, DCT64X64_BAND_PARAMS, band_mult, shape};

    #[test]
    fn signaled_64_family_shape_preserves_chroma_and_outer_luma() {
        for basis in [&DCT64X64_BAND_PARAMS, &DCT32X64_BAND_PARAMS] {
            let control = shape(basis, 1.0).unwrap();
            let trial = shape(basis, 0.75).unwrap();
            assert_eq!(trial.f16_bits[0], control.f16_bits[0]);
            assert_eq!(trial.f16_bits[2], control.f16_bits[2]);
            assert_eq!(trial.f16_bits[1][0], control.f16_bits[1][0]);
            let mut a = f64::from(control.params[1][0]);
            let mut b = f64::from(trial.params[1][0]);
            for k in 1..8 {
                a *= band_mult(f64::from(control.params[1][k]));
                b *= band_mult(f64::from(trial.params[1][k]));
                let expected = if k <= 3 { 0.75 } else { 1.0 };
                assert!((b / a - expected).abs() < 0.001);
            }
        }
    }
}
