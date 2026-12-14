// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use alloc::sync::Arc;

use super::chroma::Chroma;
use crate::error::Result;
use crate::f16::f16_bits_to_f32;
#[cfg(feature = "adaptive-rdo")]
use crate::vardct::adaptive_rdo::study_arm;
use crate::vardct::quant::{
    CustomDequantTables, DCT4X8_BAND_PARAMS_LJ, DCT16X8_PARAMS, Mode6SlotParams,
    NUM_QUANT_TABLE_SLOTS,
};

const FLAT_B8_HQ: [f32; 6] = [512.0, -0.5, -0.25, 0.0, -0.25, -0.5];
const FLAT_B8_MID: [f32; 6] = [512.0, -0.13, -0.235, -0.276, -0.609, -0.339];
const SAT_B8: [f32; 6] = [512.0, 0.024, -0.517, -0.011, -0.357, -0.674];
const HUE_B8: [f32; 6] = [512.0, -1.5, -1.0, 0.0, -1.0, -2.0];

#[inline]
fn band_factor(v: f32) -> f32 {
    if v > 0.0 { 1.0 + v } else { 1.0 / (1.0 - v) }
}

fn band_parameter(ratio: f32) -> f32 {
    if ratio > 1.0 {
        ratio - 1.0
    } else {
        1.0 - 1.0 / ratio
    }
}

fn bits(value: f32) -> Result<u16> {
    super::nearest_half(value.abs()).map(|bits| bits | ((value.is_sign_negative() as u16) << 15))
}

fn round_base(row: &mut [f32], factor: f32) -> Result<()> {
    row[0] = f16_bits_to_f32(bits(row[0] * factor / 64.0)?) * 64.0;
    Ok(())
}

fn slot<const N: usize>(rows: [[f32; N]; 3]) -> Result<Mode6SlotParams> {
    let mut f16_bits = [[0; 8]; 3];
    let mut params = [[0.0; 8]; 3];
    for (c, row) in rows.iter().enumerate() {
        for (band, value) in row.iter().enumerate() {
            let inv_base = if band == 0 { 1.0 / 64.0 } else { 1.0 };
            let inv_param = bits(*value * inv_base)?;
            f16_bits[c][band] = inv_param;
            params[c][band] = f16_bits_to_f32(inv_param) / inv_base;
        }
    }
    Ok(Mode6SlotParams {
        num_bands: N,
        f16_bits,
        params,
    })
}

fn dct8(distance: f32, chroma: Chroma) -> Result<Option<Mode6SlotParams>> {
    let band = if chroma.x_heavy {
        (0.75..2.25)
            .contains(&distance)
            .then_some((HUE_B8, false, true))
    } else if chroma.point_chroma && distance < 0.3 {
        Some((FLAT_B8_HQ, false, false))
    } else if chroma.saturated && distance >= 0.3 {
        Some((SAT_B8, distance >= 4.3, true))
    } else if distance >= 1.25 {
        Some((FLAT_B8_MID, distance >= 4.3, false))
    } else if distance >= 0.3 {
        Some((FLAT_B8_HQ, false, false))
    } else {
        None
    };
    let Some((blue, coarse, chromatic)) = band else {
        return Ok(None);
    };

    let mut rows = crate::vardct::quant::DCT8_PARAMS.map(|row| row.map(|x| x as f32));
    if coarse {
        let step = 1.25f32.powf(1.0 / 5.0);
        for value in &mut rows[1][1..] {
            *value = band_parameter(band_factor(*value) * step);
        }
    }
    rows[2] = blue;
    let scales = if chromatic {
        [1.56, 1.07, 0.52]
    } else {
        [1.0, 1.0, if distance >= 2.25 { 0.62 } else { 0.65 }]
    };
    for (row, scale) in rows.iter_mut().zip(scales) {
        // The adjustment follows the first binary16 round-trip.
        round_base(row, 1.0)?;
        round_base(row, scale)?;
    }
    Ok(Some(slot(rows)?))
}

fn scaled<const N: usize>(table: [[f64; N]; 3], scale: f32) -> [[f32; N]; 3] {
    table.map(|row| {
        let mut row = row.map(|value| value as f32);
        row[0] *= scale;
        row
    })
}

fn dct16(coarse_luma: bool) -> [[f32; 7]; 3] {
    let mut rows = scaled(crate::vardct::quant::DCT16X16_PARAMS, 0.78);
    if coarse_luma {
        let taper = 0.65f32.powf(1.0 / 6.0);
        for value in &mut rows[1][1..] {
            *value = band_parameter(band_factor(*value) * taper);
        }
    }
    rows
}

/// DCT16X8/8X16 bands for the chroma-texture class: the stock table with the
/// blue first-AC falloff cut to a quarter, so B keeps its finest pair detail.
fn pair_b_fine() -> [[f32; 7]; 3] {
    let mut rows = scaled(DCT16X8_PARAMS, 1.0);
    rows[2][1] *= 0.25;
    rows
}

/// Resample the pair's (possibly wire-rounded) bands and scale for twice the area.
fn strip_bands(pair: Option<&Mode6SlotParams>) -> [[f32; 8]; 3] {
    let mut stock = DCT16X8_PARAMS.map(|row| row.map(|p| p as f32));
    // The reference's stock blue base differs slightly from the library literal.
    stock[2][0] = 506.854002029;

    core::array::from_fn(|channel| {
        let params = pair.map_or(&stock[channel][..], |pair| &pair.params[channel][..7]);
        let mut curve = [0.0; 7];
        curve[0] = params[0];
        for i in 1..7 {
            curve[i] = curve[i - 1] * band_factor(params[i]);
        }

        let nodes: [f32; 8] = core::array::from_fn(|i| {
            let pos = i as f32 * 6.0 / 7.0;
            let index = pos as usize;
            let weight = if index == 6 {
                curve[6]
            } else {
                let start = curve[index];
                (curve[index + 1] / start).powf(pos - index as f32) * start
            };
            weight * core::f32::consts::SQRT_2
        });
        core::array::from_fn(|i| {
            if i == 0 {
                nodes[0]
            } else {
                band_parameter(nodes[i] / nodes[i - 1])
            }
        })
    })
}

/// Share the wire slots with the transform costs and the writer.
pub(super) fn initial_tables(distance: f32, chroma: Chroma) -> Result<Arc<CustomDequantTables>> {
    let mut slots: [Option<Mode6SlotParams>; NUM_QUANT_TABLE_SLOTS] =
        core::array::from_fn(|_| None);
    slots[0] = dct8(distance, chroma)?;
    if !chroma.x_heavy {
        if distance >= 2.25 {
            slots[4] = Some(slot(dct16((4.3..8.0).contains(&distance)))?);
            slots[5] = Some(slot(scaled(
                crate::vardct::quant::DCT32X32_BAND_PARAMS,
                0.89,
            ))?);
            slots[8] = Some(slot(scaled(
                crate::vardct::quant::DCT16X32_BAND_PARAMS,
                1.20,
            ))?);
        }
        if chroma.pair_b_fine {
            slots[6] = Some(slot(pair_b_fine())?);
        }
    }
    slots[7] = Some(slot(strip_bands(slots[6].as_ref()))?);

    let mut small_rect = DCT4X8_BAND_PARAMS_LJ.map(|row| row.map(|p| p as f32));
    for (row, scale) in small_rect.iter_mut().zip([1.2, 1.0, 0.45]) {
        row[0] *= scale;
    }
    slots[9] = Some(slot(small_rect)?);
    let tables = CustomDequantTables::from_adaptive_slots(slots);
    #[cfg(feature = "adaptive-rdo")]
    let tables = {
        let mut tables = tables;
        if study_arm("IMAZEN_JXLRDO_ADAPTIVE_MATRICES").as_deref()
            == Some("source-default-v1".as_ref())
        {
            install_source_defaults(&mut tables);
        }
        tables
    };
    Ok(Arc::new(tables))
}

/// Keep the encoder's exact default steps while still signaling Library mode.
/// Shares the canonical ISO/IEC 18181-1 stock tables from `vardct::quant`.
#[cfg(feature = "adaptive-rdo")]
fn install_source_defaults(tables: &mut CustomDequantTables) {
    use crate::vardct::ac_strategy::{
        RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT16X8,
    };
    use crate::vardct::quant::quant_weights;
    for (slot, strategies, stock_strategy) in [
        (0, &[RAW_STRATEGY_DCT8][..], RAW_STRATEGY_DCT8 as usize),
        (
            6,
            &[RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT8X16][..],
            RAW_STRATEGY_DCT16X8 as usize,
        ),
    ] {
        if tables.slots[slot].is_some() {
            continue;
        }
        let steps: [&[f32]; 3] = core::array::from_fn(|c| quant_weights(stock_strategy, c));
        let inverse = steps.map(|plane| {
            let mut inverse = Vec::with_capacity(plane.len());
            inverse.push(0.0);
            inverse.extend(plane[1..].iter().map(|v| v.recip()));
            inverse
        });
        let full_steps = steps.concat();
        let full_inverse = inverse.concat();
        for &strategy in strategies {
            let strategy = strategy as usize;
            tables.quant_w[strategy] = steps.map(|plane| Some(plane.to_vec()));
            tables.dequant_w[strategy] = inverse.clone().map(Some);
            tables.quant_w_full[strategy] = Some(full_steps.clone());
            tables.dequant_w_full[strategy] = Some(full_inverse.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORDINARY: Chroma = Chroma {
        x_heavy: false,
        b_heavy: false,
        saturated: false,
        pair_b_fine: false,
        point_chroma: false,
        x_floor: 2,
        b_scale: 2,
    };

    #[cfg(feature = "adaptive-rdo")]
    #[test]
    fn source_default_tables_preserve_wire_mode_and_stock_step_bits() {
        let mut tables = (*initial_tables(1.0, ORDINARY).unwrap()).clone();
        let before = tables.quant_weights(0, 1).to_vec();
        install_source_defaults(&mut tables);
        assert!(tables.slots[6].is_none());
        assert_eq!(before, tables.quant_weights(0, 1));
        for raw in [1, 2] {
            for c in 0..3 {
                let steps = crate::vardct::quant::quant_weights(1, c);
                assert_eq!(tables.quant_weights(raw, c), steps);
                let inverse = tables.dequant_weights(raw, c);
                assert_eq!(inverse[0].to_bits(), 0);
                assert!(
                    inverse[1..]
                        .iter()
                        .zip(&steps[1..])
                        .all(|(a, s)| { a.to_bits() == s.recip().to_bits() })
                );
                assert_eq!(&tables.quant_weights_full(raw)[c * 128..][..128], steps);
            }
        }
    }

    #[test]
    fn adaptive_rdo_rectangular_table_wire_parameters() {
        // F16 payloads of the ExtraSlow strip bands at the stock and fine-B
        // pair settings, and the 4×8 chroma refit.
        let stock = initial_tables(1.0, ORDINARY).unwrap();
        let fine_b = initial_tables(
            1.5,
            Chroma {
                pair_b_fine: true,
                ..ORDINARY
            },
        )
        .unwrap();
        assert_eq!(
            stock.slots[7].as_ref().unwrap().f16_bits,
            [
                [
                    0x5900, 0xb89b, 0xb89b, 0xb4aa, 0xb16a, 0xb16a, 0xb2a0, 0xb6a6
                ],
                [
                    0x5000, 0xb6a6, 0xb6a6, 0xb6a6, 0xb495, 0xb16a, 0xb16a, 0xb16a
                ],
                [
                    0x499a, 0xbc79, 0xb4a7, 0xb540, 0xb6a6, 0xb91b, 0xbd92, 0xc166
                ],
            ]
        );
        assert_eq!(
            fine_b.slots[7].as_ref().unwrap().f16_bits,
            [
                [
                    0x5900, 0xb89c, 0xb89c, 0xb4aa, 0xb169, 0xb169, 0xb2a0, 0xb6a6
                ],
                [
                    0x5000, 0xb6a6, 0xb6a6, 0xb6a6, 0xb495, 0xb169, 0xb169, 0xb169
                ],
                [
                    0x4999, 0xb4b2, 0xb20c, 0xb540, 0xb6a6, 0xb91b, 0xbd92, 0xc166
                ],
            ]
        );
        for tables in [&stock, &fine_b] {
            assert_eq!(
                tables.slots[9].as_ref().unwrap().f16_bits,
                [
                    [0x5127, 0xbbb4, 0xba18, 0xb93e, 0, 0, 0, 0],
                    [0x49f9, 0xbb69, 0xbbbd, 0xb475, 0, 0, 0, 0],
                    [0x436a, 0xbdd6, 0xbdcd, 0xbe56, 0, 0, 0, 0],
                ]
            );
        }
    }

    #[test]
    fn adaptive_rdo_precomputes_the_reciprocal_of_the_rounded_step() {
        let tables = initial_tables(1.0, ORDINARY).unwrap();
        for strategy in [0, 5, 6, 19, 20] {
            for channel in 0..3 {
                let steps = tables.quant_weights(strategy, channel);
                let inverse = tables.dequant_weights(strategy, channel);
                for (&step, &actual) in steps.iter().zip(inverse).skip(1) {
                    assert_eq!(actual.to_bits(), step.recip().to_bits());
                }
            }
        }
    }

    #[test]
    fn adaptive_rdo_small_rectangle_serializes_mode_four_and_repeats_rows() {
        let tables = initial_tables(1.0, ORDINARY).unwrap();
        for channel in 0..3 {
            for matrix in [
                tables.quant_weights(5, channel),
                tables.dequant_weights(5, channel),
            ] {
                assert_eq!(matrix.len(), 64);
                for pair in matrix.as_chunks::<16>().0 {
                    assert_eq!(pair[..8], pair[8..]);
                }
            }
            assert_eq!(
                tables.quant_weights(5, channel),
                tables.quant_weights(6, channel)
            );
        }

        let mut writer = crate::bit_writer::BitWriter::new();
        tables
            .write_to_bitstream_masked(1 << 9, &mut writer)
            .unwrap();
        assert_eq!(writer.bits_written(), 1 + 17 * 3 + 3 * 16 + 4 + 3 * 4 * 16);
        let bytes = writer.as_bytes();
        let read = |at: usize, count| {
            (0..count).fold(0u32, |value, i| {
                let at = at + i;
                value | (u32::from((bytes[at / 8] >> (at % 8)) & 1) << i)
            })
        };
        let mode = 1 + 9 * 3;
        assert_eq!(read(mode, 3), 4);
        for channel in 0..3 {
            assert_eq!(read(mode + 3 + channel * 16, 16), 0x3c00);
        }
        assert_eq!(read(mode + 3 + 3 * 16, 4), 3);
    }
}
