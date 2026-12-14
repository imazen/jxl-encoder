// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Private measurement of the actual writer's response to bounded quantizer changes.

use super::{ac_strategy::AcStrategyMap, frame::DistanceParams};
use crate::error::{Error, Result};

const KEY: &str = "IMAZEN_JXLRDO_TERMINAL_RATE_RESEARCH";

struct Factors {
    dc: f32,
    ac: [f32; 4],
}

impl Factors {
    fn parse(raw: &str) -> Option<Self> {
        let mut fields = raw.split(',');
        let mut factors = [0.0; 5];
        for factor in &mut factors {
            let parsed = fields.next()?.parse::<f32>().ok()?;
            if !(0.5..=2.0).contains(&parsed) {
                return None;
            }
            *factor = parsed;
        }
        if fields.next().is_some() {
            return None;
        }
        let [dc, a, b, c, d] = factors;
        Some(Self {
            dc,
            ac: [a, b, c, d],
        })
    }

    fn apply(
        &self,
        strategy: &AcStrategyMap,
        quant: &mut [u8],
        float_quant: &mut [f32],
        params: &mut DistanceParams,
    ) -> [usize; 4] {
        let mut changed = [0; 4];
        let width = strategy.xsize_blocks;
        let height = strategy.ysize_blocks;
        for y in 0..height {
            for x in 0..width {
                if !strategy.is_first(x, y) {
                    continue;
                }
                let blocks_x = strategy.covered_blocks_x(x, y);
                let blocks_y = strategy.covered_blocks_y(x, y);
                // Choose a quadrant for the whole transform by its centre.
                let region = usize::from(2 * x + blocks_x >= width)
                    + 2 * usize::from(2 * y + blocks_y >= height);
                let factor = self.ac[region];
                if factor == 1.0 {
                    continue;
                }
                let index = y * width + x;
                let old = quant[index];
                let new = (f32::from(old) * factor).round().clamp(1.0, 255.0) as u8;
                if new == old || old == 0 {
                    continue;
                }
                let applied = f32::from(new) / f32::from(old);
                for row in y..y + blocks_y {
                    for col in x..x + blocks_x {
                        let i = row * width + col;
                        quant[i] = new;
                        float_quant[i] *= applied;
                    }
                }
                changed[region] += 1;
            }
        }
        if self.dc != 1.0 {
            params.quant_dc = (params.quant_dc as f32 * self.dc)
                .round()
                .clamp(1.0, 65536.0) as i32;
            params.scale_dc = params.quant_dc as f32 * params.scale;
        }
        changed
    }
}

pub(super) fn apply_from_env(
    geometry: (usize, usize),
    eligible: bool,
    strategy: &AcStrategyMap,
    quant: &mut [u8],
    float_quant: &mut [f32],
    params: &mut DistanceParams,
) -> Result<()> {
    let Some(raw) = std::env::var_os(KEY) else {
        return Ok(());
    };
    let factors = raw.to_str().and_then(Factors::parse).ok_or_else(|| {
        Error::InvalidInput(format!("{KEY} expects five multipliers in [0.5, 2]"))
    })?;
    if !eligible || strategy.xsize_blocks < 2 || strategy.ysize_blocks < 2 {
        return Err(Error::InvalidInput(format!(
            "{KEY} requires an opaque, unexpanded E12 frame"
        )));
    }
    let old_dc = params.quant_dc;
    let changed = factors.apply(strategy, quant, float_quant, params);
    eprintln!(
        "terminal-rate-research {}x{} dc {old_dc}->{} AC transforms {changed:?}",
        geometry.0, geometry.1, params.quant_dc,
    );
    Ok(())
}
const PREPARED_DC_DIR: &str = "IMAZEN_JXLRDO_PREPARED_DC_TRIALS";
const FRESH_DC_DIR: &str = "IMAZEN_JXLRDO_FRESH_DC_TRIALS";

/// Emit diagnostic candidates through the ordinary writer while the finalized
/// AC, layout, CfL ratios, and filter maps are still available.
pub(super) fn emit_prepared_dc_trials(
    encoder: &super::encoder::VarDctEncoder,
    eligible: bool,
    frame: &super::bitstream::PreparedVarDctFrame<'_>,
    float_dc: &[Vec<f32>; 3],
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    use std::io::Write as _;

    let (path, mode) = match (
        std::env::var_os(PREPARED_DC_DIR),
        std::env::var_os(FRESH_DC_DIR),
    ) {
        (Some(a), None) => (a, PREPARED_DC_DIR),
        (None, Some(b)) => (b, FRESH_DC_DIR),
        (None, None) => return Ok(()),
        (Some(_), Some(_)) => {
            return Err(Error::InvalidInput(format!(
                "{PREPARED_DC_DIR} and {FRESH_DC_DIR} must be run separately"
            )));
        }
    };
    let root = std::path::Path::new(&path);
    if !eligible || !root.is_dir() {
        return Err(Error::InvalidInput(format!(
            "{mode} needs an existing output directory and an opaque E12 SSIM2 frame"
        )));
    }
    let old_params = frame.params;
    let old_steps = old_params
        .dc_quant_custom
        .ok_or(Error::InvalidFrameHeader)?;
    let chroma_trade = mode == FRESH_DC_DIR
        && std::env::var("IMAZEN_JXLRDO_FRESH_DC_PROFILE").as_deref() == Ok("chroma-trade-v1");
    let probes: &[(&str, [f32; 3])] = if chroma_trade {
        &[
            ("y-step-112-chroma-75", [0.75, 1.12, 0.75]),
            ("y-step-130-chroma-75", [0.75, 1.30, 0.75]),
            ("y-step-130-x-50", [0.50, 1.30, 1.0]),
            ("y-step-130-b-50", [1.0, 1.30, 0.50]),
            ("y-step-155-chroma-70", [0.70, 1.55, 0.70]),
        ]
    } else if mode == FRESH_DC_DIR {
        &[
            ("original-step", [1.0, 1.0, 1.0]),
            ("y-step-112", [1.0, 1.12, 1.0]),
            ("y-step-130", [1.0, 1.30, 1.0]),
            ("y-step-155", [1.0, 1.55, 1.0]),
            ("all-step-130", [1.30, 1.30, 1.30]),
        ]
    } else {
        &[
            ("y-step-85", [1.0, 0.85, 1.0]),
            ("y-step-112", [1.0, 1.12, 1.0]),
            ("y-step-130", [1.0, 1.30, 1.0]),
            ("all-step-90", [0.90, 0.90, 0.90]),
            ("all-step-112", [1.12, 1.12, 1.12]),
            ("all-step-130", [1.30, 1.30, 1.30]),
        ]
    };
    let mut quant_dc = (*frame.quant_dc).clone();
    for &(label, multipliers) in probes {
        crate::error::check_stop(stop)?;
        let mut params = (*old_params).clone();
        let mut steps = old_steps;
        for (c, &factor) in multipliers.iter().enumerate() {
            if factor != 1.0 {
                steps[c] = crate::f16::f16_roundtrip(old_steps[c] * factor * 128.0)? / 128.0;
                if !steps[c].is_finite() || steps[c] <= 0.0 {
                    return Err(Error::InvalidFrameHeader);
                }
                params.inv_dc_quant[c] = steps[c].recip();
            }
        }
        params.dc_quant_custom = Some(steps);
        let write = |quant_dc: &[Vec<Vec<i32>>; 3], stem: &str| -> Result<()> {
            let trial = super::bitstream::PreparedVarDctFrame {
                quant_dc,
                params: &params,
                ..*frame
            };
            let data = encoder.encode_two_pass(&trial, &[], None, None, None, stop)?;
            let mut out = std::fs::File::create_new(root.join(format!("{stem}.jxl")))?;
            out.write_all(&data.data)?;
            Ok(())
        };
        if mode == FRESH_DC_DIR {
            // Source LLF remains pre-quantizer and pre-CfL. Quantize luma
            // first, then update X/B residuals against the new luma lattice.
            super::quantize_wp::requantize_dc_from_float(
                &mut quant_dc,
                float_dc,
                frame.xsize_blocks,
                frame.ysize_blocks,
                &params,
            );
            write(&quant_dc, &format!("{label}-round"))?;
            let knobs = super::tuning_policy::ssim2_knobs();
            super::quantize_wp::price_all_dc_group(
                &mut quant_dc,
                float_dc,
                frame.xsize_blocks,
                frame.ysize_blocks,
                params.inv_dc_quant,
                params.dc_cfl_factors(),
                params.scale_dc,
                params.extra_dc_precision,
                knobs.dc_y_price_lambda,
                knobs.dc_chroma_price_lambda,
            );
            write(&quant_dc, &format!("{label}-price"))?;
        } else {
            requantize_prepared_dc(frame, &params, &mut quant_dc)?;
            write(&quant_dc, label)?;
        }
    }
    Ok(())
}

fn requantize_prepared_dc(
    frame: &super::bitstream::PreparedVarDctFrame<'_>,
    params: &DistanceParams,
    output: &mut [Vec<Vec<i32>>; 3],
) -> Result<()> {
    let old = frame.params;
    // Both codestreams use the same global and extra DC scale. Include
    // their per-channel quantizer ratio and reconstruct CfL in the old
    // lattice before subtracting the new luma contribution.
    let ratio: [f64; 3] = core::array::from_fn(|c| {
        f64::from(params.inv_dc_quant[c]) / f64::from(old.inv_dc_quant[c])
    });
    let old_cfl = old.dc_cfl_factors().map(f64::from);
    let new_cfl = params.dc_cfl_factors().map(f64::from);
    let as_modular_i32 = |v: f64| {
        let rounded = v.round();
        if (f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&rounded) {
            Ok(rounded as i32)
        } else {
            Err(Error::TransformOverflow)
        }
    };
    let [out_x, out_y, out_b] = output;
    let rows = out_x.iter_mut().zip(out_y.iter_mut()).zip(out_b.iter_mut());
    for (y, ((row_x, row_y), row_b)) in rows.enumerate().take(frame.ysize_blocks) {
        let cells = row_x.iter_mut().zip(row_y.iter_mut()).zip(row_b.iter_mut());
        for (x, ((cell_x, cell_y), cell_b)) in cells.enumerate().take(frame.xsize_blocks) {
            let y_old = f64::from(frame.quant_dc[1][y][x]);
            let qy = as_modular_i32(y_old * ratio[1])?;
            *cell_y = qy;
            for (c, cell) in [(0, cell_x), (2, cell_b)] {
                let chroma = f64::from(frame.quant_dc[c][y][x]) + old_cfl[c] * y_old;
                *cell = as_modular_i32(ratio[c] * chroma - new_cfl[c] * f64::from(qy))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_out_of_range_and_incomplete_perturbations() {
        for input in ["", "1,1,1,1", "1,1,1,1,1,1", "1,1,NaN,1,1", "1,0,1,1,1"] {
            assert!(Factors::parse(input).is_none(), "{input}");
        }
    }

    #[test]
    fn adjusts_only_selected_ac_quadrants_and_updates_dc_scale() {
        let ac = AcStrategyMap::new_dct8(4, 4);
        let mut raw = vec![4; 16];
        let mut float = vec![2.0; 16];
        let mut params = DistanceParams::compute(2.0);
        let dc = params.quant_dc;
        let global = params.global_scale;
        let identity = Factors::parse("1,1,1,1,1").unwrap();
        assert_eq!(
            identity.apply(&ac, &mut raw, &mut float, &mut params),
            [0; 4]
        );
        assert_eq!(raw, vec![4; 16]);
        let factors = Factors::parse("2,1.5,0.5,1,1").unwrap();
        assert_eq!(
            factors.apply(&ac, &mut raw, &mut float, &mut params),
            [4, 4, 0, 0]
        );
        assert_eq!(raw, [6, 6, 2, 2, 6, 6, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4]);
        assert_eq!(
            float,
            [
                3., 3., 1., 1., 3., 3., 1., 1., 2., 2., 2., 2., 2., 2., 2., 2.
            ]
        );
        assert_eq!(params.quant_dc, 2 * dc);
        assert_eq!(params.scale_dc, params.scale * params.quant_dc as f32);
        assert_eq!(params.global_scale, global);
    }
}
