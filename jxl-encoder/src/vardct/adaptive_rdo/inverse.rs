// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use crate::vardct::ac_strategy::{
    RAW_STRATEGY_AFV0, RAW_STRATEGY_AFV3, RAW_STRATEGY_DCT4X4, RAW_STRATEGY_DCT4X8,
    RAW_STRATEGY_DCT8X4, apply_idct_for_strategy,
};
use crate::vardct::encoder::VarDctEncoder;
use std::sync::OnceLock;

pub(in crate::vardct) fn inverse(raw: u8, size: (usize, usize), src: &[f32], dst: &mut [f32]) {
    let n = size.0 * size.1;
    match raw {
        RAW_STRATEGY_DCT4X4
        | RAW_STRATEGY_DCT4X8
        | RAW_STRATEGY_DCT8X4
        | RAW_STRATEGY_AFV0..=RAW_STRATEGY_AFV3 => {
            for (out, row) in dst.iter_mut().zip(small_inverse(raw).chunks_exact(n)) {
                *out = row.iter().zip(src).map(|(&f, &v)| f * v).sum();
            }
        }
        _ => apply_idct_for_strategy(raw, src, dst, false),
    }
}

pub(in crate::vardct) fn small_inverse(raw: u8) -> &'static [f32] {
    static MATRICES: [OnceLock<Vec<f32>>; 27] = [const { OnceLock::new() }; 27];
    MATRICES[raw as usize].get_or_init(|| {
        let mut forward = [[0.0f32; 64]; 64];
        let mut impulse = [0.0f32; 64];
        for (pixel, row) in forward.iter_mut().enumerate() {
            impulse[pixel] = 1.0;
            VarDctEncoder::apply_dct(&impulse, 8, 0, 0, raw, row, false);
            impulse[pixel] = 0.0;
        }
        let inv_norm: [f64; 64] = core::array::from_fn(|k| {
            let norm: f64 = forward.iter().map(|row| f64::from(row[k]).powi(2)).sum();
            norm.recip()
        });
        forward
            .into_iter()
            .flat_map(|row| {
                core::array::from_fn::<_, 64, _>(|k| (f64::from(row[k]) * inv_norm[k]) as f32)
            })
            .collect()
    })
}
