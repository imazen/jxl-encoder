// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Fixed-price pilot over a stratified mosaic of complete CfL tiles.

use alloc::sync::Arc;

use super::super::super::ac_strategy::{
    AcStrategyMap, RAW_STRATEGY_AFV0, RAW_STRATEGY_DCT2X2, RAW_STRATEGY_DCT4X4,
    RAW_STRATEGY_DCT4X8, RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT8X4, RAW_STRATEGY_DCT8X16,
    RAW_STRATEGY_DCT8X32, RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT16X32,
    RAW_STRATEGY_DCT32X8, RAW_STRATEGY_DCT32X16, RAW_STRATEGY_DCT32X32, RAW_STRATEGY_DCT32X64,
    RAW_STRATEGY_DCT64X32, RAW_STRATEGY_DCT64X64, RAW_STRATEGY_IDENTITY,
};
use super::super::super::chroma_from_luma::CflMap;
use super::super::super::common::{DC_GROUP_DIM, TILE_DIM_IN_BLOCKS};
use super::super::Opsin;
use super::rates::{Rates, sample_position};
use super::{BlockRegion, Search, strips};
use crate::budget::{MemoryBudget, try_alloc_vec, try_alloc_vec_f32};
use crate::error::{Result, check_stop};

const PILOT_REGIONS: usize = 96;
const PILOT_MIN_REGIONS: usize = 4;
const TILE_BLOCKS: usize = TILE_DIM_IN_BLOCKS;
const TILE_PIXELS: usize = TILE_BLOCKS * 8;
const MERGES: [u8; 9] = [
    RAW_STRATEGY_DCT8,
    RAW_STRATEGY_DCT16X8,
    RAW_STRATEGY_DCT8X16,
    RAW_STRATEGY_DCT16X16,
    RAW_STRATEGY_DCT32X16,
    RAW_STRATEGY_DCT16X32,
    RAW_STRATEGY_DCT32X32,
    RAW_STRATEGY_DCT32X8,
    RAW_STRATEGY_DCT8X32,
];
const SUB8: [u8; 7] = [
    RAW_STRATEGY_DCT4X4,
    RAW_STRATEGY_DCT4X8,
    RAW_STRATEGY_DCT8X4,
    RAW_STRATEGY_AFV0,
    RAW_STRATEGY_AFV0 + 1,
    RAW_STRATEGY_AFV0 + 2,
    RAW_STRATEGY_AFV0 + 3,
];
const FINE: [u8; 2] = [RAW_STRATEGY_IDENTITY, RAW_STRATEGY_DCT2X2];
const LARGE: [u8; 3] = [
    RAW_STRATEGY_DCT64X64,
    RAW_STRATEGY_DCT64X32,
    RAW_STRATEGY_DCT32X64,
];

pub(super) fn learn(
    source: &mut Search<'_>,
    bounds: BlockRegion,
    visible: BlockRegion,
    layout: &mut AcStrategyMap,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
) -> Result<Rates> {
    let params = source.costs.params;
    let mut strategies = [0; MERGES.len() + FINE.len() + SUB8.len() + LARGE.len()];
    let mut used = MERGES.len();
    strategies[..used].copy_from_slice(&MERGES);
    for family in [
        (params.distance <= 5.0).then_some(&FINE[..]),
        (params.distance <= 2.0).then_some(&SUB8[..]),
        (params.distance >= 1.0).then_some(&LARGE[..]),
    ]
    .into_iter()
    .flatten()
    {
        strategies[used..used + family.len()].copy_from_slice(family);
        used += family.len();
    }
    let strategies = &strategies[..used];
    let (source_cols, source_rows) = (visible.w / TILE_BLOCKS, visible.h / TILE_BLOCKS);
    let total = source_cols * source_rows;
    if total < PILOT_MIN_REGIONS {
        select_pilot(source, bounds, layout, stop)?;
        return Rates::learn(source, visible, layout, strategies, budget, stop);
    }

    let count = total.min(PILOT_REGIONS);
    let (columns, rows) = mosaic_shape(count);
    let width = columns * TILE_PIXELS;
    let height = rows * TILE_PIXELS;
    let (mut x, _x) = try_alloc_vec_f32(budget, width * height)?;
    let (mut y, _y) = try_alloc_vec_f32(budget, width * height)?;
    let (mut b, _b) = try_alloc_vec_f32(budget, width * height)?;
    let mut planes = [&mut x, &mut y, &mut b];
    let blocks = BlockRegion {
        x: 0,
        y: 0,
        w: columns * TILE_BLOCKS,
        h: rows * TILE_BLOCKS,
    };
    let (mut quant, _q) = try_alloc_vec::<u8>(budget, blocks.w * blocks.h)?;
    let mut cfl = CflMap::zeros(columns, rows);
    for cell in 0..columns * rows {
        check_stop(stop)?;
        let sampled = sample_position(cell.min(count - 1), count, total);
        let (sx, sy) = (
            bounds.x / TILE_BLOCKS + sampled % source_cols,
            bounds.y / TILE_BLOCKS + sampled / source_cols,
        );
        let (dx, dy) = (cell % columns, cell / columns);
        for (c, plane) in planes.iter_mut().enumerate() {
            for row in 0..TILE_PIXELS {
                let target = (dy * TILE_PIXELS + row) * width + dx * TILE_PIXELS;
                let origin = sx * TILE_PIXELS;
                let input = source.costs.image.row(c, sy * TILE_PIXELS + row);
                plane[target..target + TILE_PIXELS]
                    .copy_from_slice(&input[origin..origin + TILE_PIXELS]);
            }
        }
        for row in 0..TILE_BLOCKS {
            let target = (dy * TILE_BLOCKS + row) * blocks.w + dx * TILE_BLOCKS;
            let origin = (sy * TILE_BLOCKS + row) * source.width + sx * TILE_BLOCKS;
            quant[target..target + TILE_BLOCKS]
                .copy_from_slice(&source.quant[origin..origin + TILE_BLOCKS]);
        }
        cfl.ytox[cell] = source.costs.cfl.ytox_at(sx, sy);
        cfl.ytob[cell] = source.costs.cfl.ytob_at(sx, sy);
    }
    let image = Opsin::new([&x, &y, &b], width, height, width);
    let mut mosaic = Search::new(image, &quant, params, &cfl);
    let mut selection = AcStrategyMap::new_dct8(blocks.w, blocks.h);
    select_pilot(&mut mosaic, blocks, &mut selection, stop)?;
    Rates::learn(&mut mosaic, blocks, &selection, strategies, budget, stop)
}

/// Near-square tile grid for a mosaic of `count` tiles: the narrowest square
/// that holds them sets the column count, then only the rows needed remain.
fn mosaic_shape(count: usize) -> (usize, usize) {
    let side = count.isqrt();
    let columns = if side * side < count { side + 1 } else { side };
    (columns, count.div_ceil(columns))
}

fn select_pilot(
    search: &mut Search<'_>,
    region: BlockRegion,
    layout: &mut AcStrategyMap,
    stop: Option<&dyn enough::Stop>,
) -> Result<()> {
    search.select_region(region, layout, None, stop)?;
    // The coefficient pilot still places strips. Those occupancies determine
    // which DCT8 owners contribute to the learned rate normalization.
    let mut strips = strips::Plan::default();
    strips.add_region(
        layout,
        region,
        &[],
        |x, y, raw| search.evaluate(x, y, raw),
        stop,
    )?;
    let whole_frame =
        search.costs.image.width <= DC_GROUP_DIM && search.costs.image.height <= DC_GROUP_DIM;
    let matrices = whole_frame
        .then_some(search.costs.params.custom_dequant.as_deref())
        .flatten();
    strips.apply(layout, matrices)
}
