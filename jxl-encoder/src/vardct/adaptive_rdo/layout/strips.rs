// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use alloc::vec::Vec;

#[cfg(test)]
use super::super::super::ac_strategy::RAW_STRATEGY_DCT4X4;
use super::super::super::ac_strategy::{
    AcStrategyMap, RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT8X16, RAW_STRATEGY_DCT8X32,
    RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT32X8,
};
use super::super::super::common::DC_GROUP_DIM_IN_BLOCKS;
use super::super::super::quant::{CustomDequantTables, matrix_slot_mask};
use super::super::layout_cost::RATE_LAMBDA;
use super::{BlockRegion, fine_pair};
use crate::bit_writer::BitWriter;
use crate::error::{Result, check_stop};

const STRIP_BIAS: f32 = 1.1;

#[derive(Default)]
pub(super) struct Plan {
    gain_bits: f32,
    strips: Vec<(usize, usize, u8)>,
}

impl Plan {
    pub(super) fn add_region(
        &mut self,
        layout: &AcStrategyMap,
        rect: BlockRegion,
        fine: &[fine_pair::Proposal],
        mut cost: impl FnMut(usize, usize, u8) -> f32,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<()> {
        for y in (rect.y..rect.y + rect.h.saturating_sub(3)).step_by(4) {
            check_stop(stop)?;
            for x in (rect.x..rect.x + rect.w.saturating_sub(3)).step_by(4) {
                self.tile(layout, x, y, fine, &mut cost)?;
            }
        }
        Ok(())
    }

    pub(super) fn apply(
        &self,
        layout: &mut AcStrategyMap,
        matrices: Option<&CustomDequantTables>,
    ) -> Result<()> {
        if self.strips.is_empty() {
            return Ok(());
        }
        let single_dc_group = layout.xsize_blocks <= DC_GROUP_DIM_IN_BLOCKS
            && layout.ysize_blocks <= DC_GROUP_DIM_IN_BLOCKS;
        let fee = if let Some(matrices) = matrices.filter(|_| single_dc_group) {
            let strip_slot = matrix_slot_mask(RAW_STRATEGY_DCT32X8);
            let mut before = BitWriter::new();
            let mut after = BitWriter::new();
            // A single DC group charges against all configured tables here.
            // Multi-group frames account for the winners together afterwards.
            matrices.write_to_bitstream_masked(!strip_slot, &mut before)?;
            matrices.write_to_bitstream_masked(u32::MAX, &mut after)?;
            (after.bits_written() - before.bits_written()) as f32
        } else {
            0.0
        };
        self.place(layout, fee);
        Ok(())
    }

    fn tile(
        &mut self,
        layout: &AcStrategyMap,
        x: usize,
        y: usize,
        fine: &[fine_pair::Proposal],
        cost: &mut impl FnMut(usize, usize, u8) -> f32,
    ) -> Result<()> {
        let mut tall = [0.0; 4];
        let mut wide = [0.0; 4];
        for i in 0..4 {
            if let Some(old) = incumbent(
                layout,
                BlockRegion {
                    x: x + i,
                    y,
                    w: 1,
                    h: 4,
                },
                fine,
                cost,
            ) {
                tall[i] = (old - STRIP_BIAS * cost(x + i, y, RAW_STRATEGY_DCT32X8)).max(0.0);
            }
            if let Some(old) = incumbent(
                layout,
                BlockRegion {
                    x,
                    y: y + i,
                    w: 4,
                    h: 1,
                },
                fine,
                cost,
            ) {
                wide[i] = (old - STRIP_BIAS * cost(x, y + i, RAW_STRATEGY_DCT8X32)).max(0.0);
            }
        }
        let tall_gain = tall.iter().sum::<f32>();
        let wide_gain = wide.iter().sum::<f32>();
        let choose_tall = tall_gain >= wide_gain;
        let chosen = if choose_tall { tall } else { wide };
        self.strips
            .try_reserve(chosen.iter().filter(|&&gain| gain > 0.0).count())?;
        for (i, gain) in chosen.into_iter().enumerate() {
            if gain > 0.0 {
                self.strips.push(if choose_tall {
                    (x + i, y, RAW_STRATEGY_DCT32X8)
                } else {
                    (x, y + i, RAW_STRATEGY_DCT8X32)
                });
            }
        }
        self.gain_bits += tall_gain.max(wide_gain) / RATE_LAMBDA;
        Ok(())
    }

    pub(super) fn place(&self, layout: &mut AcStrategyMap, table_bits: f32) {
        if self.gain_bits >= table_bits {
            for &(x, y, raw) in &self.strips {
                layout.set(x, y, raw);
            }
        }
    }
}

fn incumbent(
    layout: &AcStrategyMap,
    rect: BlockRegion,
    fine: &[fine_pair::Proposal],
    cost: &mut impl FnMut(usize, usize, u8) -> f32,
) -> Option<f32> {
    if fine_pair::overlaps_in_tile(fine, rect) {
        return None;
    }
    let BlockRegion { x, y, w, h } = rect;
    let mut covered = 0;
    let mut total = 0.0;
    for by in y..y + h {
        for bx in x..x + w {
            let raw = layout.raw_strategy(bx, by);
            if !matches!(
                raw,
                RAW_STRATEGY_DCT8 | RAW_STRATEGY_DCT8X16 | RAW_STRATEGY_DCT16X8
            ) {
                return None;
            }
            if !layout.is_first(bx, by) {
                continue;
            }
            let bw = layout.covered_blocks_x(bx, by);
            let bh = layout.covered_blocks_y(bx, by);
            if bx + bw > x + w || by + bh > y + h {
                return None;
            }
            covered += bw * bh;
            total += cost(bx, by, raw);
        }
    }
    (covered == w * h).then_some(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_rdo_strip_replaces_complete_pairs_but_checks_crossing() {
        let mut map = AcStrategyMap::new_dct8(4, 4);
        map.set(0, 0, RAW_STRATEGY_DCT16X8);
        map.set(0, 2, RAW_STRATEGY_DCT16X8);
        let mut cost = |_, _, _| 1.0;
        let rect = |x, y, w, h| BlockRegion { x, y, w, h };
        assert_eq!(incumbent(&map, rect(0, 0, 1, 4), &[], &mut cost), Some(2.0));
        assert_eq!(incumbent(&map, rect(0, 0, 4, 1), &[], &mut cost), None);
        assert_eq!(incumbent(&map, rect(0, 1, 4, 1), &[], &mut cost), None);
        map.set(1, 0, RAW_STRATEGY_DCT4X4);
        assert_eq!(incumbent(&map, rect(1, 0, 1, 4), &[], &mut cost), None);
    }

    #[test]
    fn adaptive_rdo_strip_uses_source_orientation_ties_and_whole_table_fee() {
        let mut map = AcStrategyMap::new_dct8(4, 4);
        let mut plan = Plan::default();
        plan.tile(&map, 0, 0, &[], &mut |_, _, strategy| match strategy {
            RAW_STRATEGY_DCT32X8 => 3.0,
            RAW_STRATEGY_DCT8X32 => 3.0,
            _ => 1.0,
        })
        .unwrap();
        let mut below_fee = AcStrategyMap::new_dct8(4, 4);
        let fee = plan.gain_bits;
        plan.place(&mut below_fee, fee + 1.0);
        assert_eq!(below_fee.raw_strategy(0, 0), RAW_STRATEGY_DCT8);
        plan.place(&mut map, fee);
        for x in 0..4 {
            assert_eq!(map.raw_strategy(x, 0), RAW_STRATEGY_DCT32X8);
            assert!(map.is_first(x, 0));
            assert!(!map.is_first(x, 1));
        }
    }

    #[test]
    fn a_single_dc_group_charges_for_the_strip_family_even_when_already_used() {
        let ordinary = super::super::super::chroma::Chroma {
            x_heavy: false,
            b_heavy: false,
            saturated: false,
            pair_b_fine: false,
            point_chroma: false,
            x_floor: 2,
            b_scale: 2,
        };
        let tables = super::super::super::matrices::initial_tables(4.0, ordinary).unwrap();
        let mut layout = AcStrategyMap::new_dct8(8, 4);
        layout.set(0, 0, RAW_STRATEGY_DCT32X8);
        let mut plan = Plan {
            gain_bits: 293.67377,
            strips: vec![(4, 0, RAW_STRATEGY_DCT32X8)],
        };
        plan.apply(&mut layout, Some(&tables)).unwrap();
        assert_eq!(layout.raw_strategy(4, 0), RAW_STRATEGY_DCT8);
        plan.gain_bits = 388.0;
        plan.apply(&mut layout, Some(&tables)).unwrap();
        assert_eq!(layout.raw_strategy(4, 0), RAW_STRATEGY_DCT32X8);
    }

    #[test]
    fn multiple_dc_groups_defer_the_strip_fee_to_frame_accounting() {
        let ordinary = super::super::super::chroma::Chroma {
            x_heavy: false,
            b_heavy: false,
            saturated: false,
            pair_b_fine: false,
            point_chroma: false,
            x_floor: 2,
            b_scale: 2,
        };
        let tables = super::super::super::matrices::initial_tables(4.0, ordinary).unwrap();
        let plan = Plan {
            gain_bits: 20.0,
            strips: vec![(0, 0, RAW_STRATEGY_DCT32X8)],
        };
        for (width, height) in [(257, 4), (4, 257)] {
            let mut layout = AcStrategyMap::new_dct8(width, height);
            plan.apply(&mut layout, Some(&tables)).unwrap();
            assert_eq!(layout.raw_strategy(0, 0), RAW_STRATEGY_DCT32X8);
        }
    }

    #[test]
    fn fixed_price_pilot_places_strips_before_roster_collection() {
        let mut map = AcStrategyMap::new_dct8(8, 4);
        let mut plan = Plan::default();
        plan.add_region(
            &map,
            BlockRegion {
                x: 4,
                y: 0,
                w: 4,
                h: 4,
            },
            &[],
            |_, _, strategy| match strategy {
                RAW_STRATEGY_DCT32X8 => 3.0,
                RAW_STRATEGY_DCT8X32 => 5.0,
                _ => 1.0,
            },
            None,
        )
        .unwrap();
        plan.apply(&mut map, None).unwrap();
        for x in 0..4 {
            assert_eq!(map.raw_strategy(x, 0), RAW_STRATEGY_DCT8);
        }
        for x in 4..8 {
            assert_eq!(map.raw_strategy(x, 0), RAW_STRATEGY_DCT32X8);
            assert!(!map.is_first(x, 1));
        }
    }
}
