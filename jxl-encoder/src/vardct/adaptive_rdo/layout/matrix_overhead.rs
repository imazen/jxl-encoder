// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::super::layout_cost::RATE_LAMBDA;
use super::{
    AcStrategyMap, BlockRegion, COVERED_X, COVERED_Y, RAW_STRATEGY_DCT8, RAW_STRATEGY_DCT8X16,
    RAW_STRATEGY_DCT16X8, RAW_STRATEGY_DCT16X16, RAW_STRATEGY_DCT16X32, RAW_STRATEGY_DCT32X16,
    RAW_STRATEGY_DCT32X32, RAW_STRATEGY_DCT32X64, RAW_STRATEGY_DCT64X32, Search,
};
use crate::bit_writer::BitWriter;
use crate::error::{Result, check_stop};
use crate::vardct::quant::{
    CustomDequantTables, NUM_QUANT_TABLE_SLOTS, active_slot_mask, matrix_slot_mask,
};
use alloc::vec::Vec;

const MODES: usize = NUM_QUANT_TABLE_SLOTS * 3;
const DCT8_TABLE: u32 = 1;
const FAMILY_ORDER: [usize; 8] = [4, 5, 6, 8, 9, 12, 11, 7];
const SUBDIVISIONS: [u8; 9] = [
    RAW_STRATEGY_DCT8,
    RAW_STRATEGY_DCT16X8,
    RAW_STRATEGY_DCT8X16,
    RAW_STRATEGY_DCT16X16,
    RAW_STRATEGY_DCT32X16,
    RAW_STRATEGY_DCT16X32,
    RAW_STRATEGY_DCT32X32,
    RAW_STRATEGY_DCT64X32,
    RAW_STRATEGY_DCT32X64,
];

struct Header {
    custom: u32,
    payload: [usize; NUM_QUANT_TABLE_SLOTS],
}

impl Header {
    fn new(matrices: &CustomDequantTables) -> Result<Self> {
        let mut header = Self {
            custom: 0,
            payload: [0; NUM_QUANT_TABLE_SLOTS],
        };
        for (i, slot) in matrices.slots.iter().enumerate() {
            if slot.is_some() {
                let bit = 1 << i;
                header.custom |= bit;
                let mut wire = BitWriter::new();
                matrices.write_to_bitstream_masked(bit, &mut wire)?;
                header.payload[i] = wire.bits_written() - 1 - MODES;
            }
        }
        Ok(header)
    }

    fn bits(&self, allowed: u32) -> usize {
        let payload = self
            .payload
            .iter()
            .enumerate()
            .filter(|&(i, _)| allowed & (1 << i) != 0)
            .map(|(_, &n)| n)
            .sum::<usize>();
        1 + payload + usize::from(payload != 0) * MODES
    }
}

#[derive(Clone, Copy)]
struct Alternative {
    strategy: u8,
    table: u32,
    loss: f64,
}

struct Owner {
    bounds: BlockRegion,
    alternatives: Vec<Alternative>,
}

impl Owner {
    fn best(&self, allowed: u32) -> Option<Alternative> {
        let mut best: Option<Alternative> = None;
        for &candidate in &self.alternatives {
            if candidate.table & !allowed == 0 && best.is_none_or(|b| candidate.loss < b.loss) {
                best = Some(candidate);
            }
        }
        best
    }
}

fn choose_tables(header: &Header, used: u32, pinned: u32, owners: &[Owner]) -> u32 {
    let mut best = used;
    let mut best_cost = header.bits(used) as f64;
    let mut next = Some(header.custom);
    while let Some(allowed) = next {
        next = (allowed != 0).then(|| (allowed - 1) & header.custom);
        if pinned & !allowed != 0 {
            continue;
        }
        let mut cost = header.bits(allowed) as f64;
        for owner in owners {
            cost += owner
                .best(allowed)
                .map_or(f64::INFINITY, |candidate| candidate.loss);
            if cost >= best_cost {
                break;
            }
        }
        if cost < best_cost {
            best = allowed;
            best_cost = cost;
        }
    }
    best
}

fn aggregate(field: &[u8], pitch: usize, r: BlockRegion, distance: f32) -> u8 {
    let mut max = 0;
    let mut sum = 0;
    for y in r.y..r.y + r.h {
        let start = y * pitch + r.x;
        for &q in &field[start..start + r.w] {
            max = max.max(q);
            sum += u32::from(q);
        }
    }
    super::super::aq::aggregate(max, sum, r.w * r.h, distance)
}

fn alternatives(
    search: &mut Search<'_>,
    live: &[u8],
    bounds: BlockRegion,
    strategy: u8,
    table: u32,
    custom: u32,
) -> Result<Owner> {
    let distance = search.costs.params.distance;
    let pinned = aggregate(live, search.width, bounds, distance);
    let score = |search: &mut Search<'_>, x, y, strategy, raw| {
        f64::from(search.costs.evaluate(x, y, strategy, raw, None)) / f64::from(RATE_LAMBDA)
    };
    let incumbent = score(search, bounds.x, bounds.y, strategy, pinned);
    let mut choices = Vec::new();
    choices.try_reserve_exact(1 + SUBDIVISIONS.len())?;
    choices.push(Alternative {
        strategy,
        table,
        loss: 0.0,
    });
    for candidate in SUBDIVISIONS {
        let w = COVERED_X[candidate as usize];
        let h = COVERED_Y[candidate as usize];
        if w > bounds.w
            || h > bounds.h
            || (w * h >= bounds.w * bounds.h && candidate != RAW_STRATEGY_DCT8)
        {
            continue;
        }
        let mut loss = 0.0;
        for y in (bounds.y..bounds.y + bounds.h).step_by(h) {
            for x in (bounds.x..bounds.x + bounds.w).step_by(w) {
                let raw = if bounds.w * bounds.h == 1 {
                    pinned
                } else {
                    search.group_quant(x, y, w, h)
                };
                loss += score(search, x, y, candidate, raw);
            }
        }
        if loss.is_finite() && incumbent.is_finite() {
            choices.push(Alternative {
                strategy: candidate,
                table: matrix_slot_mask(candidate) & custom,
                loss: (loss - incumbent).max(0.0),
            });
        }
    }
    Ok(Owner {
        bounds,
        alternatives: choices,
    })
}

pub(super) fn apply(
    search: &mut Search<'_>,
    layout: &mut AcStrategyMap,
    quant: &mut [u8],
    floats: &mut [f32],
    stop: Option<&dyn enough::Stop>,
) -> Result<u32> {
    let Some(matrices) = search.costs.params.custom_dequant.as_deref() else {
        return Ok(0);
    };
    let header = Header::new(matrices)?;
    let used = active_slot_mask(layout) & header.custom;
    if used & !DCT8_TABLE == 0 {
        return Ok(header.custom & !used);
    }

    // This pass prices seed transforms through 64 pixels. Pin any other
    // active slot so that an unexamined owner cannot be removed on paper.
    let reducible = FAMILY_ORDER.iter().fold(0u32, |mask, &i| mask | (1 << i));
    let mut pinned = used & !reducible;
    let mut owners = Vec::new();
    for i in FAMILY_ORDER {
        let payload = header.payload[i];
        let bit = 1 << i;
        if used & bit == 0 {
            continue;
        }
        let begin = owners.len();
        let mut family_loss = 0.0;
        'family: for y in 0..layout.ysize_blocks {
            check_stop(stop)?;
            for x in 0..layout.xsize_blocks {
                if !layout.is_first(x, y) {
                    continue;
                }
                let raw = layout.raw_strategy(x, y);
                if matrix_slot_mask(raw) != bit {
                    continue;
                }
                let bounds = BlockRegion {
                    x,
                    y,
                    w: COVERED_X[raw as usize],
                    h: COVERED_Y[raw as usize],
                };
                let owner = alternatives(search, quant, bounds, raw, bit, header.custom)?;
                family_loss += owner.alternatives[1..]
                    .iter()
                    .map(|a| a.loss)
                    .fold(f64::INFINITY, f64::min);
                if family_loss > (payload + MODES) as f64 {
                    pinned |= bit;
                    owners.truncate(begin);
                    break 'family;
                }
                owners.try_reserve(1)?;
                owners.push(owner);
            }
        }
    }

    let allowed = choose_tables(&header, used, pinned, &owners);
    if allowed == used {
        return Ok(header.custom & !used);
    }
    for owner in owners {
        check_stop(stop)?;
        let chosen = owner
            .best(allowed)
            .expect("admitted matrix subset")
            .strategy;
        if chosen == owner.alternatives[0].strategy {
            continue;
        }
        let bounds = owner.bounds;
        let w = COVERED_X[chosen as usize];
        let h = COVERED_Y[chosen as usize];
        for y in (bounds.y..bounds.y + bounds.h).step_by(h) {
            for x in (bounds.x..bounds.x + bounds.w).step_by(w) {
                layout.set(x, y, chosen);
                if bounds.w * bounds.h > 1 {
                    let q = search.group_quant(x, y, w, h);
                    for row in y..y + h {
                        let start = row * search.width + x;
                        quant[start..start + w].fill(q);
                        floats[start..start + w].fill(f32::from(q) * search.costs.params.scale);
                    }
                }
            }
        }
    }
    Ok(header.custom & !active_slot_mask(layout))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_table_fee_prices_the_fallback_and_remains_stable_on_ties() {
        let mut header = Header {
            custom: 0b111,
            payload: [0; NUM_QUANT_TABLE_SLOTS],
        };
        header.payload[..3].copy_from_slice(&[80, 140, 90]);
        let region = |loss| Owner {
            bounds: BlockRegion {
                x: 0,
                y: 0,
                w: 2,
                h: 2,
            },
            alternatives: vec![
                Alternative {
                    strategy: RAW_STRATEGY_DCT16X16,
                    table: 0b010,
                    loss: 0.0,
                },
                Alternative {
                    strategy: RAW_STRATEGY_DCT8,
                    table: 0b001,
                    loss,
                },
                Alternative {
                    strategy: RAW_STRATEGY_DCT8X16,
                    table: 0b100,
                    loss: 5.0,
                },
            ],
        };
        assert_eq!(choose_tables(&header, 0b010, 0, &[region(100.0)]), 0b100);
        assert_eq!(choose_tables(&header, 0b011, 0b001, &[region(30.0)]), 0b001);
        header.payload[2] = 200;
        assert_eq!(
            choose_tables(&header, 0b011, 0b001, &[region(140.0)]),
            0b011
        );
    }
}
