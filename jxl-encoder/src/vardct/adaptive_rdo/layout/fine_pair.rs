// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Joint reconstruction prices for splitting a two-block VarDCT owner.

use super::super::Opsin;
use super::super::layout_cost::RATE_LAMBDA;
use super::super::madd;
use super::super::reconstruction::{METADATA_BITS, Recon, lambda};
use super::{
    AcStrategyMap, BlockRegion, RAW_STRATEGY_DCT2X2, RAW_STRATEGY_DCT8, RAW_STRATEGY_IDENTITY,
};
use crate::bit_writer::BitWriter;
use crate::entropy_coding::encode::build_entropy_code;
use crate::error::Result;
use crate::vardct::chroma_from_luma::CflMap;
use crate::vardct::dc_coding::{NUM_DC_CONTEXTS, collect_ac_metadata_tokens_region};
use crate::vardct::dc_tree_learn::AcMetaTreeKind;

pub(super) const STRATEGIES: [u8; 3] = [
    RAW_STRATEGY_DCT8,
    RAW_STRATEGY_IDENTITY,
    RAW_STRATEGY_DCT2X2,
];
pub(super) const CHANNEL_WEIGHTS: [f32; 3] = [0.30, 1.0, 0.28];
const BOUNDARY_WEIGHT: f32 = 32.0;
const EXTRA_BITS: f32 = 8.0;

#[derive(Clone, Copy)]
pub(super) struct Seam {
    pub(super) energy: f32,
    pub(super) peak: f32,
}

struct Boundary {
    gradients: [[f32; 8]; 3],
    floor: f32,
    across_columns: bool,
}

impl Boundary {
    fn new(image: Opsin<'_>, owner: BlockRegion, distance: f32) -> Self {
        let across_columns = owner.w == 2;
        let px = owner.x * 8;
        let py = owner.y * 8;
        let plane = |c, dy: usize, dx: usize| {
            image.row(c, (py + dy).min(image.height - 1))[(px + dx).min(image.width - 1)]
        };
        let gradients = core::array::from_fn(|c| {
            core::array::from_fn(|i| {
                if across_columns {
                    (plane(c, i, 8) - plane(c, i, 7)).abs()
                } else {
                    (plane(c, 8, i) - plane(c, 7, i)).abs()
                }
            })
        });
        let mix = ((distance - 1.9) / 0.1).clamp(0.0, 1.0);
        Self {
            gradients,
            floor: distance * madd(mix, 0.0045 - 0.0015, 0.0015),
            across_columns,
        }
    }

    fn compare(&self, difference: impl Fn(usize, usize) -> f32) -> Seam {
        let mut result = Seam {
            energy: 0.0,
            peak: 0.0,
        };
        for (c, &weight) in CHANNEL_WEIGHTS.iter().enumerate() {
            let mut energy = 0.0;
            for (i, &gradient) in self.gradients[c].iter().enumerate() {
                let excess = (difference(c, i).abs() - 0.5 * gradient - self.floor).max(0.0);
                energy = madd(excess, excess, energy);
                result.peak = result.peak.max(weight * excess * excess);
            }
            result.energy += weight * energy;
        }
        result
    }

    fn merged(&self, errors: &[[f32; 128]; 3]) -> Seam {
        self.compare(|c, i| {
            let edge = if self.across_columns {
                i * 16 + 8
            } else {
                64 + i
            };
            let gap = if self.across_columns { 1 } else { 8 };
            errors[c][edge] - errors[c][edge - gap]
        })
    }

    fn tiled(&self, first: &[[f32; 64]; 3], second: &[[f32; 64]; 3]) -> Seam {
        self.compare(|c, i| {
            if self.across_columns {
                second[c][i * 8] - first[c][i * 8 + 7]
            } else {
                second[c][i] - first[c][56 + i]
            }
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Arm {
    pub(super) cost: Recon,
    pub(super) error: [[f32; 64]; 3],
}

pub(super) struct Proposal {
    pub(super) region: BlockRegion,
    pub(super) merge: u8,
    pub(super) merge_quant: u8,
    pub(super) fine: [u8; 2],
    pub(super) benefit: f32,
}

impl Proposal {
    fn sites(&self) -> [(usize, usize); 2] {
        let BlockRegion { x, y, w, h } = self.region;
        [(x, y), (x + w - 1, y + h - 1)]
    }

    pub(super) fn install(&self, layout: &mut AcStrategyMap) {
        for ((x, y), strategy) in self.sites().into_iter().zip(self.fine) {
            layout.set(x, y, strategy);
        }
    }

    pub(super) fn overlaps(&self, region: BlockRegion) -> bool {
        let a = self.region;
        a.x < region.x + region.w
            && region.x < a.x + a.w
            && a.y < region.y + region.h
            && region.y < a.y + a.h
    }
}

/// The selector appends proposals one aligned tile at a time. Strip and
/// retile queries lie wholly inside one tile.
pub(super) fn overlaps_in_tile(proposals: &[Proposal], region: BlockRegion) -> bool {
    let tile = |r: BlockRegion| (r.y / 8, r.x / 8);
    let key = tile(region);
    let first = proposals.partition_point(|p| tile(p.region) < key);
    proposals[first..]
        .iter()
        .take_while(|p| tile(p.region) == key)
        .any(|p| p.overlaps(region))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn admit(
    layout: &mut AcStrategyMap,
    priced: &mut [u8],
    quant: &mut [u8],
    floats: &mut [f32],
    scale: f32,
    cfl: &CflMap,
    group: BlockRegion,
    proposals: &[Proposal],
    distance: f32,
) -> Result<()> {
    let pitch = layout.xsize_blocks;
    let price = |layout: &AcStrategyMap, quant: &[u8]| -> Result<usize> {
        let tokens = collect_ac_metadata_tokens_region(
            group.w,
            group.h,
            quant,
            pitch,
            group.x,
            group.y,
            cfl,
            layout,
            None,
            AcMetaTreeKind::AcMeta,
        );
        let code = build_entropy_code(&tokens, NUM_DC_CONTEXTS);
        let mut wire = BitWriter::new();
        code.write_tokens_owned(&tokens, None, &mut wire)?;
        Ok(wire.bits_written())
    };
    let with = price(layout, priced)?;
    let mut saved = alloc::vec::Vec::new();
    saved.try_reserve_exact(proposals.len())?;
    for proposal in proposals {
        let slots = proposal.sites().map(|(x, y)| y * pitch + x);
        saved.push(slots.map(|i| priced[i]));
        for i in slots {
            priced[i] = proposal.merge_quant;
        }
        layout.set(proposal.region.x, proposal.region.y, proposal.merge);
    }
    let without = price(layout, priced)?;
    let gain = proposals.iter().map(|p| p.benefit).sum::<f32>();
    let retained = gain > fine_lambda(distance) * with.saturating_sub(without) as f32;
    for (proposal, old_quant) in proposals.iter().zip(saved) {
        if retained {
            proposal.install(layout);
            for ((x, y), old) in proposal.sites().into_iter().zip(old_quant) {
                priced[y * pitch + x] = old;
            }
        } else {
            for (x, y) in proposal.sites() {
                let i = y * pitch + x;
                quant[i] = proposal.merge_quant;
                floats[i] = f32::from(proposal.merge_quant) * scale;
            }
        }
    }
    Ok(())
}

pub(super) fn fine_lambda(distance: f32) -> f32 {
    lambda(distance).max(RATE_LAMBDA)
}

fn rd(cost: Recon, lambda: f32, extra_bits: f32) -> f32 {
    madd(
        lambda,
        cost.rate + METADATA_BITS + extra_bits,
        cost.distortion,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn choose(
    owner: BlockRegion,
    image: Opsin<'_>,
    distance: f32,
    merged: Recon,
    merged_error: &[[f32; 128]; 3],
    build_arms: impl FnOnce() -> [[Arm; 3]; 2],
    installed: [Recon; 2],
) -> Option<([u8; 2], f32)> {
    let seam = Boundary::new(image, owner, distance);
    let merged_seam = seam.merged(merged_error);
    if merged_seam.energy <= 0.0 || merged_seam.peak <= 0.0 {
        return None;
    }
    let arms = build_arms();
    let lambda = fine_lambda(distance);
    let merged_joint = madd(BOUNDARY_WEIGHT, merged_seam.energy, rd(merged, lambda, 0.0));
    let tiled_rd = rd(arms[0][0].cost, lambda, 0.0) + rd(arms[1][0].cost, lambda, 0.0);
    let tiled_joint = madd(
        BOUNDARY_WEIGHT,
        seam.tiled(&arms[0][0].error, &arms[1][0].error).energy,
        tiled_rd,
    );
    let child_rd = installed
        .into_iter()
        .zip(&arms)
        .map(|(cost, tile)| rd(cost, lambda, 0.0).min(rd(tile[0].cost, lambda, 0.0)))
        .sum::<f32>();
    let mut best = None;
    let mut best_joint = tiled_joint.min(merged_joint).min(child_rd);
    // The first tile is the least significant digit in ExtraSlow's search.
    for second in 0..3 {
        for first in 0..3 {
            let selection = [first, second];
            let fine = usize::from(first != 0) + usize::from(second != 0);
            if fine == 0 {
                continue;
            }
            let a = &arms[0][first];
            let b = &arms[1][second];
            let cost = rd(a.cost, lambda, if first == 0 { 0.0 } else { EXTRA_BITS })
                + rd(b.cost, lambda, if second == 0 { 0.0 } else { EXTRA_BITS });
            if cost > madd(lambda * EXTRA_BITS, fine as f32, tiled_rd) {
                continue;
            }
            let stats = seam.tiled(&a.error, &b.error);
            let joint = madd(BOUNDARY_WEIGHT, stats.energy, cost);
            if joint < best_joint
                && stats.energy < merged_seam.energy
                && stats.peak < merged_seam.peak
            {
                best_joint = joint;
                best = Some(selection.map(|index| STRATEGIES[index]));
            }
        }
    }
    best.map(|selection| (selection, merged_joint - best_joint))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seam_prices_agree_for_joined_and_split_error_planes() {
        let src = [0.0f32; 16 * 16];
        let image = Opsin::new([&src; 3], 16, 16, 16);
        for (w, h) in [(2, 1), (1, 2)] {
            let seam = Boundary::new(image, BlockRegion { x: 0, y: 0, w, h }, 1.0);
            let mut merged = [[0.0; 128]; 3];
            let mut other = [[0.0; 64]; 3];
            for i in 0..8 {
                let j = if w == 2 { i * 16 + 8 } else { 64 + i };
                let k = if w == 2 { i * 8 } else { i };
                merged[1][j] = 0.0115;
                other[1][k] = 0.0115;
            }
            let a = seam.merged(&merged);
            let b = seam.tiled(&[[0.0; 64]; 3], &other);
            assert_eq!(a.energy.to_bits(), b.energy.to_bits());
            assert_eq!(a.peak.to_bits(), b.peak.to_bits());
            assert!((a.energy - 0.0008).abs() < 1e-8);
            assert!((a.peak - 0.0001).abs() < 1e-8);
        }
    }

    #[test]
    fn joint_score_can_keep_one_fine_child_on_either_axis() {
        let src = [0.0f32; 16 * 16];
        let image = Opsin::new([&src; 3], 16, 16, 16);
        let cost = |distortion| Recon {
            distortion,
            rate: 0.0,
        };
        for (w, h) in [(2, 1), (1, 2)] {
            let owner = BlockRegion { x: 0, y: 0, w, h };
            let merged_error = {
                let mut planes = [[0.0; 128]; 3];
                for i in 0..8 {
                    let j = if w == 2 { i * 16 + 8 } else { 64 + i };
                    planes[1][j] = 0.08;
                }
                planes
            };
            let picks = choose(
                owner,
                image,
                1.0,
                cost(4.0),
                &merged_error,
                || {
                    let mut arms = [[Arm {
                        cost: cost(1.0),
                        error: [[0.0; 64]; 3],
                    }; 3]; 2];
                    arms[0][1].cost = cost(0.0);
                    for i in 0..8 {
                        let j = if w == 2 { i * 8 + 7 } else { 56 + i };
                        arms[0][0].error[1][j] = 0.08;
                    }
                    arms
                },
                [cost(1.0); 2],
            );
            assert_eq!(
                picks.map(|(grid, _)| grid),
                Some([RAW_STRATEGY_IDENTITY, RAW_STRATEGY_DCT8])
            );
        }
    }

    #[test]
    fn rejected_metadata_gate_restores_the_merged_owner_and_quantizer() {
        use super::super::RAW_STRATEGY_DCT8X16;

        let group = BlockRegion {
            x: 0,
            y: 0,
            w: 2,
            h: 1,
        };
        let proposal = Proposal {
            region: group,
            merge: RAW_STRATEGY_DCT8X16,
            merge_quant: 9,
            fine: [RAW_STRATEGY_IDENTITY, RAW_STRATEGY_DCT8],
            benefit: 0.0,
        };
        let mut layout = AcStrategyMap::new_dct8(2, 1);
        proposal.install(&mut layout);
        let mut quant = [7, 8];
        let mut floats = [0.875, 1.0];
        let mut priced = quant;
        admit(
            &mut layout,
            &mut priced,
            &mut quant,
            &mut floats,
            0.125,
            &CflMap::zeros(1, 1),
            group,
            &[proposal],
            1.0,
        )
        .unwrap();
        assert_eq!(layout.raw_strategy(0, 0), RAW_STRATEGY_DCT8X16);
        assert!(!layout.is_first(1, 0));
        assert_eq!(quant, [9; 2]);
        assert_eq!(floats, [1.125; 2]);
    }
}
