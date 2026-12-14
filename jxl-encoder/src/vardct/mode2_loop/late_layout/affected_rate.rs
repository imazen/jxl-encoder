// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Single-pass AC group quotes for a closed transform replacement.
//!
//! With frozen entropy tables the price of an unchanged owner can change only
//! if its immediate top or left nonzero-count predictor has changed. Right and
//! bottom boundary owners therefore need a new quote along with the new cover.
//! DC and metadata keep their existing group estimators.

use super::{FrozenPrices, GroupRect, GroupTrial, PriceScratch, measure_single_transform_ac_bits};

pub(super) struct AffectedRate {
    site: GroupRect,
    outside_hf: f64,
    scratch: PriceScratch,
}

impl AffectedRate {
    pub(super) fn new(
        group: &GroupTrial,
        frozen: &FrozenPrices<'_>,
        site: GroupRect,
        initial_hf: f64,
    ) -> Self {
        let mut result = Self {
            site: GroupRect {
                x: site.x - group.rect.x,
                y: site.y - group.rect.y,
                ..site
            },
            outside_hf: 0.0,
            scratch: PriceScratch::new(),
        };
        result.outside_hf = initial_hf - result.affected_hf(group, frozen);
        result
    }

    pub(super) fn bits(&mut self, group: &GroupTrial, frozen: &FrozenPrices<'_>) -> f64 {
        group.with_aux_bits(self.hf_bits(group, frozen), frozen.entropy)
    }

    pub(super) fn hf_bits(&mut self, group: &GroupTrial, frozen: &FrozenPrices<'_>) -> f64 {
        self.outside_hf + self.affected_hf(group, frozen)
    }

    fn affected_hf(&mut self, group: &GroupTrial, frozen: &FrozenPrices<'_>) -> f64 {
        let GroupRect { x, y, w, h } = self.site;
        let end_y = y + h;
        let end_x = x + w;
        let mut bits = 0.0;
        for by in y..(end_y + 1).min(group.rect.h) {
            let row_end = if by == end_y {
                end_x
            } else {
                (end_x + 1).min(group.rect.w)
            };
            for bx in x..row_end {
                if group.layout.is_first(bx, by) {
                    bits += measure_single_transform_ac_bits(
                        &group.ac,
                        &group.nz,
                        &group.raw_nz,
                        &group.layout,
                        &group.qf,
                        bx,
                        by,
                        group.rect.w,
                        &frozen.entropy.bcm,
                        frozen.entropy.custom_orders.as_deref(),
                        frozen.entropy.used_orders,
                        frozen.prices,
                        32,
                        &mut self.scratch.tokens,
                        &mut self.scratch.coefficients,
                    );
                }
            }
        }
        bits
    }
}
