// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Price the two layout-controlled AC metadata symbols against pass 1.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::budget::{BudgetGuard, MemoryBudget};
use crate::entropy_coding::encode::{
    AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy,
};
use crate::entropy_coding::token::Token;
use crate::error::{Result, check_stop};

use super::super::ac_strategy::AcStrategyMap;
use super::super::ac_trellis::AnsCostTable;
use super::super::common::DC_GROUP_DIM_IN_BLOCKS;
use super::super::dc_coding::{NUM_AC_METADATA_CONTEXTS, ac_quant_field_token, ac_strategy_token};

/// Raster predecessor from the previous layout within one LF group.
#[derive(Clone, Copy, Default)]
struct PreviousOwner {
    code: u8,
    qf: u8,
}

impl PreviousOwner {
    fn tokens(self, code: u8, qf: u8, group_origin: bool) -> [Token; 2] {
        let code = i32::from(code);
        let left_level = if group_origin {
            code
        } else {
            i32::from(self.qf) - 1
        };
        [
            ac_strategy_token(code, i32::from(self.code)),
            ac_quant_field_token(i32::from(qf) - 1, left_level),
        ]
    }
}

/// Fixed predecessor and ANS costs keep the hierarchical objective additive.
/// Each quote uses the prior layout for its causal neighbor. The final
/// writer can re-fit its distribution and use a different metadata tree.
pub(super) struct MetadataPrices {
    previous: Vec<PreviousOwner>,
    width: usize,
    cost: AnsCostTable,
    _memory: BudgetGuard,
}

impl MetadataPrices {
    pub(super) fn new(
        layout: &AcStrategyMap,
        qf: &[u8],
        (width, height): (usize, usize),
        options: AnsBuildOptions,
        budget: Option<&Arc<MemoryBudget>>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Self> {
        let blocks = width * height;
        let memory =
            MemoryBudget::reserve_opt(budget, blocks as u64 * size_of::<PreviousOwner>() as u64)?;
        let _training_memory =
            MemoryBudget::reserve_opt(budget, blocks as u64 * 2 * size_of::<Token>() as u64)?;
        let mut previous = Vec::new();
        previous.try_reserve_exact(blocks)?;
        previous.resize(blocks, PreviousOwner::default());
        let mut group_tokens = Vec::new();
        let span = DC_GROUP_DIM_IN_BLOCKS;
        for y0 in (0..height).step_by(span) {
            for x0 in (0..width).step_by(span) {
                let mut owner = PreviousOwner::default();
                let x1 = (x0 + span).min(width);
                let y1 = (y0 + span).min(height);
                let mut tokens = Vec::new();
                tokens.try_reserve_exact(2 * (x1 - x0) * (y1 - y0))?;
                for y in y0..y1 {
                    check_stop(stop)?;
                    for x in x0..x1 {
                        let index = y * width + x;
                        previous[index] = owner;
                        if layout.is_first(x, y) {
                            let code = layout.strategy_code(x, y);
                            let qf = qf[index];
                            tokens.extend(owner.tokens(code, qf, x == x0 && y == y0));
                            owner = PreviousOwner { code, qf };
                        }
                    }
                }
                group_tokens.push(tokens);
            }
        }
        check_stop(stop)?;
        let slices: Vec<_> = group_tokens.iter().map(Vec::as_slice).collect();
        let code = build_entropy_code_ans_from_token_groups_with_strategy(
            &slices,
            NUM_AC_METADATA_CONTEXTS,
            None,
            options,
        );
        Ok(Self {
            previous,
            width,
            cost: AnsCostTable::from_ans(&code),
            _memory: memory,
        })
    }

    #[inline]
    pub(super) fn quote(&self, x: usize, y: usize, code: u8, qf: u8) -> (f64, f64) {
        let first =
            x.is_multiple_of(DC_GROUP_DIM_IN_BLOCKS) && y.is_multiple_of(DC_GROUP_DIM_IN_BLOCKS);
        let [strategy, quant] = self.previous[y * self.width + x].tokens(code, qf, first);
        (
            self.cost
                .token_bits(strategy.context() as usize, strategy.value) as f64,
            self.cost.token_bits(quant.context() as usize, quant.value) as f64,
        )
    }

    pub(super) fn quantizer_bits(&self, previous_level: i32, quantizer: u8) -> f64 {
        let token = ac_quant_field_token(i32::from(quantizer) - 1, previous_level);
        self.cost.token_bits(token.context() as usize, token.value) as f64
    }
}
