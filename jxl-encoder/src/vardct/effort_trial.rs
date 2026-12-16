// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Refinement on the settled AC tokens. Only entropy coding changes.

use core::time::Duration;

use super::entropy_code::BuiltEntropyCode;
use crate::api::{AdaptiveRun, TrialPermit};
use crate::budget::MemoryBudget;
use crate::entropy_coding::encode::{
    AnsBuildOptions, build_entropy_code_ans_from_token_groups_with_strategy_stop,
};
use crate::entropy_coding::encode_ans::count_tokens_ans_stop;
use crate::entropy_coding::token::Token;
use crate::error::{Error, Result, check_stop};

/// Pass-local context and token storage shared by all entropy trials.
pub(super) struct Trials<'a> {
    pub run: &'a AdaptiveRun<'a>,
    pub groups: &'a [Vec<Token>],
    pub budget: Option<&'a alloc::sync::Arc<MemoryBudget>>,
    pub stop: Option<&'a dyn enough::Stop>,
    pub single_section: bool,
    pub pixels: usize,
    pub code_build_time: Duration,
    pub flatness: Option<f32>,
}

impl Trials<'_> {
    pub fn refine<'a>(
        &self,
        best: &mut BuiltEntropyCode<'a>,
        base_options: AnsBuildOptions,
        header_bits: impl Fn(&BuiltEntropyCode<'_>) -> Result<usize>,
        toc_entry_bits: impl Fn(usize) -> usize,
    ) -> Result<()> {
        let BuiltEntropyCode::Ans(incumbent) = best else {
            return Ok(());
        };
        let contexts = incumbent.context_map.len();
        let uint = (!base_options.optimize_uint_configs).then_some(AnsBuildOptions {
            optimize_uint_configs: true,
            ..base_options
        });
        let cluster = (!base_options.enhanced_clustering).then_some(AnsBuildOptions {
            enhanced_clustering: true,
            ..base_options
        });
        if !self.run.can_trial() || (uint.is_none() && cluster.is_none()) {
            return Ok(());
        }

        // Charge the additional frequency scratch, one code and group views
        // while the original and selected streams remain live. Count group
        // payloads without allocating a second compressed copy.
        let tokens = self.groups.iter().map(Vec::len).sum::<usize>() as u64;
        let bytes = tokens
            .saturating_mul(32)
            .saturating_add(contexts as u64 * 4096);
        let section_bits = |bits: usize| {
            if self.single_section {
                bits
            } else {
                let bytes = bits.div_ceil(8);
                bytes * 8 + toc_entry_bits(bytes)
            }
        };
        let measure =
            |code: &BuiltEntropyCode<'_>, stop: Option<&dyn enough::Stop>| -> Result<usize> {
                let BuiltEntropyCode::Ans(ans) = code else {
                    unreachable!("refinement only compares ANS codes");
                };
                check_stop(stop)?;
                let mut bits = section_bits(header_bits(code)?);
                for tokens in self.groups {
                    bits += section_bits(count_tokens_ans_stop(tokens, ans, None, stop)?);
                }
                Ok(bits)
            };
        let mut best_bits = None;
        let mut workspace = None;
        // Scale from the code build just observed on this image and worker
        // pool. The linear term leaves room for the mandatory group writer
        // and output copy after optional work stops.
        let finalize =
            self.code_build_time / 2 + Duration::from_micros(500 + self.pixels as u64 / 128);
        let mut choices = [(uint, 3), (cluster, 2)];
        if self.run.content_guidance && self.flatness.is_some_and(|flat| flat >= 0.5) {
            choices.swap(0, 1);
        }
        for (options, scale) in choices {
            let Some(options) = options else { continue };
            let cost = self.code_build_time.saturating_mul(scale)
                + Duration::from_micros(300 + tokens / 128);
            let Some(timing) = self.run.plan_trial(cost, finalize) else {
                break;
            };
            if workspace.is_none() {
                let reservation = match MemoryBudget::reserve_opt(self.budget, bytes) {
                    Ok(reservation) => reservation,
                    Err(Error::AllocationLimit { .. }) => break,
                    Err(err) => return Err(err),
                };
                let groups: Vec<&[Token]> = self.groups.iter().map(Vec::as_slice).collect();
                workspace = Some((reservation, groups));
            }
            let (_, groups) = workspace.as_ref().expect("admitted trial workspace");
            self.run.start_trial(cost);
            let speculative = TrialStop {
                run: self.run,
                required: self.stop,
                timing,
            };
            let evaluation = (|| -> Result<_> {
                let current = match best_bits {
                    Some(bits) => bits,
                    None => measure(best, Some(&speculative))?,
                };
                let candidate = BuiltEntropyCode::Ans(
                    build_entropy_code_ans_from_token_groups_with_strategy_stop(
                        groups,
                        contexts,
                        None,
                        options,
                        Some(&speculative),
                    )?,
                );
                let bits = measure(&candidate, Some(&speculative))?;
                Ok((current, candidate, bits))
            })();
            check_stop(self.stop)?;
            let discarded = self.run.discard_trial(timing);
            self.run.finish_trial(timing);
            if discarded {
                break;
            }
            let (current, candidate, bits) = evaluation?;
            // Eight fewer bits guarantee a smaller complete file after
            // alignment, even when some unaffected parts share a byte.
            let accepted = current.saturating_sub(bits) >= 8;
            best_bits = Some(if accepted { bits } else { current });
            if accepted {
                *best = candidate;
            }
            self.run.complete_trial(accepted);
        }
        Ok(())
    }
}

struct TrialStop<'a> {
    run: &'a AdaptiveRun<'a>,
    required: Option<&'a dyn enough::Stop>,
    timing: TrialPermit,
}

impl enough::Stop for TrialStop<'_> {
    fn check(&self) -> core::result::Result<(), enough::StopReason> {
        if let Some(stop) = self.required {
            stop.check()?;
        }
        if self.run.discard_trial(self.timing) {
            Err(enough::StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}
