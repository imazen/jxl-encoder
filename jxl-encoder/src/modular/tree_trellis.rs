// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Row trellis for a selected Modular tree with literal-only entropy coding.

use super::channel::Channel;
use super::predictor::{
    RowPredictorQuote, RowPredictorSample, WeightedPredictorParams, WeightedPredictorState,
};
use super::tree_revisit::{Prediction, TreeRaster};
use crate::budget::{MemoryBudget, vec_with_capacity_fallible};
use crate::entropy_coding::token::Token;
use crate::error::{Result, check_stop};
use alloc::sync::Arc;

#[derive(Clone, Copy)]
pub(crate) struct Level {
    pub(crate) value: i32,
    pub(crate) distortion: f32,
}

#[derive(Clone, Copy, Default)]
struct Survivor {
    parent: usize,
    gradient: i32,
    sample: RowPredictorSample,
    token: Token,
    cost: f64,
}

/// Keep the best path into each offered level of a column, then trace back
/// and commit one row before searching the next. The previous two updates
/// and previous gradient are enough to price the next transition with the
/// real predictor. Scratch is proportional to width, even for long groups.
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_channel<const N: usize>(
    channel: &mut Channel,
    references: &[Channel],
    raster: TreeRaster<'_>,
    wp: &WeightedPredictorParams,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
    levels: impl FnMut(usize, usize, i32) -> [Option<Level>; N],
    rate_cost: impl Fn(Token) -> Option<f32>,
) -> Result<Option<Vec<Token>>> {
    search_channel_inner::<N, false>(
        channel,
        references,
        raster,
        wp,
        budget,
        stop,
        levels,
        |_, _, _, _| None,
        rate_cost,
    )
}

#[cfg(all(
    feature = "std",
    feature = "ssim2-loop",
    feature = "__internal_recon_hook"
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_channel_with_predictor_levels<const N: usize>(
    channel: &mut Channel,
    references: &[Channel],
    raster: TreeRaster<'_>,
    wp: &WeightedPredictorParams,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
    levels: impl FnMut(usize, usize, i32) -> [Option<Level>; N],
    predicted_level: impl Fn(usize, usize, i32, i32) -> Option<Level>,
    rate_cost: impl Fn(Token) -> Option<f32>,
) -> Result<Option<Vec<Token>>> {
    search_channel_inner::<N, true>(
        channel,
        references,
        raster,
        wp,
        budget,
        stop,
        levels,
        |x, y, stock, pred| predicted_level(x, y, stock, pred.zero_residual_level()),
        rate_cost,
    )
}

#[derive(Clone, Copy)]
struct Transition {
    parent: usize,
    gradient: i32,
    prediction: Prediction,
    predictor: RowPredictorQuote,
    cost: f64,
}

#[allow(clippy::too_many_arguments)]
fn search_channel_inner<const N: usize, const PREDICTOR_LEVELS: bool>(
    channel: &mut Channel,
    references: &[Channel],
    raster: TreeRaster<'_>,
    wp: &WeightedPredictorParams,
    budget: Option<&Arc<MemoryBudget>>,
    stop: Option<&dyn enough::Stop>,
    mut levels: impl FnMut(usize, usize, i32) -> [Option<Level>; N],
    predicted_level: impl Fn(usize, usize, i32, Prediction) -> Option<Level>,
    rate_cost: impl Fn(Token) -> Option<f32>,
) -> Result<Option<Vec<Token>>> {
    let width = channel.width();
    let height = channel.height();
    let _scratch = MemoryBudget::reserve_opt(
        budget,
        width as u64 * size_of::<[Option<Survivor>; N]>() as u64,
    )?;
    let mut row = vec_with_capacity_fallible(budget.is_some(), width)?;
    let mut state = WeightedPredictorState::new_with_budget(wp, width, budget)?;
    let mut tokens = vec_with_capacity_fallible(budget.is_some(), width * height)?;
    let mut start = [None; N];
    start[0] = Some(Survivor::default());

    for y in 0..height {
        check_stop(stop)?;
        row.clear();
        for x in 0..width {
            let mut column: [Option<Survivor>; N] = [None; N];
            let stock = channel.get(x, y);
            let mut candidates = levels(x, y, stock);
            let mut transitions = [None; N];
            let previous = row.last().unwrap_or(&start);
            for (parent, previous) in previous.iter().enumerate() {
                let Some(previous) = previous else { continue };
                let mut gradient = previous.gradient;
                let west_west = if x > 1 {
                    row[x - 2][previous.parent].unwrap().sample
                } else {
                    RowPredictorSample::default()
                };
                let pred = raster.predict_in_row(
                    channel,
                    references,
                    x,
                    y,
                    &mut state,
                    &mut gradient,
                    Some(&[previous.sample, west_west]),
                );
                if PREDICTOR_LEVELS
                    && let Some(level) = predicted_level(x, y, stock, pred)
                    && !candidates.iter().flatten().any(|c| c.value == level.value)
                {
                    let Some(slot) = candidates.iter_mut().find(|slot| slot.is_none()) else {
                        return Ok(None);
                    };
                    *slot = Some(level);
                }
                transitions[parent] = Some(Transition {
                    parent,
                    gradient,
                    prediction: pred,
                    predictor: state.row_quote(),
                    cost: previous.cost,
                });
            }
            for (candidate, survivor) in candidates.iter().zip(&mut column) {
                let Some(level) = candidate else { continue };
                let mut winner: Option<(&Transition, Token, f64)> = None;
                for transition in transitions.iter().flatten() {
                    let Some(token) = transition.prediction.token(level.value) else {
                        continue;
                    };
                    let Some(bits) = rate_cost(token) else {
                        continue;
                    };
                    let cost = if PREDICTOR_LEVELS {
                        f64::from(transition.cost as f32 + level.distortion + bits)
                    } else {
                        transition.cost + f64::from(level.distortion) + f64::from(bits)
                    };
                    if winner.is_none_or(|(_, _, best)| cost < best) {
                        winner = Some((transition, token, cost));
                    }
                }
                if let Some((transition, token, cost)) = winner {
                    *survivor = Some(Survivor {
                        parent: transition.parent,
                        gradient: transition.gradient,
                        sample: transition.predictor.sample_update(level.value),
                        token,
                        cost,
                    });
                }
            }
            row.push(column);
        }
        let Some(mut best) = row.last().and_then(|last| {
            last.iter()
                .enumerate()
                .filter_map(|(i, path)| path.map(|path| (i, path.cost)))
                .min_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i)
        }) else {
            return Ok(None);
        };

        let start = tokens.len();
        tokens.resize(start + width, Token::default());
        for (x, column) in row.iter().enumerate().rev() {
            let path = column[best].unwrap();
            best = path.parent;
            tokens[start + x] = path.token;
            channel.set(x, y, path.sample.level);
            // The stored updates are absolute for this row and each adds to
            // a different position in the preceding row, so order is immaterial.
            state.apply_sample(path.sample, x, y, width);
        }
    }
    Ok(Some(tokens))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modular::predictor::Predictor;
    use crate::modular::tree::PropertyDecisionNode as Node;
    use crate::modular::tree_revisit::revisit_channel;

    #[test]
    fn accepts_a_cost_up_front_to_reduce_the_next_residual() {
        let tree = vec![
            Node {
                property: 3,
                lchild: 1,
                rchild: 2,
                ..Node::default()
            },
            Node {
                predictor: Predictor::Left,
                ..Node::default()
            },
            Node {
                predictor: Predictor::Left,
                context_id: 1,
                ..Node::default()
            },
        ];
        let mut channel = Channel::new(2, 1).unwrap();
        channel.set(1, 0, 1);
        let raster = TreeRaster {
            tree: &tree,
            group_id: 1,
        };
        let tokens = search_channel(
            &mut channel,
            &[],
            raster,
            &WeightedPredictorParams::default(),
            None,
            None,
            |x, _, stock| {
                [
                    Some(Level {
                        value: stock,
                        distortion: 0.0,
                    }),
                    (x == 0).then_some(Level {
                        value: 1,
                        distortion: 0.5,
                    }),
                ]
            },
            |token| {
                Some(if token.value == 0 {
                    0.0
                } else if token.context() == 0 {
                    0.1
                } else {
                    2.0
                })
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(channel.row(0), &[1, 1]);
        assert_eq!((tokens[0].value, tokens[1].value), (2, 0));
    }

    #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
    #[test]
    fn predicts_new_levels_and_commits_the_same_raster_tokens() {
        let tree = vec![Node {
            predictor: Predictor::Left,
            ..Node::default()
        }];
        let mut channel = Channel::new(3, 1).unwrap();
        channel.row_mut(0).copy_from_slice(&[0, 2, 2]);
        let wp = WeightedPredictorParams::default();
        let tokens = search_channel_with_predictor_levels::<4>(
            &mut channel,
            &[],
            TreeRaster {
                tree: &tree,
                group_id: 1,
            },
            &wp,
            None,
            None,
            |_, _, stock| {
                [
                    Some(Level {
                        value: stock,
                        distortion: 0.0,
                    }),
                    None,
                    None,
                    None,
                ]
            },
            |_, _, stock, predicted| {
                Some(Level {
                    value: predicted,
                    distortion: (stock - predicted).unsigned_abs() as f32 * 0.25,
                })
            },
            |token| Some(if token.value == 0 { 0.0 } else { 4.0 }),
        )
        .unwrap()
        .unwrap();
        assert_eq!(channel.row(0), &[0, 0, 0]);
        let replay = revisit_channel(
            &mut channel,
            &[],
            1,
            &tree,
            &wp,
            None,
            None,
            |_, _, stock, _| stock,
        )
        .unwrap();
        assert_eq!(
            tokens.iter().map(|t| t.value).collect::<Vec<_>>(),
            replay.iter().map(|t| t.value).collect::<Vec<_>>()
        );
    }

    #[test]
    fn traceback_matches_raster_replay_for_weighted_and_referenced_leaves() {
        let mut tree = vec![
            Node {
                property: 15,
                lchild: 1,
                rchild: 2,
                ..Node::default()
            },
            Node {
                property: 8,
                lchild: 3,
                rchild: 4,
                ..Node::default()
            },
            Node {
                property: 16,
                splitval: 4,
                lchild: 5,
                rchild: 6,
                ..Node::default()
            },
        ];
        for (i, predictor) in [
            Predictor::Weighted,
            Predictor::LeftLeft,
            Predictor::Average4,
            Predictor::Weighted,
        ]
        .into_iter()
        .enumerate()
        {
            tree.push(Node {
                predictor,
                predictor_offset: i as i32 - 1,
                context_id: i as u32,
                ..Node::default()
            });
        }
        let wp = WeightedPredictorParams::default();
        for width in [1, 2, 3, 7, 31] {
            let mut reference = Channel::new(width, 7).unwrap();
            let mut channel = Channel::new(width, 7).unwrap();
            for y in 0..channel.height() {
                for x in 0..width {
                    channel.set(x, y, ((x * x + 13 * y + 17 * (x ^ y)) % 47) as i32 - 23);
                    reference.set(x, y, ((3 * x + 31 * y) % 19) as i32 - 9);
                }
            }
            let refs = &[reference];
            let raster = TreeRaster {
                tree: &tree,
                group_id: 2,
            };
            let tokens = search_channel(
                &mut channel,
                refs,
                raster,
                &wp,
                None,
                None,
                |_, _, stock| {
                    [
                        Some(Level {
                            value: stock,
                            distortion: 0.0,
                        }),
                        Some(Level {
                            value: stock - 1,
                            distortion: 0.25,
                        }),
                        Some(Level {
                            value: stock + 1,
                            distortion: 0.25,
                        }),
                    ]
                },
                |token| Some(token.value as f32 * 0.25 + token.context() as f32 * 0.5),
            )
            .unwrap()
            .unwrap();
            let replay = revisit_channel(
                &mut channel,
                refs,
                2,
                &tree,
                &wp,
                None,
                None,
                |_, _, sample, _| sample,
            )
            .unwrap();
            assert_eq!(tokens.len(), replay.len());
            for (i, (expected, actual)) in replay.into_iter().zip(tokens).enumerate() {
                assert_eq!(
                    (actual.context(), actual.value),
                    (expected.context(), expected.value),
                    "width {width} sample {i}"
                );
            }
        }
    }
}
