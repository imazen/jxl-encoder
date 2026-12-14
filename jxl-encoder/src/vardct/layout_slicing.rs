// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Guillotine fallback for a budget-limited tile search. It shares the
//! caller's placement table with the frontier and requires no new prices.

use alloc::{vec, vec::Vec};

use super::Rectangle;

#[derive(Clone, Copy)]
enum Choice {
    Unavailable,
    Piece(usize),
    Vertical(usize),
    Horizontal(usize),
}

#[derive(Clone, Copy)]
struct Plan {
    cost: f64,
    choice: Choice,
}

pub(super) fn cover(width: usize, height: usize, pieces: &[Rectangle]) -> Option<Vec<usize>> {
    let count = width * height;
    let index = |x, y, w, h| (y * width + x) * count + (h - 1) * width + (w - 1);
    let mut plans = vec![
        Plan {
            cost: f64::INFINITY,
            choice: Choice::Unavailable
        };
        count * count
    ];
    for (p, rect) in pieces.iter().enumerate() {
        let slot = &mut plans[index(rect.x, rect.y, rect.width, rect.height)];
        if rect.cost.is_finite() && rect.cost < slot.cost {
            *slot = Plan {
                cost: rect.cost,
                choice: Choice::Piece(p),
            };
        }
    }

    for h in 1..=height {
        for w in 1..=width {
            for y in 0..=height - h {
                for x in 0..=width - w {
                    let key = index(x, y, w, h);
                    let mut best = plans[key];
                    for cut in 1..w {
                        let cost = plans[index(x, y, cut, h)].cost
                            + plans[index(x + cut, y, w - cut, h)].cost;
                        if cost < best.cost {
                            best = Plan {
                                cost,
                                choice: Choice::Vertical(cut),
                            };
                        }
                    }
                    for cut in 1..h {
                        let cost = plans[index(x, y, w, cut)].cost
                            + plans[index(x, y + cut, w, h - cut)].cost;
                        if cost < best.cost {
                            best = Plan {
                                cost,
                                choice: Choice::Horizontal(cut),
                            };
                        }
                    }
                    plans[key] = best;
                }
            }
        }
    }

    let mut selected = Vec::new();
    let mut todo = vec![(0, 0, width, height)];
    while let Some((x, y, w, h)) = todo.pop() {
        match plans[index(x, y, w, h)].choice {
            Choice::Unavailable => return None,
            Choice::Piece(p) => selected.push(p),
            Choice::Vertical(cut) => {
                todo.push((x + cut, y, w - cut, h));
                todo.push((x, y, cut, h));
            }
            Choice::Horizontal(cut) => {
                todo.push((x, y + cut, w, h - cut));
                todo.push((x, y, w, cut));
            }
        }
    }
    Some(selected)
}
