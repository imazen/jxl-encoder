// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::super::common::BLOCK_DIM;
use alloc::vec::Vec;

#[derive(Default)]
pub(in crate::vardct) struct Plan {
    placements: Vec<Placement>,
}

struct Placement {
    x: usize,
    y: usize,
    strategy: u8,
    harmonics: usize,
}

impl Plan {
    #[cfg(any(test, all(feature = "std", feature = "__internal_recon_hook")))]
    pub(in crate::vardct) fn push(&mut self, x: usize, y: usize, strategy: u8, harmonics: usize) {
        self.placements.push(Placement {
            x,
            y,
            strategy,
            harmonics,
        });
    }

    pub(in crate::vardct) fn sort(&mut self) {
        self.placements.sort_unstable_by_key(|p| (p.y, p.x));
    }

    pub(in crate::vardct) fn as_active(&self) -> Option<&Self> {
        (!self.placements.is_empty()).then_some(self)
    }

    pub(in crate::vardct) fn harmonics_at(
        &self,
        x: usize,
        y: usize,
        strategy: u8,
    ) -> Option<usize> {
        let i = self
            .placements
            .binary_search_by_key(&(y, x), |p| (p.y, p.x))
            .ok()?;
        let p = &self.placements[i];
        (p.strategy == strategy).then_some(p.harmonics)
    }

    #[cfg(all(feature = "std", feature = "__internal_recon_hook"))]
    pub(in crate::vardct) fn verify(
        &self,
        acs: &super::super::ac_strategy::AcStrategyMap,
        luma: &[Vec<[i32; super::super::common::DCT_BLOCK_SIZE]>],
    ) -> crate::error::Result<usize> {
        let mut checked = 0;
        for p in &self.placements {
            if !acs.is_first(p.x, p.y) || acs.raw_strategy(p.x, p.y) != p.strategy {
                continue;
            }
            let (w, h) = (
                acs.covered_blocks_x(p.x, p.y),
                acs.covered_blocks_y(p.x, p.y),
            );
            let (cx, cy) = (w.max(h), w.min(h));
            for y in 0..cy * BLOCK_DIM {
                for x in row_prefix(y, (cx, cy), p.harmonics)..cx * BLOCK_DIM {
                    let (dx, dy) = if h > w {
                        (y / BLOCK_DIM, x / BLOCK_DIM)
                    } else {
                        (x / BLOCK_DIM, y / BLOCK_DIM)
                    };
                    let slot = (y % BLOCK_DIM) * BLOCK_DIM + x % BLOCK_DIM;
                    if luma[p.y + dy][p.x + dx][slot] != 0 {
                        return Err(crate::error::Error::InvalidInput(
                            "planned luma support escaped initial frame quantization".into(),
                        ));
                    }
                }
            }
            checked += 1;
        }
        Ok(checked)
    }
}

pub(in crate::vardct) fn row_prefix(y: usize, llf: (usize, usize), harmonics: usize) -> usize {
    let (cx, cy) = llf;
    (harmonics * cx * cy)
        .saturating_sub(y * cx)
        .div_ceil(cy)
        .min(cx * BLOCK_DIM)
}

pub(in crate::vardct) fn zero_outside<T: Copy + Default>(
    coefficients: &mut [T],
    llf: (usize, usize),
    harmonics: usize,
) {
    let width = llf.0 * BLOCK_DIM;
    let size = width * llf.1 * BLOCK_DIM;
    for (y, row) in coefficients[..size].chunks_exact_mut(width).enumerate() {
        row[row_prefix(y, llf, harmonics)..].fill(T::default());
    }
}

/// The ordinary transform quantizer writes into 8×8 slots before Y is
/// roundtripped for CfL. Enforce the same support on those stored levels.
pub(in crate::vardct) fn zero_scattered_luma(
    levels: &mut [[i32; super::super::common::DCT_BLOCK_SIZE]],
    stride: usize,
    origin: (usize, usize),
    covered: (usize, usize),
    harmonics: usize,
) {
    let (w, h) = covered;
    let (cx, cy) = (w.max(h), w.min(h));
    for y in 0..cy * BLOCK_DIM {
        for x in row_prefix(y, (cx, cy), harmonics)..cx * BLOCK_DIM {
            let (dx, dy) = if h > w {
                (y / BLOCK_DIM, x / BLOCK_DIM)
            } else {
                (x / BLOCK_DIM, y / BLOCK_DIM)
            };
            let slot = (y % BLOCK_DIM) * BLOCK_DIM + x % BLOCK_DIM;
            levels[(origin.1 + dy) * stride + origin.0 + dx][slot] = 0;
        }
    }
}

/// Zero the luma input and seed outside a fixed harmonic support. The omitted
/// distortion is constant across the legal levels and the trellis can price
/// the constrained scan directly. Coordinates follow the canonical DCT
/// raster, with each axis normalized to its LLF extent.
pub(super) fn limit(source: &mut [f32], seed: &mut [i32], llf: (usize, usize), harmonics: usize) {
    zero_outside(source, llf, harmonics);
    zero_outside(seed, llf, harmonics);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planned_support_is_tied_to_the_original_transform() {
        let mut plan = Plan::default();
        plan.push(8, 8, 18, 3);
        plan.push(0, 4, 17, 3);
        plan.sort();
        assert_eq!(plan.harmonics_at(0, 4, 17), Some(3));
        assert_eq!(plan.harmonics_at(8, 8, 22), None);
        assert_eq!(plan.harmonics_at(7, 8, 18), None);
    }

    #[test]
    fn scattered_support_follows_rectangular_wire_slots() {
        for (w, h) in [(8, 4), (4, 8)] {
            let (cx, cy) = (w.max(h), w.min(h));
            let (x0, y0) = (1, 1);
            let stride = w + 2;
            let mut levels = vec![[1; BLOCK_DIM * BLOCK_DIM]; stride * (h + 2)];
            zero_scattered_luma(&mut levels, stride, (x0, y0), (w, h), 3);
            assert_eq!(levels[0], [1; BLOCK_DIM * BLOCK_DIM]);
            for dy in 0..h {
                for dx in 0..w {
                    for i in 0..BLOCK_DIM * BLOCK_DIM {
                        let (tx, ty) = if h > w { (dy, dx) } else { (dx, dy) };
                        let x = tx * BLOCK_DIM + i % BLOCK_DIM;
                        let y = ty * BLOCK_DIM + i / BLOCK_DIM;
                        let keep = x * cy + y * cx < 3 * cx * cy;
                        assert_eq!(levels[(y0 + dy) * stride + x0 + dx][i], i32::from(keep));
                    }
                }
            }
        }
    }

    #[test]
    fn shared_harmonics_preserve_llf_and_exact_seed_support() {
        for (cx, cy) in [(8, 8), (8, 4)] {
            let width = cx * BLOCK_DIM;
            let height = cy * BLOCK_DIM;
            for harmonics in [3, 5] {
                let mut source = vec![2.5; width * height];
                let mut seed = vec![-1; width * height];
                limit(&mut source, &mut seed, (cx, cy), harmonics);
                for y in 0..height {
                    for x in 0..width {
                        let inside = x * cy + y * cx < harmonics * cx * cy;
                        if x < cx && y < cy {
                            assert!(inside);
                        }
                        assert_eq!(source[y * width + x], if inside { 2.5 } else { 0.0 });
                        assert_eq!(seed[y * width + x], if inside { -1 } else { 0 });
                    }
                }
            }
        }
    }
}
