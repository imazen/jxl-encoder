// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

use super::{COVERED_X, COVERED_Y, GroupRect, SITE};

pub(super) fn has_room(w: usize, h: usize, include_edges: bool) -> bool {
    let minimum = if include_edges { SITE / 2 } else { SITE };
    w.min(h) >= minimum && w.max(h) >= SITE
}

pub(in crate::vardct::mode2_loop) fn sites(
    group: GroupRect,
    include_edges: bool,
) -> impl Iterator<Item = GroupRect> {
    (0..group.h).step_by(SITE).flat_map(move |dy| {
        (0..group.w).step_by(SITE).filter_map(move |dx| {
            let w = (group.w - dx).min(SITE);
            let h = (group.h - dy).min(SITE);
            has_room(w, h, include_edges).then_some(GroupRect {
                x: group.x + dx,
                y: group.y + dy,
                w,
                h,
            })
        })
    })
}

pub(super) fn fits(site: GroupRect, dx: usize, dy: usize, strategy: u8) -> bool {
    dx + COVERED_X[strategy as usize] <= site.w && dy + COVERED_Y[strategy as usize] <= site.h
}

#[cfg(test)]
mod tests {
    use super::super::HALVES;
    use super::super::RAW_STRATEGY_DCT128X128;
    use super::*;

    fn plan(w: usize, h: usize, include_edges: bool) -> Vec<(usize, usize, usize, usize)> {
        sites(GroupRect { x: 32, y: 64, w, h }, include_edges)
            .map(|s| (s.x, s.y, s.w, s.h))
            .collect()
    }

    #[test]
    fn adaptive_layout_sites_preserve_full_site_raster_order() {
        let full = [
            (32, 64, 16, 16),
            (48, 64, 16, 16),
            (32, 80, 16, 16),
            (48, 80, 16, 16),
        ];
        assert_eq!(plan(32, 32, false), full);
        assert_eq!(plan(32, 32, true), full);
        assert_eq!(plan(24, 20, false), [(32, 64, 16, 16)]);
        assert!(plan(16, 8, false).is_empty());
        assert!(plan(8, 16, false).is_empty());
    }

    #[test]
    fn adaptive_layout_sites_offer_each_rectangle_on_partial_sites() {
        for (w, h, expected) in [
            (16, 8, [false, false, true, false]),
            (8, 16, [true, false, false, false]),
        ] {
            let group = GroupRect { x: 32, y: 64, w, h };
            let mut admitted = sites(group, true);
            let site = admitted.next().expect("one rectangle fits");
            assert!(admitted.next().is_none());
            assert_eq!((site.x, site.y, site.w, site.h), (32, 64, w, h));
            assert_eq!(
                HALVES.map(|(dx, dy, raw)| fits(site, dx, dy, raw)),
                expected
            );
            assert!(!fits(site, 0, 0, RAW_STRATEGY_DCT128X128));
        }
    }

    #[test]
    fn adaptive_layout_sites_stop_at_the_coding_group_boundary() {
        assert_eq!(plan(24, 20, true), [(32, 64, 16, 16), (48, 64, 8, 16)]);
        assert_eq!(plan(20, 24, true), [(32, 64, 16, 16), (32, 80, 16, 8)]);
        for (w, h) in [(7, 32), (32, 7), (15, 15), (8, 8)] {
            assert!(plan(w, h, true).is_empty(), "{w} by {h}");
        }
    }

    #[test]
    fn adaptive_layout_sites_match_each_shape_aligned_grid() {
        for h in 1..=32 {
            for w in 1..=32 {
                let group = GroupRect { x: 0, y: 0, w, h };
                for raw in [
                    super::super::RAW_STRATEGY_DCT128X64,
                    super::super::RAW_STRATEGY_DCT64X128,
                ] {
                    let (width, height) = (COVERED_X[raw as usize], COVERED_Y[raw as usize]);
                    let expected: Vec<_> = (0..h / height)
                        .flat_map(|y| (0..w / width).map(move |x| (x * width, y * height)))
                        .collect();
                    let mut actual = Vec::new();
                    for site in sites(group, true) {
                        for (dx, dy, strategy) in HALVES {
                            if raw == strategy && fits(site, dx, dy, raw) {
                                actual.push((site.x + dx, site.y + dy));
                            }
                        }
                    }
                    actual.sort_unstable_by_key(|&(x, y)| (y, x));
                    assert_eq!(actual, expected, "{w} by {h}, strategy {raw}");
                }
            }
        }
    }
}
