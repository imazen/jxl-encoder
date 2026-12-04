#![cfg(all(feature = "psy-loop", feature = "butteraugli-loop"))]

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use jxl_encoder::{
    EncodeError, ExternalLoopMetric, Limits, LoopTrace, LossyConfig, PixelLayout, PsyLoopMetric,
    PsySteeringPolicy,
};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, Implementation, MapGrid, MapView,
    Metric, MetricError, MetricId, MetricResult, PlanarMetric, PlanarWarmReference,
    PreparePlanarReference, Score, ScoreSpec, fail,
    zenpixels::{PixelView, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleType},
};

fn textured_rgb(w: usize, h: usize) -> Vec<u8> {
    (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            let edge = if (x / 9 + y / 7) % 2 == 0 { 55 } else { 0 };
            let v = ((x * 5 + y * 3) % 175 + edge) as u8;
            [v, v.wrapping_add(29), v.wrapping_mul(3)]
        })
        .collect()
}

// ============================================================================
// 1. Native Butteraugli adapter via zenpsy-api (lending-only untraced control)
// ============================================================================

static BFLY_SCORE_SPEC: ScoreSpec =
    ScoreSpec::new("butteraugli_max", Direction::Lower).with_perfect(0.0);
static BFLY_MAP_SPEC: ScoreSpec = ScoreSpec::new("diffmap", Direction::Lower).with_perfect(0.0);

struct BorrowedBflyEval<'a> {
    score: f64,
    map_data: &'a [f32],
    w: u32,
    h: u32,
}

impl Evaluation for BorrowedBflyEval<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&BFLY_SCORE_SPEC, self.score))
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        let plane = PlaneView::from_samples(
            self.map_data,
            self.w,
            self.h,
            PlaneFormat::new(PlaneRole::Y, SampleType::F32),
        )
        .unwrap();
        core::iter::once(MapView::new(
            &BFLY_MAP_SPEC,
            plane,
            MapGrid::new(self.w, self.h).unwrap(),
        ))
    }
}

struct OwnedBflyEval {
    score: f64,
    map_data: Vec<f32>,
    w: u32,
    h: u32,
}

impl Evaluation for OwnedBflyEval {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&BFLY_SCORE_SPEC, self.score))
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        let plane = PlaneView::from_samples(
            &self.map_data,
            self.w,
            self.h,
            PlaneFormat::new(PlaneRole::Y, SampleType::F32),
        )
        .unwrap();
        core::iter::once(MapView::new(
            &BFLY_MAP_SPEC,
            plane,
            MapGrid::new(self.w, self.h).unwrap(),
        ))
    }
}

#[derive(Default)]
struct LendingStats {
    prepares: AtomicUsize,
    lending_calls: AtomicUsize,
    owned_calls: AtomicUsize,
    scratch_releases: AtomicUsize,
    observed_strided: AtomicBool,
}

struct LendingButteraugli {
    forbid_owned: bool,
    deterministic: bool,
    estimated_bytes: Option<u64>,
    stats: Arc<LendingStats>,
}

struct PreparedLendingButteraugli {
    bref: butteraugli::ButteraugliReference,
    w: usize,
    h: usize,
    scratch: Vec<f32>,
    forbid_owned: bool,
    deterministic: bool,
    stats: Arc<LendingStats>,
}

impl Metric for LendingButteraugli {
    type Output = OwnedBflyEval;
    fn id(&self) -> MetricId {
        MetricId::new(
            "butteraugli",
            Implementation::new("butteraugli-lending-test", "0.9.4", 1),
        )
    }
    fn steering_map_key(&self) -> Option<&str> {
        Some("diffmap")
    }
    fn evaluate(
        &mut self,
        _r: &PixelView<'_>,
        _d: &PixelView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        fail(MetricError::new(ErrorKind::UnsupportedInput))
    }
}

impl PlanarMetric for LendingButteraugli {
    fn evaluate_planar(
        &mut self,
        _r: &PlanarView<'_>,
        _d: &PlanarView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        fail(MetricError::new(ErrorKind::UnsupportedInput))
    }
}

fn copy_plane_tight(p: &PlaneView<'_>) -> Vec<f32> {
    let w = p.width() as usize;
    let h = p.height() as usize;
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        out.extend_from_slice(p.row_as::<f32>(y as u32).unwrap());
    }
    out
}

impl PreparePlanarReference for LendingButteraugli {
    type PlanarPrepared = PreparedLendingButteraugli;

    fn estimated_reference_bytes(&self, _width: u32, _height: u32) -> Option<u64> {
        self.estimated_bytes
    }

    fn warm_planar_reference(
        &mut self,
        reference: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarPrepared> {
        opts.checkpoint()?;
        self.stats.prepares.fetch_add(1, Ordering::SeqCst);
        let planes = reference.planes();
        let r = copy_plane_tight(&planes[0]);
        let g = copy_plane_tight(&planes[1]);
        let b = copy_plane_tight(&planes[2]);
        let w = reference.width() as usize;
        let h = reference.height() as usize;
        let params = butteraugli::ButteraugliParams::default().with_compute_diffmap(true);
        let bref =
            butteraugli::ButteraugliReference::new_linear_planar(&r, &g, &b, w, h, w, params)
                .map_err(|_| zenpsy_api::whereat::at(MetricError::new(ErrorKind::Internal)))?;
        Ok(PreparedLendingButteraugli {
            bref,
            w,
            h,
            scratch: Vec::new(),
            forbid_owned: self.forbid_owned,
            deterministic: self.deterministic,
            stats: Arc::clone(&self.stats),
        })
    }
}

impl PlanarWarmReference for PreparedLendingButteraugli {
    type Output = OwnedBflyEval;

    fn is_deterministic(&self) -> bool {
        self.deterministic
    }

    fn release_scratch(&mut self) {
        self.scratch.clear();
        self.scratch.shrink_to_fit();
        self.stats.scratch_releases.fetch_add(1, Ordering::SeqCst);
    }

    fn evaluate_planar(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        assert!(
            !self.forbid_owned,
            "owned evaluate_planar must not be called on untraced lending encode"
        );
        opts.checkpoint()?;
        self.stats.owned_calls.fetch_add(1, Ordering::SeqCst);
        let planes = candidate.planes();
        if planes[0].stride_bytes() > self.w * 4 {
            self.stats.observed_strided.store(true, Ordering::SeqCst);
        }
        // Read active rows only so any NaN gutter padding is untouched.
        let r = copy_plane_tight(&planes[0]);
        let g = copy_plane_tight(&planes[1]);
        let b = copy_plane_tight(&planes[2]);
        let mut dm = Vec::new();
        let (score, _) = self
            .bref
            .compare_linear_planar_into(&r, &g, &b, self.w, &mut dm)
            .map_err(|_| zenpsy_api::whereat::at(MetricError::new(ErrorKind::Internal)))?;
        Ok(OwnedBflyEval {
            score,
            map_data: dm,
            w: self.w as u32,
            h: self.h as u32,
        })
    }

    fn with_evaluation(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(EvaluationRef<'_>),
    ) -> MetricResult<()> {
        opts.checkpoint()?;
        self.stats.lending_calls.fetch_add(1, Ordering::SeqCst);
        let planes = candidate.planes();
        if planes[0].stride_bytes() > self.w * 4 {
            self.stats.observed_strided.store(true, Ordering::SeqCst);
        }
        let r = copy_plane_tight(&planes[0]);
        let g = copy_plane_tight(&planes[1]);
        let b = copy_plane_tight(&planes[2]);
        let (score, _) = self
            .bref
            .compare_linear_planar_into(&r, &g, &b, self.w, &mut self.scratch)
            .map_err(|_| zenpsy_api::whereat::at(MetricError::new(ErrorKind::Internal)))?;
        let borrowed = BorrowedBflyEval {
            score,
            map_data: &self.scratch,
            w: self.w as u32,
            h: self.h as u32,
        };
        consumer(EvaluationRef::new(&borrowed));
        Ok(())
    }
}

#[test]
fn psy_lending_butteraugli_is_byte_identical_to_builtin_and_releases_scratch() {
    // Non-multiple-of-8 dimensions exercise padded_width > width strided PlanarView!
    let (w, h) = (97usize, 73usize);
    let px = textured_rgb(w, h);
    let config = LossyConfig::new(1.5)
        .with_effort(7)
        .with_butteraugli_iters(3);

    let builtin = config
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .encode(&px)
        .unwrap();

    let stats = Arc::new(LendingStats::default());
    let metric = LendingButteraugli {
        forbid_owned: true,
        deterministic: true,
        estimated_bytes: Some(1024),
        stats: Arc::clone(&stats),
    };
    let psy_bytes = config
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_psy_metric(metric)
        .encode(&px)
        .unwrap();

    assert_eq!(
        psy_bytes, builtin,
        "lending zenpsy Butteraugli must be byte-identical to builtin"
    );
    assert_eq!(stats.prepares.load(Ordering::SeqCst), 1);
    assert!(stats.lending_calls.load(Ordering::SeqCst) >= 1);
    assert_eq!(stats.owned_calls.load(Ordering::SeqCst), 0);
    assert_eq!(stats.scratch_releases.load(Ordering::SeqCst), 1);
    assert!(
        stats.observed_strided.load(Ordering::SeqCst),
        "97x73 must pass padded strided planes zero-copy"
    );
}

#[test]
fn psy_traced_route_matches_builtin_scores_maps_and_tiles() {
    let (w, h) = (64usize, 64usize);
    let px = textured_rgb(w, h);
    let config = LossyConfig::new(1.5)
        .with_effort(7)
        .with_butteraugli_iters(2);

    let builtin_trace = LoopTrace::new();
    let builtin = config
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_loop_trace(&builtin_trace)
        .encode(&px)
        .unwrap();

    let stats = Arc::new(LendingStats::default());
    let metric = LendingButteraugli {
        forbid_owned: false,
        deterministic: true,
        estimated_bytes: None,
        stats: Arc::clone(&stats),
    };
    let psy_trace = LoopTrace::new();
    let psy_bytes = config
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_psy_metric(metric)
        .with_loop_trace(&psy_trace)
        .encode(&px)
        .unwrap();

    assert_eq!(psy_bytes, builtin);
    assert!(stats.owned_calls.load(Ordering::SeqCst) >= 1);
    let (a_frames, b_frames) = (psy_trace.frames(), builtin_trace.frames());
    assert_eq!(a_frames.len(), b_frames.len());
    for (a, b) in a_frames.iter().zip(&b_frames) {
        assert_eq!(a.score.to_bits(), b.score.to_bits());
        assert_eq!(a.diffmap, b.diffmap);
        assert_eq!(a.tile_dist, b.tile_dist);
    }
}

#[test]
fn psy_strided_nan_padding_matches_tight_planes_bit_for_bit() {
    let (w, h) = (19usize, 13usize);
    let stride = 24usize;
    let tight_r: Vec<f32> = (0..w * h).map(|i| (i % 17) as f32 / 17.0).collect();
    let tight_g: Vec<f32> = (0..w * h).map(|i| (i % 13) as f32 / 13.0).collect();
    let tight_b: Vec<f32> = (0..w * h).map(|i| (i % 11) as f32 / 11.0).collect();

    let dist_tight_r: Vec<f32> = tight_r
        .iter()
        .map(|&v| (v * 0.92).clamp(0.0, 1.0))
        .collect();
    let dist_tight_g: Vec<f32> = tight_g
        .iter()
        .map(|&v| (v * 0.95).clamp(0.0, 1.0))
        .collect();
    let dist_tight_b: Vec<f32> = tight_b
        .iter()
        .map(|&v| (v * 0.90).clamp(0.0, 1.0))
        .collect();

    let pad = |src: &[f32]| -> Vec<f32> {
        let mut out = vec![f32::NAN; stride * h];
        for y in 0..h {
            out[y * stride..y * stride + w].copy_from_slice(&src[y * w..(y + 1) * w]);
        }
        out
    };
    let pad_r = pad(&dist_tight_r);
    let pad_g = pad(&dist_tight_g);
    let pad_b = pad(&dist_tight_b);

    let mut adapter = PsyLoopMetric::new(LendingButteraugli {
        forbid_owned: false,
        deterministic: true,
        estimated_bytes: None,
        stats: Arc::new(LendingStats::default()),
    });
    adapter
        .set_reference(&tight_r, &tight_g, &tight_b, w, h)
        .unwrap();

    let mut dm_tight = Vec::new();
    let s_tight = adapter
        .compare(
            &dist_tight_r,
            &dist_tight_g,
            &dist_tight_b,
            w,
            w,
            h,
            &mut dm_tight,
        )
        .unwrap();
    let mut dm_pad = Vec::new();
    let s_pad = adapter
        .compare(&pad_r, &pad_g, &pad_b, stride, w, h, &mut dm_pad)
        .unwrap();

    assert_eq!(s_tight.to_bits(), s_pad.to_bits());
    assert_eq!(dm_tight, dm_pad);
}

// ============================================================================
// 2. Higher-is-better [0, 100] metric with downsampled 4x4 U16 MapGrid
// ============================================================================

static Q100_SCORE_SPEC: ScoreSpec = ScoreSpec::new("q100", Direction::Higher).with_perfect(100.0);
static Q100_MAP_SPEC: ScoreSpec =
    ScoreSpec::new("q100_u16_map", Direction::Higher).with_perfect(1000.0);

struct SubsampledU16Eval {
    score: f64,
    cells: Vec<u16>,
    gw: u32,
    gh: u32,
    in_w: u32,
    in_h: u32,
}

impl Evaluation for SubsampledU16Eval {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&Q100_SCORE_SPEC, self.score))
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        let plane = PlaneView::from_samples(
            &self.cells,
            self.gw,
            self.gh,
            PlaneFormat::new(PlaneRole::Y, SampleType::U16),
        )
        .unwrap();
        let grid = MapGrid::new(self.in_w, self.in_h)
            .unwrap()
            .with_cells(0, 0, 4, 4)
            .unwrap();
        core::iter::once(MapView::new(&Q100_MAP_SPEC, plane, grid))
    }
}

struct SubsampledHigherMetric {
    calls: Arc<AtomicUsize>,
}

struct PreparedSubsampledHigher {
    ref_r: Vec<f32>,
    w: usize,
    h: usize,
    calls: Arc<AtomicUsize>,
}

impl Metric for SubsampledHigherMetric {
    type Output = SubsampledU16Eval;
    fn id(&self) -> MetricId {
        MetricId::new("q100-grid", Implementation::new("test-q100", "0.1", 1))
    }
    fn steering_map_key(&self) -> Option<&str> {
        Some("q100_u16_map")
    }
    fn evaluate(
        &mut self,
        _r: &PixelView<'_>,
        _d: &PixelView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        fail(MetricError::new(ErrorKind::UnsupportedInput))
    }
}

impl PlanarMetric for SubsampledHigherMetric {
    fn evaluate_planar(
        &mut self,
        _r: &PlanarView<'_>,
        _d: &PlanarView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        fail(MetricError::new(ErrorKind::UnsupportedInput))
    }
}

impl PreparePlanarReference for SubsampledHigherMetric {
    type PlanarPrepared = PreparedSubsampledHigher;
    fn warm_planar_reference(
        &mut self,
        reference: &PlanarView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarPrepared> {
        Ok(PreparedSubsampledHigher {
            ref_r: copy_plane_tight(&reference.planes()[0]),
            w: reference.width() as usize,
            h: reference.height() as usize,
            calls: Arc::clone(&self.calls),
        })
    }
}

impl PlanarWarmReference for PreparedSubsampledHigher {
    type Output = SubsampledU16Eval;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate_planar(
        &mut self,
        candidate: &PlanarView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let cand_r = copy_plane_tight(&candidate.planes()[0]);
        let gw = self.w.div_ceil(4);
        let gh = self.h.div_ceil(4);
        let mut cells = vec![1000u16; gw * gh];
        let mut sum_err = 0.0f64;
        for cy in 0..gh {
            for cx in 0..gw {
                let mut cell_err = 0.0f64;
                let mut cnt = 0.0f64;
                for dy in 0..4 {
                    let y = cy * 4 + dy;
                    if y >= self.h {
                        continue;
                    }
                    for dx in 0..4 {
                        let x = cx * 4 + dx;
                        if x >= self.w {
                            continue;
                        }
                        let i = y * self.w + x;
                        cell_err += (self.ref_r[i] - cand_r[i]).abs() as f64;
                        cnt += 1.0;
                    }
                }
                let mae = if cnt > 0.0 { cell_err / cnt } else { 0.0 };
                sum_err += mae;
                let q = (1000.0 - (mae * 4000.0).min(1000.0)).round() as u16;
                cells[cy * gw + cx] = q;
            }
        }
        let mean_err = sum_err / (gw * gh) as f64;
        let score = (100.0 - (mean_err * 200.0).min(100.0)).clamp(0.0, 100.0);
        Ok(SubsampledU16Eval {
            score,
            cells,
            gw: gw as u32,
            gh: gh as u32,
            in_w: self.w as u32,
            in_h: self.h as u32,
        })
    }
}

#[test]
fn psy_higher_is_better_subsampled_u16_grid_steers_vardct_encode() {
    let (w, h) = (64usize, 64usize);
    let px = textured_rgb(w, h);
    let calls = Arc::new(AtomicUsize::new(0));
    let metric = PsyLoopMetric::new(SubsampledHigherMetric {
        calls: Arc::clone(&calls),
    })
    .with_policy(PsySteeringPolicy::RelativeToScore {
        tile_scale: 1.0,
        target_loss: Some(5.0),
    })
    .into_external();

    let encoded = LossyConfig::new(1.5)
        .with_effort(7)
        .with_butteraugli_iters(2)
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_external_metric(&metric)
        .encode(&px)
        .unwrap();
    assert!(!encoded.is_empty());
    assert!(calls.load(Ordering::SeqCst) >= 2);
}

#[test]
fn psy_limits_max_memory_rejects_before_warm_reference() {
    let (w, h) = (32usize, 32usize);
    let px = textured_rgb(w, h);
    let stats = Arc::new(LendingStats::default());
    let metric = LendingButteraugli {
        forbid_owned: true,
        deterministic: true,
        estimated_bytes: Some(512 * 1024 * 1024),
        stats: Arc::clone(&stats),
    };
    let limits = Limits::default().with_max_memory_bytes(16 * 1024 * 1024);
    let err = LossyConfig::new(1.5)
        .with_effort(7)
        .with_butteraugli_iters(2)
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_limits(&limits)
        .with_psy_metric(metric)
        .encode(&px)
        .unwrap_err();
    assert!(
        matches!(err.error(), EncodeError::LimitExceeded { .. }),
        "expected LimitExceeded, got {err:?}"
    );
    assert_eq!(
        stats.prepares.load(Ordering::SeqCst),
        0,
        "warm_planar_reference must not run when Limits rejects estimated_reference_bytes"
    );
}

#[test]
fn psy_cancellation_and_strict_failure_propagate_cleanly() {
    struct PreStopped;
    impl enough::Stop for PreStopped {
        fn check(&self) -> Result<(), enough::StopReason> {
            Err(enough::StopReason::Cancelled)
        }
        fn may_stop(&self) -> bool {
            true
        }
    }

    let (w, h) = (32usize, 32usize);
    let px = textured_rgb(w, h);
    let stats = Arc::new(LendingStats::default());
    let metric = LendingButteraugli {
        forbid_owned: true,
        deterministic: true,
        estimated_bytes: None,
        stats: Arc::clone(&stats),
    };
    let err = LossyConfig::new(1.5)
        .with_effort(7)
        .with_butteraugli_iters(2)
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_psy_metric(metric)
        .with_stop(&PreStopped)
        .encode(&px)
        .unwrap_err();
    assert!(
        matches!(err.error(), EncodeError::Cancelled),
        "expected Cancelled, got {err:?}"
    );
    assert_eq!(stats.prepares.load(Ordering::SeqCst), 0);

    // Requesting a non-existent map key must fail strictly instead of silently keeping initial qf.
    let bad_metric = PsyLoopMetric::new(LendingButteraugli {
        forbid_owned: true,
        deterministic: true,
        estimated_bytes: None,
        stats: Arc::new(LendingStats::default()),
    })
    .with_map_key("does_not_exist")
    .into_external();
    let err = LossyConfig::new(1.5)
        .with_effort(7)
        .with_butteraugli_iters(2)
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_external_metric(&bad_metric)
        .encode(&px)
        .unwrap_err();
    assert!(
        matches!(err.error(), EncodeError::InvalidInput { .. }),
        "strict psy failure must abort encode, got {err:?}"
    );
}

#[test]
fn psy_determinism_flag_controls_fixpoint_early_stop() {
    // Constant-zero score metric converges immediately once cur_pow=0 (iter >= 2).
    struct ConstantZeroMetric {
        deterministic: bool,
        calls: Arc<AtomicUsize>,
    }
    struct PreparedZero {
        w: u32,
        h: u32,
        buf: Vec<f32>,
        deterministic: bool,
        calls: Arc<AtomicUsize>,
    }
    impl Metric for ConstantZeroMetric {
        type Output = OwnedBflyEval;
        fn id(&self) -> MetricId {
            MetricId::new("butteraugli", Implementation::new("zero-test", "0.1", 1))
        }
        fn steering_map_key(&self) -> Option<&str> {
            Some("diffmap")
        }
        fn evaluate(
            &mut self,
            _r: &PixelView<'_>,
            _d: &PixelView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            fail(MetricError::new(ErrorKind::UnsupportedInput))
        }
    }
    impl PlanarMetric for ConstantZeroMetric {
        fn evaluate_planar(
            &mut self,
            _r: &PlanarView<'_>,
            _d: &PlanarView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            fail(MetricError::new(ErrorKind::UnsupportedInput))
        }
    }
    impl PreparePlanarReference for ConstantZeroMetric {
        type PlanarPrepared = PreparedZero;
        fn warm_planar_reference(
            &mut self,
            reference: &PlanarView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::PlanarPrepared> {
            Ok(PreparedZero {
                w: reference.width(),
                h: reference.height(),
                buf: vec![0.0; (reference.width() * reference.height()) as usize],
                deterministic: self.deterministic,
                calls: Arc::clone(&self.calls),
            })
        }
    }
    impl PlanarWarmReference for PreparedZero {
        type Output = OwnedBflyEval;
        fn is_deterministic(&self) -> bool {
            self.deterministic
        }
        fn evaluate_planar(
            &mut self,
            _d: &PlanarView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            unreachable!("lending path expected")
        }
        fn with_evaluation(
            &mut self,
            _d: &PlanarView<'_>,
            _opts: EvalOpts<'_>,
            consumer: &mut dyn FnMut(EvaluationRef<'_>),
        ) -> MetricResult<()> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let eval = BorrowedBflyEval {
                score: 0.0,
                map_data: &self.buf,
                w: self.w,
                h: self.h,
            };
            consumer(EvaluationRef::new(&eval));
            Ok(())
        }
    }

    let (w, h) = (32usize, 32usize);
    let px = textured_rgb(w, h);
    let config = LossyConfig::new(1.5)
        .with_effort(7)
        .with_butteraugli_iters(5);

    let det_calls = Arc::new(AtomicUsize::new(0));
    let det_bytes = config
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_psy_metric(ConstantZeroMetric {
            deterministic: true,
            calls: Arc::clone(&det_calls),
        })
        .encode(&px)
        .unwrap();

    let nondet_calls = Arc::new(AtomicUsize::new(0));
    let nondet_bytes = config
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_psy_metric(ConstantZeroMetric {
            deterministic: false,
            calls: Arc::clone(&nondet_calls),
        })
        .encode(&px)
        .unwrap();

    assert_eq!(det_bytes, nondet_bytes);
    assert!(
        det_calls.load(Ordering::SeqCst) < nondet_calls.load(Ordering::SeqCst),
        "deterministic metric should early-stop ({} vs {})",
        det_calls.load(Ordering::SeqCst),
        nondet_calls.load(Ordering::SeqCst)
    );
}
