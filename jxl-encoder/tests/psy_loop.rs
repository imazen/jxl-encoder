#![cfg(all(feature = "psy-loop", feature = "butteraugli-loop"))]

#[path = "support/decoded_frames.rs"]
mod decoded_frames;

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use jxl_encoder::{
    EncodeError, ExternalLoopMetric, Limits, LoopTrace, LossyConfig, PixelLayout, PsyLoopMetric,
    PsySteeringPolicy,
};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameView, Implementation, MapGrid,
    MapView, Metric, MetricError, MetricId, MetricResult, PrepareReference, ReferenceMemory, Score,
    ScoreSpec, WarmReference, fail,
    zenpixels::{PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleType},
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
    skip_scores: bool,
    map_data: &'a [f32],
    w: u32,
    h: u32,
}

impl Evaluation for BorrowedBflyEval<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        (!self.skip_scores)
            .then_some(Score::new(&BFLY_SCORE_SPEC, self.score))
            .into_iter()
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
    map_only_calls: AtomicUsize,
    scored_lending_calls: AtomicUsize,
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
    fn primary_map_key(&self) -> Option<&str> {
        Some("diffmap")
    }
    fn evaluate(
        &mut self,
        _r: &FrameView<'_>,
        _d: &FrameView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        fail(MetricError::new(ErrorKind::UnsupportedInput))
    }
}

fn planar<'a, 'pixels>(frame: &'a FrameView<'pixels>) -> MetricResult<&'a PlanarView<'pixels>> {
    match frame {
        FrameView::Planar(view) => Ok(view),
        _ => fail(MetricError::new(ErrorKind::UnsupportedInput)),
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

impl PrepareReference for LendingButteraugli {
    type Prepared = PreparedLendingButteraugli;

    fn reference_memory(&self, _width: u32, _height: u32) -> Option<ReferenceMemory> {
        self.estimated_bytes
            .map(|bytes| ReferenceMemory::new(bytes, None))
    }

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        self.stats.prepares.fetch_add(1, Ordering::SeqCst);
        let planes = planar(reference)?.planes();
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

impl WarmReference for PreparedLendingButteraugli {
    type Output = OwnedBflyEval;

    fn is_deterministic(&self) -> bool {
        self.deterministic
    }

    fn release_scratch(&mut self) {
        self.scratch.clear();
        self.scratch.shrink_to_fit();
        self.stats.scratch_releases.fetch_add(1, Ordering::SeqCst);
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        assert!(
            !self.forbid_owned,
            "owned evaluate_planar must not be called on untraced lending encode"
        );
        opts.checkpoint()?;
        self.stats.owned_calls.fetch_add(1, Ordering::SeqCst);
        let planes = planar(candidate)?.planes();
        if planes[0]
            .as_strided()
            .is_some_and(|(_, stride)| stride > self.w * 4)
        {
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
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        opts.checkpoint()?;
        self.stats.lending_calls.fetch_add(1, Ordering::SeqCst);
        if opts.skip_scores() {
            self.stats.map_only_calls.fetch_add(1, Ordering::SeqCst);
        } else {
            self.stats
                .scored_lending_calls
                .fetch_add(1, Ordering::SeqCst);
        }
        let planes = planar(candidate)?.planes();
        if planes[0]
            .as_strided()
            .is_some_and(|(_, stride)| stride > self.w * 4)
        {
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
            skip_scores: opts.skip_scores(),
            map_data: &self.scratch,
            w: self.w as u32,
            h: self.h as u32,
        };
        consumer(&EvaluationRef::new(&borrowed))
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
    assert!(
        stats.map_only_calls.load(Ordering::SeqCst) >= 3,
        "non-final Role-4 iters must set skip_scores=true"
    );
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
    fn primary_map_key(&self) -> Option<&str> {
        Some("q100_u16_map")
    }
    fn evaluate(
        &mut self,
        _r: &FrameView<'_>,
        _d: &FrameView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        fail(MetricError::new(ErrorKind::UnsupportedInput))
    }
}

impl PrepareReference for SubsampledHigherMetric {
    type Prepared = PreparedSubsampledHigher;
    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        Ok(PreparedSubsampledHigher {
            ref_r: copy_plane_tight(&planar(reference)?.planes()[0]),
            w: reference.width() as usize,
            h: reference.height() as usize,
            calls: Arc::clone(&self.calls),
        })
    }
}

impl WarmReference for PreparedSubsampledHigher {
    type Output = SubsampledU16Eval;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let cand_r = copy_plane_tight(&planar(candidate)?.planes()[0]);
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
        fn primary_map_key(&self) -> Option<&str> {
            Some("diffmap")
        }
        fn evaluate(
            &mut self,
            _r: &FrameView<'_>,
            _d: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            fail(MetricError::new(ErrorKind::UnsupportedInput))
        }
    }
    impl PrepareReference for ConstantZeroMetric {
        type Prepared = PreparedZero;
        fn warm_reference(
            &self,
            reference: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Prepared> {
            Ok(PreparedZero {
                w: reference.width(),
                h: reference.height(),
                buf: vec![0.0; (reference.width() * reference.height()) as usize],
                deterministic: self.deterministic,
                calls: Arc::clone(&self.calls),
            })
        }
    }
    impl WarmReference for PreparedZero {
        type Output = OwnedBflyEval;
        fn is_deterministic(&self) -> bool {
            self.deterministic
        }
        fn evaluate(
            &mut self,
            _d: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            unreachable!("lending path expected")
        }
        fn with_evaluation(
            &mut self,
            _d: &FrameView<'_>,
            opts: EvalOpts<'_>,
            consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
        ) -> MetricResult<()> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let eval = BorrowedBflyEval {
                score: 0.0,
                skip_scores: opts.skip_scores(),
                map_data: &self.buf,
                w: self.w,
                h: self.h,
            };
            consumer(&EvaluationRef::new(&eval))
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

#[test]
fn psy_power_law_policy_steers_and_rejects_invalid_params() {
    let (w, h) = (64usize, 64usize);
    let px = textured_rgb(w, h);
    let calls = Arc::new(AtomicUsize::new(0));
    let metric = PsyLoopMetric::new(SubsampledHigherMetric {
        calls: Arc::clone(&calls),
    })
    .with_policy(PsySteeringPolicy::PowerLaw {
        scale: 0.25,
        exponent: 0.75,
        block_p_norm: 4.0,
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

    // Invalid PowerLaw parameters (non-positive scale or block_p_norm < 1) must fail strictly.
    let bad = PsyLoopMetric::new(SubsampledHigherMetric {
        calls: Arc::new(AtomicUsize::new(0)),
    })
    .with_policy(PsySteeringPolicy::PowerLaw {
        scale: 0.0,
        exponent: 0.75,
        block_p_norm: 4.0,
    })
    .into_external();
    let err = LossyConfig::new(1.5)
        .with_effort(7)
        .with_butteraugli_iters(2)
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_external_metric(&bad)
        .encode(&px)
        .unwrap_err();
    assert!(matches!(err.error(), EncodeError::InvalidInput { .. }));
}

// ============================================================================
// 3. Published zenpsy metric crates (fast-ssim2 / cvvdp / margarine)
// ============================================================================

fn encode_with_published_power_law<M>(
    metric: M,
    score_key: Option<&'static str>,
    scale: f32,
    exponent: f32,
    block_p_norm: f32,
) -> Vec<u8>
where
    M: PrepareReference + Send + 'static,
    M::Prepared: Send,
{
    let (w, h) = (32usize, 32usize);
    let px = textured_rgb(w, h);
    let mut adapter = PsyLoopMetric::new(metric).with_policy(PsySteeringPolicy::PowerLaw {
        scale,
        exponent,
        block_p_norm,
    });
    if let Some(key) = score_key {
        adapter = adapter.with_score_key(key);
    }
    let metric = adapter.into_external();
    LossyConfig::new(1.5)
        .with_effort(7)
        .with_butteraugli_iters(2)
        .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
        .with_external_metric(&metric)
        .encode(&px)
        .unwrap()
}

#[test]
fn psy_published_metric_crates_power_law_steer_vardct_encode() {
    let fast_ssim2 = encode_with_published_power_law(
        fast_ssim2::zenpsy::Ssimulacra2,
        Some(fast_ssim2::zenpsy::WEIGHTED_SUM_KEY),
        95.0,
        0.702,
        8.0,
    );
    assert!(!fast_ssim2.is_empty());

    let cvvdp = encode_with_published_power_law(
        cvvdp::zenpsy::CvvdpSpatial::default(),
        None,
        0.16,
        1.0,
        16.0,
    );
    assert!(!cvvdp.is_empty());

    let margarine = encode_with_published_power_law(
        margarine::zenpsy::MargarineMetric::default(),
        None,
        1.2,
        1.0,
        16.0,
    );
    assert!(!margarine.is_empty());
}

#[test]
fn psy_custom_wavelet_power_law_di_and_metadata_match() {
    static WAVELET_SCORE: ScoreSpec =
        ScoreSpec::new("wavelet_loss", Direction::Lower).with_perfect(0.0);
    static WAVELET_MAP: ScoreSpec = ScoreSpec::new("steering", Direction::Lower).with_perfect(0.0);

    struct CustomWaveletEval {
        score: f64,
        map: Vec<f32>,
        w: u32,
        h: u32,
    }
    impl Evaluation for CustomWaveletEval {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            core::iter::once(Score::new(&WAVELET_SCORE, self.score))
        }
        fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
            let plane = PlaneView::from_samples(
                &self.map,
                self.w,
                self.h,
                PlaneFormat::new(PlaneRole::Y, SampleType::F32),
            )
            .unwrap();
            core::iter::once(MapView::new(
                &WAVELET_MAP,
                plane,
                MapGrid::new(self.w, self.h).unwrap(),
            ))
        }
    }

    struct CustomWaveletMetric {
        variant: &'static str,
        metadata: Option<(f32, f32, f32)>,
    }
    struct PreparedCustomWavelet {
        ref_r: Vec<f32>,
        w: u32,
        h: u32,
    }

    impl Metric for CustomWaveletMetric {
        type Output = CustomWaveletEval;
        fn id(&self) -> MetricId {
            let mut id = MetricId::new(
                "custom-wavelet",
                Implementation::new("custom-wavelet-test", "0.1.0", 1),
            )
            .with_variant(self.variant);
            if let Some((scale, exponent, block_p_norm)) = self.metadata {
                id = id
                    .with_config("jxl.steering.scale", scale)
                    .with_config("jxl.steering.exponent", exponent)
                    .with_config("jxl.steering.block_p_norm", block_p_norm);
            }
            id
        }
        fn primary_map_key(&self) -> Option<&str> {
            Some("steering")
        }
        fn evaluate(
            &mut self,
            _: &FrameView<'_>,
            _: &FrameView<'_>,
            _: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            fail(MetricError::new(ErrorKind::UnsupportedInput))
        }
    }

    impl PrepareReference for CustomWaveletMetric {
        type Prepared = PreparedCustomWavelet;
        fn warm_reference(
            &self,
            reference: &FrameView<'_>,
            _: EvalOpts<'_>,
        ) -> MetricResult<Self::Prepared> {
            let view = planar(reference)?;
            let r = &view.planes()[0];
            Ok(PreparedCustomWavelet {
                ref_r: copy_plane_tight(r),
                w: r.width(),
                h: r.height(),
            })
        }
    }

    impl WarmReference for PreparedCustomWavelet {
        type Output = CustomWaveletEval;
        fn is_deterministic(&self) -> bool {
            true
        }
        fn evaluate(
            &mut self,
            candidate: &FrameView<'_>,
            _: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            let view = planar(candidate)?;
            let r = copy_plane_tight(&view.planes()[0]);
            let mut map = Vec::with_capacity(r.len());
            let mut sum = 0.0f64;
            for (&a, &b) in self.ref_r.iter().zip(&r) {
                let d = (a - b).abs() * 0.01;
                map.push(d);
                sum += f64::from(d);
            }
            Ok(CustomWaveletEval {
                score: sum / (r.len().max(1) as f64),
                map,
                w: self.w,
                h: self.h,
            })
        }
    }

    let (w, h) = (32usize, 32usize);
    let px = textured_rgb(w, h);
    let cases = [
        ("subband-l4-v1", 120.0f32, 0.80f32, 4.0f32),
        ("subband-l8-v2", 85.0f32, 0.65f32, 8.0f32),
    ];
    for (variant, scale, exponent, block_p_norm) in cases {
        let meta_metric = PsyLoopMetric::new(CustomWaveletMetric {
            variant,
            metadata: Some((scale, exponent, block_p_norm)),
        })
        .into_external();
        let explicit_metric = PsyLoopMetric::new(CustomWaveletMetric {
            variant,
            metadata: None,
        })
        .with_policy(PsySteeringPolicy::PowerLaw {
            scale,
            exponent,
            block_p_norm,
        })
        .into_external();
        let meta_bytes = LossyConfig::new(2.0)
            .with_effort(7)
            .with_butteraugli_iters(2)
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_external_metric(&meta_metric)
            .encode(&px)
            .unwrap();
        let explicit_bytes = LossyConfig::new(2.0)
            .with_effort(7)
            .with_butteraugli_iters(2)
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_external_metric(&explicit_metric)
            .encode(&px)
            .unwrap();
        assert_eq!(
            meta_bytes, explicit_bytes,
            "Metadata-driven PowerLaw must produce bit-identical bitstream to explicit PowerLaw DI for {variant}"
        );
        assert!(!explicit_bytes.is_empty());
    }
}

fn multi_region_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let (r, g, b) = if x < w / 2 && y < h / 2 {
                // Smooth diagonal chroma gradient
                let r = (30 + (x * 190) / w.max(1)) as u8;
                let g = (40 + (y * 170) / h.max(1)) as u8;
                let b = (60 + ((x + y) * 140) / (w + h).max(1)) as u8;
                (r, g, b)
            } else if x >= w / 2 && y < h / 2 {
                // High-contrast geometric edges
                let band = ((x / 6) ^ (y / 6)) & 1;
                if band == 0 {
                    (225, 215, 200)
                } else {
                    (32, 48, 72)
                }
            } else {
                // Structured multi-octave natural-like weave (smooth carrier + diagonal ripple + fine detail)
                let xf = x as f32;
                let yf = y as f32;
                let carrier = 122.0 + 48.0 * (xf * 0.045).sin() * (yf * 0.038).cos();
                let mid = 22.0 * ((xf * 0.19 + yf * 0.13).sin());
                let fine = 12.0 * ((xf * 0.55 - yf * 0.41).cos());
                let r = (carrier + mid + fine + 10.0 * (xf * 0.03).cos()).clamp(16.0, 240.0) as u8;
                let g = (carrier + 0.85 * mid - 0.7 * fine).clamp(16.0, 240.0) as u8;
                let b = (carrier - 0.6 * mid + 0.8 * fine - 12.0 * (yf * 0.03).sin())
                    .clamp(16.0, 240.0) as u8;
                (r, g, b)
            };
            out.extend_from_slice(&[r, g, b]);
        }
    }
    out
}

fn rgb8_to_linear_planes(rgb8: &[u8], w: usize, h: usize) -> [Vec<f32>; 3] {
    let n = w * h;
    let mut r = Vec::with_capacity(n);
    let mut g = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    for px in rgb8.as_chunks::<3>().0 {
        r.push(linear_srgb::default::srgb_u8_to_linear(px[0]));
        g.push(linear_srgb::default::srgb_u8_to_linear(px[1]));
        b.push(linear_srgb::default::srgb_u8_to_linear(px[2]));
    }
    [r, g, b]
}

fn decode_jxl_to_linear_planes(jxl_bytes: &[u8], w: usize, h: usize, label: &str) -> [Vec<f32>; 3] {
    let frames = decoded_frames::decode_current_frames(jxl_bytes, label);
    assert_eq!(frames.len(), 1, "{label}: expected 1 decoded frame");
    let srgb_f32 = &frames[0].0;
    assert_eq!(
        srgb_f32.len(),
        w * h * 3,
        "{label}: decoded pixel length mismatch"
    );
    let mut r = Vec::with_capacity(w * h);
    let mut g = Vec::with_capacity(w * h);
    let mut b = Vec::with_capacity(w * h);
    for px in srgb_f32.as_chunks::<3>().0 {
        r.push(linear_srgb::default::srgb_to_linear(px[0].clamp(0.0, 1.0)));
        g.push(linear_srgb::default::srgb_to_linear(px[1].clamp(0.0, 1.0)));
        b.push(linear_srgb::default::srgb_to_linear(px[2].clamp(0.0, 1.0)));
    }
    [r, g, b]
}

fn score_linear_planes_loss<M: PrepareReference>(
    metric: &M,
    ref_planes: &[Vec<f32>; 3],
    cand_planes: &[Vec<f32>; 3],
    w: usize,
    h: usize,
) -> f64 {
    use zenpsy_api::zenpixels::{ColorSpace, SignalRange};
    let color = ColorSpace::LINEAR_SRGB;
    fn plane_views(planes: &[Vec<f32>; 3], w: u32, h: u32) -> [PlaneView<'_>; 3] {
        [
            PlaneView::from_samples(
                &planes[0],
                w,
                h,
                PlaneFormat::new(PlaneRole::R, SampleType::F32),
            )
            .unwrap(),
            PlaneView::from_samples(
                &planes[1],
                w,
                h,
                PlaneFormat::new(PlaneRole::G, SampleType::F32),
            )
            .unwrap(),
            PlaneView::from_samples(
                &planes[2],
                w,
                h,
                PlaneFormat::new(PlaneRole::B, SampleType::F32),
            )
            .unwrap(),
        ]
    }
    let ref_views = plane_views(ref_planes, w as u32, h as u32);
    let cand_views = plane_views(cand_planes, w as u32, h as u32);
    let ref_view = FrameView::from(
        PlanarView::new(w as u32, h as u32, &ref_views)
            .unwrap()
            .with_color_ref(&color)
            .with_range_override(SignalRange::Full),
    );
    let cand_view = FrameView::from(
        PlanarView::new(w as u32, h as u32, &cand_views)
            .unwrap()
            .with_color_ref(&color)
            .with_range_override(SignalRange::Full),
    );
    let mut prepared = zenpsy_api::prepare_reference(metric, &ref_view, EvalOpts::new()).unwrap();
    let out = prepared.score(&cand_view, EvalOpts::new()).unwrap();
    let eval = EvaluationRef::new(&out);
    eval.primary_score().unwrap().loss().unwrap()
}

#[test]
fn psy_auto_policy_steers_published_iqa_families_monotonically_across_distances() {
    // 256x256 activates all 6 SSIMULACRA2 pyramid octaves (256 -> 8) and CVVDP's
    // full multi-band CSF pyramid so every calibrated metric runs in its physical regime.
    let (w, h) = (256usize, 256usize);
    let px = multi_region_rgb(w, h);
    let ref_lin = rgb8_to_linear_planes(&px, w, h);
    let distances = [1.0f32, 2.0, 4.0];

    let encode_auto = |metric: jxl_encoder::ExternalMetric, d: f32, effort: u8, iters: u32| {
        LossyConfig::new(d)
            .with_effort(effort)
            .with_butteraugli_iters(iters)
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_external_metric(&metric)
            .encode(&px)
            .unwrap()
    };

    // Baseline: Butteraugli via zenpsy-api under default Auto policy.
    let mut ba_bytes = [0usize; 3];
    let mut ba_losses = [0.0f64; 3];
    for (idx, &d) in distances.iter().enumerate() {
        let stats = Arc::new(LendingStats::default());
        let b = encode_auto(
            PsyLoopMetric::new(LendingButteraugli {
                forbid_owned: true,
                deterministic: true,
                estimated_bytes: None,
                stats,
            })
            .into_external(),
            d,
            7,
            3,
        );
        ba_bytes[idx] = b.len();
        let dec = decode_jxl_to_linear_planes(&b, w, h, &format!("butteraugli-d{d}"));
        let scorer = LendingButteraugli {
            forbid_owned: false,
            deterministic: true,
            estimated_bytes: None,
            stats: Arc::new(LendingStats::default()),
        };
        ba_losses[idx] = score_linear_planes_loss(&scorer, &ref_lin, &dec, w, h);
    }
    assert!(
        ba_bytes[0] > ba_bytes[1] && ba_bytes[1] > ba_bytes[2],
        "butteraugli Auto bytes must strictly decrease with distance: {ba_bytes:?}"
    );
    assert!(
        ba_losses[0] < ba_losses[1] && ba_losses[1] < ba_losses[2],
        "butteraugli Auto loss must strictly increase with distance: {ba_losses:?}"
    );

    // 1. Margarine (row-streamed Butteraugli-lineage) under pure default Auto policy.
    let mut marg_bytes = [0usize; 3];
    let mut marg_losses = [0.0f64; 3];
    for (idx, &d) in distances.iter().enumerate() {
        let b = encode_auto(
            PsyLoopMetric::new(margarine::zenpsy::MargarineMetric::default()).into_external(),
            d,
            7,
            3,
        );
        marg_bytes[idx] = b.len();
        let dec = decode_jxl_to_linear_planes(&b, w, h, &format!("margarine-d{d}"));
        marg_losses[idx] = score_linear_planes_loss(
            &margarine::zenpsy::MargarineMetric::default(),
            &ref_lin,
            &dec,
            w,
            h,
        );
        let ratio = marg_bytes[idx] as f64 / ba_bytes[idx] as f64;
        assert!(
            (0.40..=2.50).contains(&ratio),
            "margarine Auto bytes ratio out of band at d={d}: {} vs {} ({ratio:.2}x)",
            marg_bytes[idx],
            ba_bytes[idx]
        );
    }
    assert!(
        marg_bytes[0] > marg_bytes[1] && marg_bytes[1] > marg_bytes[2],
        "margarine Auto bytes must strictly decrease with distance: {marg_bytes:?}"
    );
    assert!(
        marg_losses[0] < marg_losses[1] && marg_losses[1] < marg_losses[2],
        "margarine Auto loss must strictly increase with distance: {marg_losses:?}"
    );

    // 2. fast-ssim2 (Ssimulacra2) under pure default Auto policy.
    let mut ssim_bytes = [0usize; 3];
    let mut ssim_losses = [0.0f64; 3];
    for (idx, &d) in distances.iter().enumerate() {
        let b = encode_auto(
            PsyLoopMetric::new(fast_ssim2::zenpsy::Ssimulacra2).into_external(),
            d,
            7,
            3,
        );
        ssim_bytes[idx] = b.len();
        let dec = decode_jxl_to_linear_planes(&b, w, h, &format!("ssim2-d{d}"));
        ssim_losses[idx] =
            score_linear_planes_loss(&fast_ssim2::zenpsy::Ssimulacra2, &ref_lin, &dec, w, h);
        let ratio = ssim_bytes[idx] as f64 / ba_bytes[idx] as f64;
        assert!(
            (0.40..=2.50).contains(&ratio),
            "ssimulacra2 Auto bytes ratio out of band at d={d}: {} vs {} ({ratio:.2}x)",
            ssim_bytes[idx],
            ba_bytes[idx]
        );
    }
    assert!(
        ssim_bytes[0] > ssim_bytes[1] && ssim_bytes[1] > ssim_bytes[2],
        "ssimulacra2 Auto bytes must strictly decrease with distance: {ssim_bytes:?}"
    );
    assert!(
        ssim_losses[0] < ssim_losses[1] && ssim_losses[1] < ssim_losses[2],
        "ssimulacra2 Auto loss must strictly increase with distance: {ssim_losses:?}"
    );

    // 3. cvvdp (CvvdpSpatial) under pure default Auto policy.
    let mut cv_bytes = [0usize; 3];
    let mut cv_losses = [0.0f64; 3];
    for (idx, &d) in distances.iter().enumerate() {
        let b = encode_auto(
            PsyLoopMetric::new(cvvdp::zenpsy::CvvdpSpatial::default()).into_external(),
            d,
            7,
            3,
        );
        cv_bytes[idx] = b.len();
        let dec = decode_jxl_to_linear_planes(&b, w, h, &format!("cvvdp-d{d}"));
        cv_losses[idx] = score_linear_planes_loss(
            &cvvdp::zenpsy::CvvdpSpatial::default(),
            &ref_lin,
            &dec,
            w,
            h,
        );
        let ratio = cv_bytes[idx] as f64 / ba_bytes[idx] as f64;
        assert!(
            (0.40..=2.50).contains(&ratio),
            "cvvdp Auto bytes ratio out of band at d={d}: {} vs {} ({ratio:.2}x)",
            cv_bytes[idx],
            ba_bytes[idx]
        );
    }
    assert!(
        cv_bytes[0] > cv_bytes[1] && cv_bytes[1] > cv_bytes[2],
        "cvvdp Auto bytes must strictly decrease with distance: {cv_bytes:?}"
    );
    assert!(
        cv_losses[0] < cv_losses[1] && cv_losses[1] < cv_losses[2],
        "cvvdp Auto loss must strictly increase with distance: {cv_losses:?}"
    );

    // 4a. Display-aware CVVDP under default Auto: HDR TV switches to DisplayConfig::Tv
    // target (0.2483 vs 0.0724 at d=2.0), keeping nominal d=2.0 bitrate-coherent instead
    // of exploding 3-20x when D_px scales up on a 3000-nit 5-lux OLED.
    let cv_hdr_auto = encode_auto(
        PsyLoopMetric::new(cvvdp::zenpsy::CvvdpSpatial::new(
            cvvdp::display::DisplayPreset::LgOled2026HdrPq,
        ))
        .into_external(),
        2.0,
        7,
        3,
    );
    let _ = decode_jxl_to_linear_planes(&cv_hdr_auto, w, h, "cvvdp-hdr-auto-d2");
    let hdr_ratio = cv_hdr_auto.len() as f64 / ba_bytes[1] as f64;
    assert!(
        (0.40..=2.50).contains(&hdr_ratio),
        "HDR TV CVVDP Auto bytes ratio out of band at d=2.0: {} vs {} ({hdr_ratio:.2}x)",
        cv_hdr_auto.len(),
        ba_bytes[1]
    );

    // 4b. Fixed JOD-deficit sensitivity across displays: holding Delta-JOD = 0.0724 fixed,
    // the 3000-nit 5-lux HDR OLED reveals artifacts more strongly than the 200-nit 250-lux
    // SDR desktop monitor and therefore requires strictly more bytes.
    let encode_fixed_jod = |preset: cvvdp::display::DisplayPreset| {
        let metric = PsyLoopMetric::new(cvvdp::zenpsy::CvvdpSpatial::new(preset)).into_external();
        LossyConfig::new(2.0)
            .with_effort(7)
            .with_butteraugli_iters(3)
            .with_perceptual_target_score(Some(0.0724))
            .encode_request(w as u32, h as u32, PixelLayout::Rgb8)
            .with_external_metric(&metric)
            .encode(&px)
            .unwrap()
    };
    let cv_sdr_fixed = encode_fixed_jod(cvvdp::display::DisplayPreset::Standard4k);
    let cv_hdr_fixed = encode_fixed_jod(cvvdp::display::DisplayPreset::LgOled2026HdrPq);
    let _ = decode_jxl_to_linear_planes(&cv_sdr_fixed, w, h, "cvvdp-sdr-fixed-jod");
    let _ = decode_jxl_to_linear_planes(&cv_hdr_fixed, w, h, "cvvdp-hdr-fixed-jod");
    assert!(
        cv_hdr_fixed.len() > cv_sdr_fixed.len(),
        "At fixed JOD deficit (0.0724), HDR OLED must spend strictly more bytes than SDR Standard4k: {} vs {}",
        cv_hdr_fixed.len(),
        cv_sdr_fixed.len()
    );

    // 5. Multi-seed effort=10 coherence on 64x64 for all 3 published crates under default Auto.
    let (sw, sh) = (64usize, 64usize);
    let small_px = multi_region_rgb(sw, sh);
    for (name, ext) in [
        (
            "margarine",
            PsyLoopMetric::new(margarine::zenpsy::MargarineMetric::default()).into_external(),
        ),
        (
            "ssimulacra2",
            PsyLoopMetric::new(fast_ssim2::zenpsy::Ssimulacra2).into_external(),
        ),
        (
            "cvvdp",
            PsyLoopMetric::new(cvvdp::zenpsy::CvvdpSpatial::default()).into_external(),
        ),
    ] {
        let encoded = LossyConfig::new(2.0)
            .with_effort(10)
            .with_butteraugli_iters(2)
            .encode_request(sw as u32, sh as u32, PixelLayout::Rgb8)
            .with_external_metric(&ext)
            .encode(&small_px)
            .unwrap();
        let _ = decode_jxl_to_linear_planes(&encoded, sw, sh, &format!("{name}-e10-d2"));
    }
}
