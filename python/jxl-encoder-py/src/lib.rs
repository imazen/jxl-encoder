#![forbid(unsafe_code)]

use jxl_encoder::{
    LosslessConfig, LossyConfig, PixelLayout as L, PsyLoopMetric, PsySteeringPolicy as P,
};
use numpy::{IntoPyArray, PyReadonlyArrayDyn, PyUntypedArrayMethods, ndarray::ArrayD};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use zenpsy_api::helpers::{Assessment, MapData};
use zenpsy_api::{Backend as B, Direction as D, MapNormalization as N, SpatialPooling as S, *};

type MetricArg = (
    String,
    String,
    Py<PyAny>,
    Option<Py<PyAny>>,
    [u8; 5],
    Option<f64>,
    Vec<(String, String)>,
);
type SteerArg = (u8, f32, f32, f32, Option<f32>);

fn ve(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn me(e: impl std::fmt::Display) -> whereat::At<MetricError> {
    whereat::at(MetricError::new(ErrorKind::Internal).with_message(e.to_string()))
}

fn planar_to_hwc<'py>(
    py: Python<'py>,
    f: &FrameView<'_>,
    srgb8: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let FrameView::Planar(p) = f else {
        return Err(ve("expected planar FrameView"));
    };
    let (w, h, ps) = (p.width() as usize, p.height() as usize, p.planes());
    let mut out = vec![0.0f32; h * w * 3];
    for y in 0..h {
        let [r, g, b] = [0, 1, 2].map(|i| ps[i].row_as::<f32>(y as u32));
        let (r, g, b) = (r.map_err(ve)?, g.map_err(ve)?, b.map_err(ve)?);
        for x in 0..w {
            out[(y * w + x) * 3..][..3].copy_from_slice(&[r[x], g[x], b[x]]);
        }
    }
    let shape = vec![h, w, 3];
    if srgb8 {
        let mut encoded = vec![0u8; out.len()];
        linear_srgb::default::linear_to_srgb_u8_slice(&out, &mut encoded);
        let arr = ArrayD::from_shape_vec(shape, encoded).map_err(ve)?;
        return Ok(arr.into_pyarray(py).into_any());
    }
    let arr = ArrayD::from_shape_vec(shape, out).map_err(ve)?;
    Ok(arr.into_pyarray(py).into_any())
}

struct PyMetric {
    id: MetricId,
    eval_fn: Py<PyAny>,
    prep_fn: Option<Py<PyAny>>,
    specs: [ScoreSpec; 2],
    srgb8: bool,
}
struct PyPrepared {
    eval_fn: Py<PyAny>,
    state: Py<PyAny>,
    specs: [ScoreSpec; 2],
    srgb8: bool,
}

impl PyMetric {
    fn from_arg(arg: MetricArg) -> Self {
        let (name, map_key, eval_fn, prep_fn, [hi, nc, pc, bc, input_format], perf, cfg) = arg;
        let dir = if hi != 0 { D::Higher } else { D::Lower };
        let norm = [N::Density, N::AdditiveShare, N::DiagnosticField][usize::from(nc.min(2))];
        let pool = match pc {
            0 => S::Mean,
            255 => S::Max,
            p => S::Lp(p),
        };
        let mk = |k, n| {
            let s = ScoreSpec::new("py", dir)
                .with_key(k)
                .with_scale(ScoreScale::PerceptualDistance)
                .with_map_normalization(n)
                .with_spatial_pooling(pool);
            perf.map_or(s.clone(), |p| s.with_perfect(p))
        };
        let gpu = ["", "cuda", "mps", "metal", "wgpu", "gpu"][usize::from(bc.min(5))];
        let back = if bc == 0 { B::Cpu } else { B::gpu(gpu) };
        let mut id = MetricId::new("py_metric", implementation!(1)).with_backend(back);
        for (k, v) in cfg {
            id = id.with_config(k, v);
        }
        let specs = [mk(name, N::Unspecified), mk(map_key, norm)];
        Self {
            id,
            eval_fn,
            prep_fn,
            specs,
            srgb8: input_format != 0,
        }
    }
}

impl Metric for PyMetric {
    type Output = Assessment;
    fn id(&self) -> MetricId {
        self.id.clone()
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        &self.specs[..1]
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        &self.specs[1..]
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        c: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Assessment> {
        self.warm_reference(r, EvalOpts::new().with_pulse(o.pulse()))?
            .evaluate(c, o)
    }
}

impl PrepareReference for PyMetric {
    type Prepared = PyPrepared;
    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<PyPrepared> {
        opts.checkpoint()?;
        let (state, eval_fn) = Python::attach(|py| -> PyResult<_> {
            let r = planar_to_hwc(py, reference, self.srgb8)?;
            let st = match &self.prep_fn {
                Some(f) => f.call1(py, (r,))?,
                None => r.unbind(),
            };
            Ok((st, self.eval_fn.clone_ref(py)))
        })
        .map_err(me)?;
        Ok(PyPrepared {
            eval_fn,
            state,
            specs: self.specs.clone(),
            srgb8: self.srgb8,
        })
    }
}

impl WarmReference for PyPrepared {
    type Output = Assessment;
    fn score_specs(&self) -> &[ScoreSpec] {
        &self.specs[..1]
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        &self.specs[1..]
    }
    fn evaluate(&mut self, cand: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<Assessment> {
        opts.checkpoint()?;
        let (w, h) = cand.size();
        let mspec = &self.specs[1];
        let keys = match opts.map_request() {
            MapRequest::None => None,
            MapRequest::Named(k) => Some(vec![k]),
            MapRequest::NamedSet(ks) => Some(ks.to_vec()),
            _ => Some(vec![mspec.key()]),
        };
        let (scalar, maps) = Python::attach(|py| -> PyResult<_> {
            let c = planar_to_hwc(py, cand, self.srgb8)?;
            let args = (
                self.state.bind(py),
                &c,
                opts.diagnostics(),
                !opts.skip_scores(),
                keys,
            );
            let res = self.eval_fn.call1(py, args)?;
            let (s, pairs): (Option<f64>, Vec<(String, PyReadonlyArrayDyn<'_, f32>)>) =
                res.extract(py)?;
            let mut out = Vec::with_capacity(pairs.len());
            for (k, ro) in pairs {
                let [mh, mw] = *ro.shape() else {
                    return Err(ve("expected 2D map"));
                };
                let mw_u32 = u32::try_from(mw).map_err(ve)?;
                let mh_u32 = u32::try_from(mh).map_err(ve)?;
                if mw_u32 == 0 || mh_u32 == 0 {
                    return Err(ve("expected non-empty 2D map"));
                }
                let (cw, ch) = (w.div_ceil(mw_u32).max(1), h.div_ceil(mh_u32).max(1));
                let grid = MapGrid::new(w, h)
                    .map_err(ve)?
                    .with_cells(0, 0, cw, ch)
                    .map_err(ve)?;
                let spec = if k == mspec.key() {
                    mspec.clone()
                } else {
                    mspec.clone().with_key(k)
                };
                let vals: Vec<f32> = ro.as_array().iter().copied().collect();
                out.push(MapData::new(spec, vals, (mw, mh), mw, grid).map_err(ve)?);
            }
            Ok((s, out))
        })
        .map_err(me)?;
        match scalar {
            Some(s) => Assessment::new(&self.specs[..1], vec![s], maps),
            None if opts.skip_scores() => Assessment::from_maps(maps),
            None => fail(MetricError::new(ErrorKind::Internal).with_message("None score")),
        }
    }
}

#[pyfunction]
fn _encode_raw<'py>(
    py: Python<'py>,
    bytes: Vec<u8>,
    meta: (u32, u32, u8, u8, bool),
    distance: f32,
    metric: Option<MetricArg>,
    st: SteerArg,
    target_score: Option<f32>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (w, h, lc, effort, lossless) = meta;
    let ls = [L::Rgb8, L::Rgba8, L::RgbLinearF32, L::RgbaLinearF32];
    let layout = *ls
        .get(usize::from(lc))
        .ok_or_else(|| ve("invalid layout"))?;
    let (code, p1, p2, p3, tl) = st;
    let policy = match code {
        1 => P::Butteraugli,
        2 => P::ZensimA,
        3 => P::PowerLaw {
            scale: p1,
            exponent: p2,
            block_p_norm: p3,
        },
        4 => P::RelativeToScore {
            tile_scale: p1,
            target_loss: tl,
        },
        _ => P::Auto,
    };
    let ext = metric.map(|m| {
        PsyLoopMetric::new(PyMetric::from_arg(m))
            .with_policy(policy)
            .into_external()
    });
    let out = py
        .detach(move || {
            if lossless {
                let cfg = LosslessConfig::new().with_effort(effort);
                return cfg.encode_request(w, h, layout).encode(&bytes);
            }
            let mut cfg = LossyConfig::new(distance)
                .with_effort(effort)
                .with_perceptual_target_score(target_score);
            if ext.is_some() && effort < 8 {
                cfg = cfg.with_butteraugli_iters(3);
            }
            let mut req = cfg.encode_request(w, h, layout);
            if let Some(ref m) = ext {
                req = req.with_external_metric(m);
            }
            req.encode(&bytes)
        })
        .map_err(ve)?;
    Ok(PyBytes::new(py, &out))
}

#[pymodule]
fn _jxl_encoder_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_encode_raw, m)?)
}
