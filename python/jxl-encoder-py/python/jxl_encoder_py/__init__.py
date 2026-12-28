"""Python bindings for jxl-encoder with pluggable zenpsy-api / PyTorch loop metrics."""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as np

from jxl_encoder_py._jxl_encoder_py import _encode_raw

__all__ = ["encode"]

_MAP_CODES = {"density": 0, "additive_share": 1, "diagnostic_field": 2}


def _to_numpy(obj: Any) -> np.ndarray:
    if hasattr(obj, "to_numpy") and callable(obj.to_numpy):
        return np.asarray(obj.to_numpy())
    if hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "numpy"):
        t = obj.detach().cpu()
        if hasattr(t, "contiguous"):
            t = t.contiguous()
        return np.asarray(t.numpy())
    if isinstance(obj, np.ndarray):
        return obj
    arr = np.asarray(obj)
    if arr.ndim >= 2:
        return arr
    if hasattr(obj, "data"):
        return np.asarray(obj.data)
    raise TypeError(
        "image must be a numpy.ndarray, torch.Tensor, PIL.Image, or zenpixels.Frame"
    )


def _to_2d_f32(obj: Any) -> np.ndarray:
    arr = np.ascontiguousarray(_to_numpy(obj), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"expected non-empty 2D map, got shape {arr.shape}")
    return arr


def _to_scalar(val: Any) -> float:
    return float(val.item()) if hasattr(val, "item") and callable(val.item) else float(val)


def _inspect_eval(fn: Any) -> tuple[bool, bool, bool, bool]:
    target = fn.forward if hasattr(fn, "forward") and callable(fn.forward) else fn
    try:
        params = list(inspect.signature(target).parameters.values())
    except (TypeError, ValueError):
        return (False, False, False, False)
    var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    kw_names = {
        p.name
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    pos_count = sum(
        p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for p in params
    )
    wm = var_kw or "want_map" in kw_names
    ws = var_kw or "want_score" in kw_names
    mk = var_kw or "map_keys" in kw_names
    return (wm, ws, mk, not (wm or ws or mk) and pos_count >= 3)


def _parse_steering(steering: Any) -> tuple[int, float, float, float, float | None]:
    if steering is None:
        return (0, 0.0, 0.0, 0.0, None)
    if isinstance(steering, str):
        s = steering.strip().lower().replace("-", "_")
        codes = {"auto": 0, "butteraugli": 1, "zensim_a": 2}
        if s in codes:
            return (codes[s], 0.0, 0.0, 0.0, None)
        raise ValueError(f"unknown steering policy: {steering!r}")
    if isinstance(steering, dict):
        if "scale" in steering:
            return (3, float(steering["scale"]), float(steering["exponent"]), float(steering["block_p_norm"]), None)
        if "tile_scale" in steering:
            tl = steering.get("target_loss")
            return (4, float(steering["tile_scale"]), 0.0, 0.0, None if tl is None else float(tl))
        raise ValueError("steering dict must specify {scale, exponent, block_p_norm} or {tile_scale, target_loss}")
    raise TypeError("steering must be None, str, or dict")


def _encode_pool(s: str) -> int:
    s = s.strip().lower()
    if s == "max":
        return 255
    if s.startswith("lp(") and s.endswith(")"):
        return max(1, min(254, int(s[3:-1])))
    return 0


def _adapt_builtin_metric(metric: Any):
    try:
        import zenpsy
    except ModuleNotFoundError as exc:
        if exc.name != "zenpsy":
            raise
        return None

    if not isinstance(metric, (zenpsy.Mse, zenpsy.MeanAbsDiff, zenpsy.Psnr)):
        return None

    # PSNR is a monotonic transform of MSE. Its squared error supplies both
    # the finite encoder loss and the spatial information that PSNR lacks.
    loss_metric = zenpsy.Mse() if isinstance(metric, zenpsy.Psnr) else metric
    (score_spec,) = loss_metric.score_specs()
    (map_spec,) = loss_metric.map_specs()

    def prepare(ref):
        return zenpsy.prepare_reference(loss_metric, (ref.transpose(2, 0, 1), "RGBF32_LINEAR"))

    def evaluate(prepared, cand, want_map, want_score, map_keys):
        result = prepared.score(
            (cand.transpose(2, 0, 1), "RGBF32_LINEAR"), map_keys=map_keys, skip_scores=not want_score
        )
        value = result.primary_score().value if want_score else None
        return value, [(m.key, m.to_numpy()) for m in result.maps()]

    return (
        score_spec.key,
        map_spec.key,
        evaluate,
        prepare,
        [0, _MAP_CODES[map_spec.map_normalization], _encode_pool(map_spec.spatial_pooling), 0, 0],
        score_spec.perfect,
        [],
    )


def _adapt_metric(metric: Any):
    eval_fn = getattr(metric, "evaluate_fn", None)
    if eval_fn is None:
        ev = getattr(metric, "evaluate", None)
        eval_fn = ev if callable(ev) else (metric if callable(metric) else None)
    if eval_fn is None:
        builtin = _adapt_builtin_metric(metric)
        if builtin is None:
            raise TypeError("psy_metric must be a zenpsy metric, nn.Module, or callable")
        return builtin
    prep_fn = getattr(metric, "prepare_fn", None)
    if prep_fn is None:
        pr = getattr(metric, "prepare", None)
        prep_fn = pr if callable(pr) else None

    map_key = str(getattr(metric, "map_key", "diffmap") or "diffmap")
    wm_kw, ws_kw, mk_kw, pos3 = _inspect_eval(eval_fn)

    def wrapped_eval(state: Any, cand: np.ndarray, want_map: bool, want_score: bool, map_keys: list[str] | None):
        if wm_kw or ws_kw or mk_kw:
            kw: dict[str, Any] = {}
            if wm_kw:
                kw["want_map"] = want_map
            if ws_kw:
                kw["want_score"] = want_score
            if mk_kw:
                kw["map_keys"] = map_keys
            res = eval_fn(state, cand, **kw)
        elif pos3:
            res = eval_fn(state, cand, want_map)
        else:
            res = eval_fn(state, cand)
        if isinstance(res, tuple) and len(res) == 2:
            score_obj, map_obj = res
            score = None if score_obj is None else _to_scalar(score_obj)
            if map_obj is None:
                maps: list[tuple[str, np.ndarray]] = []
            elif isinstance(map_obj, dict):
                maps = [(str(k), _to_2d_f32(v)) for k, v in map_obj.items()]
            else:
                maps = [(map_key, _to_2d_f32(map_obj))]
            return score, maps
        return _to_scalar(res), []

    name = str(getattr(metric, "name", "py_metric") or "py_metric")
    perfect = getattr(metric, "perfect", 0.0)
    js = getattr(metric, "jxl_steering", None)
    jt = getattr(metric, "jxl_target", None)
    id_cfg: list[tuple[str, str]] = [("py.name", name)]
    if isinstance(js, dict):
        warnings.warn(
            "metric.jxl_steering metadata is ignored under Auto steering (pass steering={...} explicitly for PowerLaw)",
            UserWarning,
            stacklevel=3,
        )
        id_cfg += [
            ("jxl.steering.scale", str(float(js["scale"]))),
            ("jxl.steering.exponent", str(float(js["exponent"]))),
            ("jxl.steering.block_p_norm", str(float(js["block_p_norm"]))),
        ]
    if isinstance(jt, dict):
        warnings.warn(
            "metric.jxl_target metadata is ignored under Auto steering (pass target_score=... explicitly)",
            UserWarning,
            stacklevel=3,
        )
        id_cfg += [
            ("jxl.target.scale", str(float(jt["scale"]))),
            ("jxl.target.exponent", str(float(jt["exponent"]))),
        ]
    back_codes = {"cpu": 0, "cuda": 1, "mps": 2, "metal": 3, "wgpu": 4}
    back_key = str(getattr(metric, "backend", "cpu") or "cpu").lower().split(":")[0]
    norm_code = _MAP_CODES.get(str(getattr(metric, "map_normalization", "density") or "density").lower(), 0)
    pool_code = _encode_pool(str(getattr(metric, "spatial_pooling", "mean") or "mean"))
    back_code = back_codes.get(back_key, 5)
    higher = str(getattr(metric, "direction", "lower") or "lower").lower() == "higher"
    srgb8 = getattr(metric, "input_format", None) == "srgb8"
    return (
        name,
        map_key,
        wrapped_eval,
        prep_fn,
        [int(higher), norm_code, pool_code, back_code, int(srgb8)],
        None if perfect is None else float(perfect),
        id_cfg,
    )


def encode(
    image: Any,
    *,
    distance: float = 1.0,
    effort: int = 7,
    lossless: bool = False,
    format: str = "srgb8",
    psy_metric: Any = None,
    steering: Any = None,
    target_score: float | None = None,
) -> bytes:
    """Encode an image to JPEG XL bytes, optionally steered by a Python/PyTorch metric."""
    fmt = format.strip().lower().replace("-", "_")
    if fmt == "srgb8" and hasattr(image, "format") and hasattr(image.format, "name"):
        if "F32_LINEAR" in str(image.format.name).upper():
            fmt = "linear_f32"
    arr = np.ascontiguousarray(_to_numpy(image))
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"expected image shape (H, W, 3|4), got {arr.shape}")
    h, w, c = arr.shape
    if fmt in ("srgb8", "rgb8", "rgba8", "rgb8_srgb", "rgba8_srgb"):
        if arr.dtype != np.uint8:
            raise ValueError(f"format={format!r} requires uint8 array, got {arr.dtype}")
        layout = 0 if c == 3 else 1
    elif fmt in ("linear_f32", "linear", "rgbf32_linear", "rgbaf32_linear", "f32"):
        if arr.dtype != np.float32:
            raise ValueError(f"format={format!r} requires float32 array, got {arr.dtype}")
        layout = 2 if c == 3 else 3
    else:
        raise ValueError(f"unknown format: {format!r} (expected 'srgb8' or 'linear_f32')")
    metric_tuple = _adapt_metric(psy_metric) if psy_metric is not None else None
    steering_tuple = _parse_steering(steering)
    return _encode_raw(
        arr.tobytes(),
        (int(w), int(h), layout, int(effort), bool(lossless)),
        float(distance),
        metric_tuple,
        steering_tuple,
        None if target_score is None else float(target_score),
    )
