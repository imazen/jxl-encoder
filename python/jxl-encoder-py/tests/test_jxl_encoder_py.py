import builtins
from types import SimpleNamespace

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

import jxl_encoder_py
import zenpixels
import zenpsy


def _djxl_bin() -> Path:
    found = os.environ.get("DJXL_PATH") or os.environ.get("DJXL_BIN") or shutil.which("djxl")
    assert found, "djxl binary not found (set DJXL_PATH or put djxl on PATH)"
    path = Path(found)
    assert path.is_file(), f"djxl oracle missing at {path}"
    return path


def decode_with_djxl(jxl_bytes: bytes) -> np.ndarray:
    djxl = _djxl_bin()
    with tempfile.TemporaryDirectory() as td:
        jxl_path = Path(td) / "out.jxl"
        png_path = Path(td) / "out.png"
        jxl_path.write_bytes(jxl_bytes)
        proc = subprocess.run(
            [str(djxl), str(jxl_path), str(png_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"djxl failed ({proc.returncode}): {proc.stderr}"
        return np.asarray(Image.open(png_path))


def make_textured_image(h: int = 128, w: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(12345)
    # Rich multi-frequency texture on both left and right halves so quantizer
    # steering produces clear, symmetric regional distortion shifts.
    base_r = (110 + 45 * np.sin(xx * 0.27) * np.cos(yy * 0.23) + rng.integers(-28, 29, (h, w)))
    base_g = (120 + 45 * np.cos(xx * 0.19 + yy * 0.31) + rng.integers(-28, 29, (h, w)))
    base_b = (115 + 45 * np.sin((xx + yy) * 0.21) + rng.integers(-28, 29, (h, w)))
    return np.stack(
        [np.clip(base_r, 0, 255), np.clip(base_g, 0, 255), np.clip(base_b, 0, 255)],
        axis=2,
    ).astype(np.uint8)


def test_basic_numpy_pillow_torch_frame_and_djxl_decode():
    img = make_textured_image(64, 80)

    # 1. NumPy uint8 lossy
    jxl_np = jxl_encoder_py.encode(img, distance=1.5, effort=7)
    dec_np = decode_with_djxl(jxl_np)
    assert dec_np.shape == img.shape
    mae = float(np.mean(np.abs(dec_np.astype(np.float32) - img.astype(np.float32))))
    # make_textured_image adds [-28, +28] uniform white noise per pixel; at d=1.5,
    # reference cjxl v0.13.0 gets MAE ~12.163 (gaborish=1) / ~12.402 (gaborish=0).
    assert mae < 13.0, f"unexpectedly high MAE {mae}"

    # 2. Pillow Image -> byte-identical to NumPy
    jxl_pil = jxl_encoder_py.encode(Image.fromarray(img, "RGB"), distance=1.5, effort=7)
    assert jxl_pil == jxl_np

    # 3. PyTorch Tensor (including non-contiguous view) -> byte-identical to NumPy
    t_img = torch.from_numpy(img).permute(1, 0, 2).contiguous().permute(1, 0, 2)
    assert not t_img.is_contiguous()
    jxl_torch = jxl_encoder_py.encode(t_img, distance=1.5, effort=7)
    assert jxl_torch == jxl_np

    # 4. zenpixels.Frame -> byte-identical to NumPy
    frame = zenpixels.Frame.from_numpy(img, format=zenpixels.PixelFormat.RGB8_SRGB)
    jxl_frame = jxl_encoder_py.encode(frame, distance=1.5, effort=7)
    assert jxl_frame == jxl_np

    # 5. Linear f32 tensor encode + djxl decode
    lin = (img.astype(np.float32) / 255.0) ** 2.2
    jxl_f32 = jxl_encoder_py.encode(torch.from_numpy(lin), distance=1.5, effort=7, format="linear_f32")
    dec_f32 = decode_with_djxl(jxl_f32)
    assert dec_f32.shape == img.shape

    # 6. Lossless roundtrip is bit-exact via djxl!
    jxl_ll = jxl_encoder_py.encode(img, lossless=True, effort=5)
    dec_ll = decode_with_djxl(jxl_ll)
    assert np.array_equal(dec_ll, img)


def test_numpy_downsampled_block_map_prepare_once_and_skip_scores():
    img = make_textured_image(64, 64)
    prep_calls = []
    want_score_log = []
    map_shapes = []

    def prepare_fn(ref_lin: np.ndarray) -> np.ndarray:
        assert ref_lin.dtype == np.float32 and ref_lin.shape == (64, 64, 3)
        prep_calls.append(ref_lin.shape)
        return ref_lin.copy()

    def evaluate_fn(ref_state: np.ndarray, cand_lin: np.ndarray, *, want_score=True, map_keys=None):
        want_score_log.append(want_score)
        diff = np.mean(np.abs(ref_state - cand_lin), axis=2)  # (64, 64)
        # Native (H/8, W/8) = (8, 8) spatial block map
        block_map = diff.reshape(8, 8, 8, 8).mean(axis=(1, 3)).astype(np.float32)
        map_shapes.append(block_map.shape)
        scalar = float(block_map.mean()) if want_score else None
        return scalar, block_map

    # Wrap via zenpsy.PyMetric -> uses scale-free Auto steering + Role-4 skip_scores!
    metric = zenpsy.PyMetric(
        "block8_mad",
        evaluate_fn,
        prepare_fn=prepare_fn,
        direction="lower",
        perfect=0.0,
        scale="perceptual_distance",
        map_key="diffmap",
        map_normalization="density",
        spatial_pooling="mean",
        jxl_steering={"scale": 25.0, "exponent": 0.5, "block_p_norm": 2.0},
    )

    jxl_bytes = jxl_encoder_py.encode(img, distance=2.5, effort=7, psy_metric=metric)
    dec = decode_with_djxl(jxl_bytes)
    assert dec.shape == img.shape
    assert len(prep_calls) == 1, f"prepare() must run exactly once, got {len(prep_calls)}"
    assert any(ws is False for ws in want_score_log), (
        f"expected want_score=False (skip_scores) on non-final Role-4 passes, saw {want_score_log}"
    )
    assert all(sh == (8, 8) for sh in map_shapes)


def test_pytorch_nn_module_regional_spatial_steering_and_djxl_decode():
    torch.manual_seed(42)
    img = make_textured_image(128, 128)

    class RegionalConvMetric(nn.Module):
        def __init__(self, weight_map: torch.Tensor):
            super().__init__()
            # Fixed multi-channel filter bank (shared across left/right arms)
            self.conv = nn.Conv2d(3, 6, kernel_size=3, padding=1, bias=False)
            self.weight_map = weight_map  # (H, W) float32 tensor
            self.prep_calls = 0
            self.eval_calls = 0

        def prepare(self, ref_lin: np.ndarray) -> torch.Tensor:
            self.prep_calls += 1
            with torch.no_grad():
                x = torch.from_numpy(ref_lin).permute(2, 0, 1).unsqueeze(0).float()
                return self.conv(x)

        def forward(self, ref_feat: torch.Tensor, cand_lin: np.ndarray, *, want_score=True, map_keys=None):
            self.eval_calls += 1
            with torch.no_grad():
                y = torch.from_numpy(cand_lin).permute(2, 0, 1).unsqueeze(0).float()
                cand_feat = self.conv(y)
                err_map = (ref_feat - cand_feat).pow(2).mean(dim=1).squeeze(0).sqrt()  # (H, W)
                weighted_map = err_map * self.weight_map
                loss = weighted_map.mean() if want_score else None
                return loss, weighted_map

    # Build two identical conv nets differing ONLY in regional spatial weights:
    # left_net penalizes left half 8x more; right_net penalizes right half 8x more.
    w_left = torch.ones((128, 128), dtype=torch.float32)
    w_left[:, :64] = 8.0
    w_left[:, 64:] = 0.25

    w_right = torch.ones((128, 128), dtype=torch.float32)
    w_right[:, :64] = 0.25
    w_right[:, 64:] = 8.0

    left_net = RegionalConvMetric(w_left)
    right_net = RegionalConvMetric(w_right)
    right_net.conv.load_state_dict(left_net.conv.state_dict())

    steering = {"scale": 14.0, "exponent": 1.0, "block_p_norm": 2.0}
    jxl_left = jxl_encoder_py.encode(img, distance=3.0, effort=7, psy_metric=left_net, steering=steering)
    jxl_right = jxl_encoder_py.encode(img, distance=3.0, effort=7, psy_metric=right_net, steering=steering)

    assert left_net.prep_calls == 1 and left_net.eval_calls >= 2
    assert right_net.prep_calls == 1 and right_net.eval_calls >= 2
    assert jxl_left != jxl_right, "regional spatial weights must produce distinct JXL bitstreams"

    dec_left = decode_with_djxl(jxl_left)
    dec_right = decode_with_djxl(jxl_right)
    assert dec_left.shape == img.shape and dec_right.shape == img.shape

    ref_f = img.astype(np.float32)
    err_l_on_left = float(np.mean(np.abs(dec_left[:, :64, :].astype(np.float32) - ref_f[:, :64, :])))
    err_l_on_right = float(np.mean(np.abs(dec_left[:, 64:, :].astype(np.float32) - ref_f[:, 64:, :])))
    err_r_on_left = float(np.mean(np.abs(dec_right[:, :64, :].astype(np.float32) - ref_f[:, :64, :])))
    err_r_on_right = float(np.mean(np.abs(dec_right[:, 64:, :].astype(np.float32) - ref_f[:, 64:, :])))

    print(
        f"PyTorch regional steering MAE: "
        f"left-weighted=(L:{err_l_on_left:.3f}, R:{err_l_on_right:.3f}, {len(jxl_left)}B), "
        f"right-weighted=(L:{err_r_on_left:.3f}, R:{err_r_on_right:.3f}, {len(jxl_right)}B)"
    )

    # Left-weighted encode MUST preserve the left half significantly better than the right half,
    # and vice versa for the right-weighted encode!
    assert err_l_on_left < err_r_on_left, (
        f"expected left-weighted left MAE ({err_l_on_left:.3f}) < right-weighted left MAE ({err_r_on_left:.3f})"
    )
    assert err_r_on_right < err_l_on_right, (
        f"expected right-weighted right MAE ({err_r_on_right:.3f}) < left-weighted right MAE ({err_l_on_right:.3f})"
    )


@pytest.mark.parametrize(
    "aliases,dtype,channels,options",
    [
        (("srgb8", "rgb8", "rgba8", "rgb8_srgb", "rgba8_srgb"), np.uint8, 4, {"lossless": True}),
        (("linear_f32", "linear", "rgbf32_linear", "rgbaf32_linear", "f32"), np.float32, 4, {}),
    ],
)
def test_format_aliases(aliases, dtype, channels, options):
    image = np.full((16, 20, channels), 1, dtype=dtype)
    first, *other_aliases = aliases
    expect = jxl_encoder_py.encode(image, format=first, **options)
    for alias in other_aliases:
        assert jxl_encoder_py.encode(image, format=alias, **options) == expect
    if dtype == np.float32:
        frame = zenpixels.Frame.from_numpy(image, format="RGBAF32_LINEAR")
        assert jxl_encoder_py.encode(frame) == expect
    else:
        np.testing.assert_array_equal(decode_with_djxl(expect), image)


def test_array_coercion_protocols():
    array = np.ones((3, 5), dtype=np.uint8)
    for wrapped in (
        SimpleNamespace(data=array),
        SimpleNamespace(to_numpy=False, data=array),
        SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: array)),
                        cpu=True, numpy=True),
        array.tolist(),
    ):
        np.testing.assert_array_equal(jxl_encoder_py._to_numpy(wrapped), array)
    with pytest.raises(TypeError, match="image must be"):
        jxl_encoder_py._to_numpy(object())


@pytest.mark.parametrize(
    "image,fmt,error",
    [
        (np.zeros((2, 2)), "srgb8", "expected image shape"),
        (np.zeros((2, 2, 2)), "srgb8", "expected image shape"),
        (np.zeros((2, 2, 3)), "srgb8", "requires uint8"),
        (np.zeros((2, 2, 3)), "linear_f32", "requires float32"),
        (np.zeros((2, 2, 3)), "xyz", "unknown format"),
        (np.zeros((0, 2, 3), dtype=np.uint8), "srgb8", "zero|dimension|empty"),
    ],
)
def test_invalid_input(image, fmt, error):
    with pytest.raises(ValueError, match=error):
        jxl_encoder_py.encode(image, format=fmt)


@pytest.mark.parametrize(
    "steering",
    [
        None, "auto", "butteraugli", " Zensim-A ",
        {"scale": 15.0, "exponent": 0.5, "block_p_norm": 2.0},
        {"tile_scale": 1.0},
        {"tile_scale": 1.0, "target_loss": 0.05},
    ],
)
def test_steering_policies(steering):
    image = make_textured_image(32, 40)

    def evaluate(ref, cand, **kwargs):
        diff = np.abs(ref - cand).mean(axis=2)
        return diff.mean() if kwargs["want_score"] else None, {"diffmap": diff, "second": diff / 2}

    wrapped = zenpsy.PyMetric(
        "ordered_diff", evaluate, backend="cuda:0",
        spatial_pooling="max" if steering == "butteraugli" else "lp(2)",
        jxl_target={"scale": 0.05, "exponent": 1.0},
    )
    stream = jxl_encoder_py.encode(image, psy_metric=wrapped, steering=steering, target_score=0.08)
    assert decode_with_djxl(stream).shape == image.shape


@pytest.mark.parametrize(
    "steering,exception",
    [("invalid", ValueError), ({"exponent": 2}, ValueError), (42, TypeError), ({"scale": 2}, KeyError)],
)
def test_invalid_steering(steering, exception):
    with pytest.raises(exception):
        jxl_encoder_py.encode(make_textured_image(16, 16), steering=steering)


def test_metric_callback_shapes_and_metadata():
    a = np.zeros((3, 4, 3), dtype=np.float32)
    b = np.ones_like(a)
    spatial = np.mean(b, axis=2)
    assert jxl_encoder_py._inspect_eval(iter) == (False, False, False, False)

    def positional(ref, cand, diagnostics, /):
        assert diagnostics
        return np.mean(cand - ref), spatial

    def keyword(ref, cand, *, want_map):
        assert not want_map
        return 1.0, None

    def scalar(ref, cand):
        return 2.0

    for fn, want_map, expect in ((positional, True, 1.0), (keyword, False, 1.0), (scalar, False, 2.0)):
        wrapped = jxl_encoder_py._adapt_metric(SimpleNamespace(
            evaluate=fn, perfect=None, direction="higher", backend="vulkan:1",
            spatial_pooling="max", map_normalization="diagnostic_field",
        ))
        assert wrapped[4] == [1, 2, 255, 5, 0]
        assert wrapped[5] is None
        value, maps = wrapped[2](a, b, want_map, True, None)
        assert value == expect
        assert len(maps) == int(want_map)
        if want_map:
            np.testing.assert_array_equal(maps[0][1], spatial)
    assert jxl_encoder_py._encode_pool("lp(0)") == 1
    assert jxl_encoder_py._encode_pool("lp(999)") == 254
    assert jxl_encoder_py._encode_pool("lp(2") == 0
    with pytest.raises(ValueError, match="non-empty 2D"):
        jxl_encoder_py._to_2d_f32(np.empty((0, 2)))
    with pytest.raises(ValueError, match="non-empty 2D"):
        jxl_encoder_py._to_2d_f32(np.empty((2, 0)))
    with pytest.raises(ValueError, match="non-empty 2D"):
        jxl_encoder_py._to_2d_f32(b)
    with pytest.raises(TypeError, match="psy_metric must be"):
        jxl_encoder_py._adapt_metric(object())


@pytest.mark.parametrize("missing", ["zenpsy", "dependency"])
def test_optional_zenpsy_import(monkeypatch, missing):
    real_import = builtins.__import__

    def import_module(name, *args, **kwargs):
        if name == "zenpsy":
            raise ModuleNotFoundError(name=missing)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_module)
    if missing == "zenpsy":
        with pytest.raises(TypeError, match="psy_metric must be"):
            jxl_encoder_py._adapt_metric(object())
        assert callable(jxl_encoder_py._adapt_metric(lambda r, c: 0.0)[2])
    else:
        with pytest.raises(ModuleNotFoundError) as error:
            jxl_encoder_py._adapt_metric(object())
        assert error.value.name == missing


def test_rust_callback_and_layout_errors():
    img = make_textured_image(32, 40)
    raw = jxl_encoder_py._encode_raw
    policy = (4, 1.0, 0.0, 0.0, None)
    with pytest.raises(ValueError, match="invalid layout"):
        raw(b"", (40, 32, 8, 7, False), 1.0, None, policy, None)

    def broken_prepare(_):
        raise RuntimeError("prepare failed")

    with pytest.raises(ValueError, match="prepare failed"):
        jxl_encoder_py.encode(img, psy_metric=zenpsy.PyMetric("broken", np.add, prepare_fn=broken_prepare))

    def metric(callback):
        return ("error", "diffmap", callback, None, [0, 0, 0, 0, 0], 0.0, [])

    for score, shape, message in (
        (0.1, (32, 40, 1), "expected 2D map"),
        (0.1, (0, 40), "expected non-empty 2D map"),
        (None, (32, 40), "None score"),
    ):
        def callback(*_):
            return score, [("diffmap", np.ones(shape, dtype=np.float32))]

        with pytest.raises(ValueError, match=message):
            raw(img.tobytes(), (40, 32, 0, 7, False), 1.0, metric(callback), policy, None)
