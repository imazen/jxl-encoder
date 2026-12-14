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
    found = os.environ.get("DJXL_BIN") or shutil.which("djxl")
    assert found, "djxl binary not found (set DJXL_BIN or put djxl on PATH)"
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
    assert mae < 12.0, f"unexpectedly high MAE {mae}"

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

    # Wrap via zenpsy.PyMetric carrying jxl_steering metadata -> triggers PowerLaw + Role-4 skip_scores!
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
