"""Cross-wheel color and metric integration with independent JXL readback."""

import os
import runpy
from pathlib import Path

import numpy as np
import pytest

from jxl_encoder_py import encode
from zenpsy import MeanAbsDiff, Mse, Psnr, PyMetric, score


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
PIPELINE = runpy.run_path(str(EXAMPLES / "e2e_zenpixels_zenpsy_jxl.py"))
POWER_LAW = {"scale": 14.0, "exponent": 1.0, "block_p_norm": 2.0}


@pytest.fixture(scope="module")
def reference():
    frame = PIPELINE["make_source"]()
    assert (frame.width, frame.height, frame.orientation) == (128, 112, 1)
    assert frame.to_numpy().shape == (112, 128, 3)
    return frame


def readback(stream, reference, directory):
    outputs = []
    djxl = os.environ.get("DJXL_PATH") or os.environ.get("DJXL_BIN") or "djxl"
    for name, decoder, threads in (
        ("jxl-rs", os.environ.get("JXL_RS_PATH", "jxl_cli"), "--num-threads=1"),
        ("djxl", djxl, "--num_threads=1"),
    ):
        frame = PIPELINE["decode_frame"](stream, directory, decoder=decoder, name=name, threads=threads)
        assert (frame.width, frame.height) == (reference.width, reference.height)
        psnr = score(Psnr(), reference, frame).primary_score().value
        assert psnr > 23, (name, psnr)
        outputs.append(frame)
    return outputs


@pytest.mark.parametrize("input_format,dtype", [("linear_bt709", np.float32), ("srgb8", np.uint8)])
def test_python_metric_with_both_input_formats(reference, tmp_path, input_format, dtype):
    prepared = []
    observed = []

    def prepare(array):
        assert array.dtype == dtype
        assert array.shape == reference.to_numpy().shape
        prepared.append(array.copy())
        return array.astype(np.float32) / (255 if dtype == np.uint8 else 1)

    def evaluate(state, cand, *, want_score, map_keys):
        assert cand.dtype == dtype and cand.shape == state.shape
        observed.append(want_score)
        error = np.abs(state - cand.astype(np.float32) / (255 if dtype == np.uint8 else 1)).mean(axis=2)
        return (error.mean() if want_score else None), {key: error for key in map_keys}

    metric = PyMetric("abs_error", evaluate, prepare_fn=prepare, input_format=input_format)
    stream = encode(reference, psy_metric=metric, steering=POWER_LAW, distance=0.4)
    assert len(prepared) == 1 and observed and False in observed
    if input_format == "srgb8":
        np.testing.assert_array_equal(prepared[0], reference.to_numpy())
    readback(stream, reference, tmp_path)


@pytest.mark.parametrize("metric", [Mse(), MeanAbsDiff(), Psnr()])
def test_native_metrics(reference, tmp_path, metric):
    target_loss = 0.008 if isinstance(metric, MeanAbsDiff) else 0.002
    stream = encode(
        reference, psy_metric=metric, distance=0.5,
        steering={"tile_scale": 1.0, "target_loss": target_loss},
    )
    _, decoded = readback(stream, reference, tmp_path)
    measured = score(metric, reference, decoded, native_map=not isinstance(metric, Psnr))
    for m in measured.maps():
        assert m.normalization == ("additive_share" if isinstance(metric, Mse) else "density")
        assert m.mean_rect_density(0, 0, reference.width, reference.height) == pytest.approx(
            measured.primary_score().value, rel=1e-6
        )


def test_torch_saliency_preserves_either_region(reference, tmp_path):
    half = reference.width // 2
    losses = []
    for left in (True, False):
        metric, cue = PIPELINE["metric_for_region"](reference, left=left)
        stream = encode(reference, psy_metric=metric, steering=POWER_LAW, distance=0.5)
        arm = []
        for decoded in readback(stream, reference, tmp_path):
            mse_map = score(Mse(), reference, decoded, native_map=True).primary_map()
            arm.append(tuple(
                mse_map.mean_rect_density(x, 0, half, reference.height) for x in (0, half)
            ))
            assert cue.mean_rect(0 if left else half, 0, half, reference.height) == 1.0
        losses.append(arm)
    for left, right in zip(*losses):
        assert left[0] < right[0]
        assert right[1] < left[1]


def test_encoder_examples(reference, tmp_path, monkeypatch):
    output = tmp_path / "torch.jxl"
    script = EXAMPLES / "encode_pytorch_metric.py"
    monkeypatch.setattr("sys.argv", [str(script), str(output)])
    runpy.run_path(str(script), run_name="__main__")
    assert output.read_bytes()[:2] == b"\xff\x0a"
    runpy.run_path(str(EXAMPLES / "e2e_zenpixels_zenpsy_jxl.py"), run_name="__main__")
