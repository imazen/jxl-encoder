"""Convert a Display P3 RGBA frame, steer a JPEG XL encode, and score its decode."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

import jxl_encoder_py
from zenpixels import Frame, PixelFormat, builtin_icc_profile
from zenpsy import Mse, PyCueModel, PyMetric, analyze_cues, score


def make_source():
    rng = np.random.default_rng(51)
    tile = rng.integers(40, 208, (112, 64, 4), dtype=np.uint8)
    tile[..., 3] = 150 + tile[..., 3] // 2
    rgba = np.rot90(np.concatenate([tile, tile], axis=1))
    image = Image.fromarray(rgba)
    image.info["icc_profile"] = builtin_icc_profile("display_p3")
    image.getexif()[274] = 6
    source = Frame.from_pil(image)
    linear = source.apply_orientation().convert_to(
        PixelFormat.RGBF32_LINEAR, policy="working_linear", alpha_matte=(0.1, 0.1, 0.1)
    )
    return linear.convert_to(PixelFormat.RGB8_SRGB, policy="codec_fit")


class WeightedError(torch.nn.Module):
    def __init__(self, saliency):
        super().__init__()
        self.register_buffer("weights", 0.25 + 7.75 * saliency)

    def forward(self, reference, candidate, *, want_score=True, map_keys=None):
        error = (torch.from_numpy(reference) - torch.from_numpy(candidate)).abs().mean(dim=2)
        weighted = error * self.weights
        value = weighted.mean() if want_score else None
        return value, weighted if map_keys is not None else None


def metric_for_region(reference, *, left):
    def saliency(rgb):
        h, w = rgb.shape[:2]
        mask = torch.zeros(h, w)
        mask[:, :w // 2] = float(left)
        mask[:, w // 2:] = float(not left)
        return mask

    cue = analyze_cues(PyCueModel("region_of_interest", saliency), reference).cue("saliency")
    return PyMetric("weighted_error", WeightedError(cue.to_torch()), input_format="linear_bt709"), cue


def decode_frame(stream, directory, *, decoder="djxl", name="decoded", threads="--num_threads=1"):
    jxl = directory / f"{name}.jxl"
    png = directory / f"{name}.png"
    jxl.write_bytes(stream)
    subprocess.run(
        [decoder, str(jxl), str(png), threads], check=True, capture_output=True, timeout=30
    )
    with Image.open(png) as decoded:
        return Frame.from_pil(decoded).convert_to(PixelFormat.RGB8_SRGB, policy="codec_fit")


def main():
    reference = make_source()
    metric, cue = metric_for_region(reference, left=True)
    stream = jxl_encoder_py.encode(
        reference, psy_metric=metric, distance=0.5, effort=7,
        steering={"scale": 14.0, "exponent": 1.0, "block_p_norm": 2.0},
    )
    with TemporaryDirectory() as directory:
        decoded = decode_frame(
            stream, Path(directory), decoder=os.environ.get("DJXL_PATH", "djxl"), name="djxl"
        )
    error = score(Mse(), reference, decoded, native_map=True)
    mse = error.primary_score().value
    weighted = error.primary_map().cue_weighted_mean_rect_density(
        cue, 0, 0, reference.width, reference.height, 1.0
    )
    print(f"{len(stream)} JXL bytes, MSE {mse:.6f}, saliency-weighted error {weighted:.6f}")


if __name__ == "__main__":
    main()
