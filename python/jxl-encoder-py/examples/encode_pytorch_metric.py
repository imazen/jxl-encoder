"""Encode JPEG XL with a prepared PyTorch edge metric."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import jxl_encoder_py
from zenpsy import PyMetric


class EdgeError(torch.nn.Module):
    @staticmethod
    def prepare(rgb):
        luminance = torch.from_numpy(rgb).mean(dim=2)
        return luminance[:, 1:] - luminance[:, :-1]

    def forward(self, reference_edges, candidate, *, want_score=True, map_keys=None):
        error = (reference_edges - self.prepare(candidate)).abs()
        dense = F.pad(error, (0, 1))
        score = dense.mean() if want_score else None
        return score, {"diffmap": dense} if map_keys is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    rgb = np.random.default_rng(7).integers(24, 224, (64, 96, 3), dtype=np.uint8)
    model = EdgeError()
    metric = PyMetric("edge_error", model, prepare_fn=model.prepare, input_format="linear_bt709")
    stream = jxl_encoder_py.encode(
        rgb, psy_metric=metric, effort=7,
        steering={"scale": 14.0, "exponent": 1.0, "block_p_norm": 2.0},
    )
    args.output.write_bytes(stream)
    print(f"Wrote {len(stream)} bytes to {args.output}")


if __name__ == "__main__":
    main()
