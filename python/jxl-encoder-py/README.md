# jxl-encoder-py

Encode JPEG XL from NumPy arrays, PyTorch tensors, Pillow images, or
`zenpixels.Frame`. A lossy encode can use a Zenpsy metric or a Python
callback to steer the encoder's spatial quantization loop.

## Install from checkouts

In an active Python 3.9+ virtual environment with Rust 1.93 or newer,
run from the encoder repository root. The optional Zenpixels checkout
supplies the color and metric adapters used in the examples.

```sh
python -m pip install ./python/jxl-encoder-py
python -m pip install ../zenpixels/python/zenpixels-py ../zenpixels/python/zenpsy-py
python -m pip install pillow torch
```

For development or to build a wheel:

```sh
python -m pip install maturin
cd python/jxl-encoder-py
maturin develop --release
maturin build --release
```

## Encode an image

```python
from pathlib import Path

from PIL import Image
from jxl_encoder_py import encode
from zenpixels import Frame, PixelFormat
from zenpsy import Mse

with Image.open("photo.png") as image:
    source = Frame.from_pil(image).apply_orientation()
frame = source.convert_to(
    PixelFormat.RGB8_SRGB, policy="codec_fit", alpha_matte=(0.0, 0.0, 0.0)
)
stream = encode(frame, distance=1.0, effort=7, psy_metric=Mse())
Path("photo.jxl").write_bytes(stream)
```

The encoder takes packed RGB or RGBA in `H × W × C` order. Choose
`format="srgb8"` for encoded sRGB uint8 or `format="linear_f32"` for linear
BT.709 float32. Packed linear BT.709 `Frame` inputs can be inferred.
Use Zenpixels to convert other color spaces, bake orientation, and
composite alpha when desired. Pass `lossless=True` for exact coding of
supported sample layouts.

## Steer a lossy encode

A `zenpsy.PyMetric(..., input_format="linear_bt709")` receives packed
linear BT.709 float32 for its reference and candidates. Choose
`input_format="srgb8"` for packed sRGB uint8. Passthrough and plain
callables receive the encoder's linear loop frames.

A function, metric object, or `torch.nn.Module` can implement
`evaluate(reference_or_state, candidate)` or be callable directly.
Supply `prepare_fn` on a `PyMetric`, or a `prepare` method on a module,
to cache reference features once per encode. A callback may accept
`want_map`, `want_score`, and `map_keys` keywords. For loop steering,
return `(score, map)` or `(score, {key: map, ...})`, with a non-empty
2-D map on the requested grid. When `want_score=False`, you can return
`None` as the score.

`zenpsy.MeanAbsDiff()` uses a density map, and `zenpsy.Mse()` uses an
additive-share map. `zenpsy.Psnr()` steers with the corresponding MSE
loss and spatial shares. Its encoder target uses MSE units. Use Zenpsy
scoring on the decoded frame to report PSNR in dB.

`steering=None` and `"auto"` select the metric's default policy.
`"butteraugli"` and `"zensim_a"` select their named reductions.
Use `{"scale": ..., "exponent": ..., "block_p_norm": ...}` for a power law,
or `{"tile_scale": ..., "target_loss": ...}` for score-relative steering.
`target_score` overrides the loop target in the chosen loss units.

## Run the examples and tests

The [PyTorch example](examples/encode_pytorch_metric.py) caches reference
features. The [three-package example](examples/e2e_zenpixels_zenpsy_jxl.py)
runs ICC conversion, alpha compositing, orientation, saliency-based
steering, and decoded-image scoring.

```sh
python python/jxl-encoder-py/examples/encode_pytorch_metric.py example.jxl
python python/jxl-encoder-py/examples/e2e_zenpixels_zenpsy_jxl.py
```

The three-package example uses libjxl's `djxl`. The test suite also uses
the `jxl_cli` binary from jxl-rs. Put both on `PATH` or set
`DJXL_PATH` and `JXL_RS_PATH`. CI uses libjxl 0.13.0 and the encoder's
pinned jxl-rs 0.8 revision.

```sh
cd python/jxl-encoder-py
pytest --cov=jxl_encoder_py --cov-branch --cov-report=term-missing --cov-fail-under=100
```

To measure the native extension, use a clean Cargo target directory,
load the instrumentation environment, and rebuild before running tests:

```sh
source <(cargo llvm-cov show-env --sh)
maturin develop --release
pytest
cargo llvm-cov report --release --show-missing-lines
```
