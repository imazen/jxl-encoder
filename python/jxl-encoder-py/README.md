# `jxl-encoder-py`

Safe (`#![forbid(unsafe_code)]`) PyO3 bindings for `jxl-encoder`, exposing `jxl_encoder_py.encode(...)` with pluggable `zenpsy-api` / PyTorch perceptual quantization-loop metrics.

## Build & Test

```bash
maturin develop --release -m python/jxl-encoder-py/Cargo.toml
pytest -v python/jxl-encoder-py/tests
```

## Usage

```python
import jxl_encoder_py

jxl_bytes = jxl_encoder_py.encode(
    img,                      # np.ndarray, torch.Tensor, PIL.Image, or zenpixels.Frame
    distance=1.5,
    effort=7,
    lossless=False,
    format="srgb8",           # or "linear_f32" for float32 linear BT.709 arrays/tensors
    psy_metric=my_metric,     # optional zenpsy.PyMetric, torch.nn.Module, or callable
    steering={"scale": 10.0, "exponent": 0.5, "block_p_norm": 2.0},
    target_score=None,
)
```
