# Adaptive lossy stills

`EncodeRequest::encode_adaptive` takes opaque sRGB8 lossy stills with a
borrowed `AdaptiveControl`. The configuration's effort selects the ordinary
baseline. The upper effort bound allows incremental trials on the same
coefficients. The result contains a complete file and reports trials
started, evaluated and accepted.

```rust
use jxl_encoder::{AdaptiveControl, AdaptiveOptions, LossyConfig, PixelLayout};
use std::time::Duration;

let control = AdaptiveControl::new();
let config = LossyConfig::new(1.0).with_effort(5);
let options = AdaptiveOptions::new(&control)
    .with_max_effort(7)
    .with_time_budget(Duration::from_millis(25));
let pixels = [128; 64 * 64 * 3];
let result = config
    .encode_request(64, 64, PixelLayout::Rgb8)
    .encode_adaptive(&pixels, options)
    .unwrap();
assert!(result.data().is_some());
```

A second thread can call `finish_soon()` to stop optional work and return the
best accepted state. `cancel()` takes precedence before the final result check.
A soft budget reserves estimated time for the remaining writer and can
overrun when the baseline or output requires more time. Clock-free trials
also work in the no-default-feature build. The optional time budget uses
the native `std` clock. Under `std`, `with_progress` accepts a `how_far::Pulse`.

Trials are currently alternate integer coding and histogram clustering for
the eligible two-pass ANS writer with one AC pass. Both retain the quantized
coefficients, pixel reconstruction and metadata. This treats the configured baseline
pixels as the exact quality constraint and minimizes final bytes among
evaluated candidates. Entropy modes with their own selection pipeline
complete through the ordinary encoder. Runtime limits, candidate scratch
admission, container assembly and cancellation apply to the same request.

## Reproduction

Give `JXL_ADAPTIVE_INPUTS` a platform path list of normalized, opaque
sRGB8 images with unique file stems. For example, on Linux:

```sh
export JXL_ADAPTIVE_INPUTS=photo.png:graphic.png
export JXL_ADAPTIVE_ARTIFACTS=adaptive-receipts
CARGO_PROFILE_TEST_OPT_LEVEL=2 cargo build --locked --profile test -p jxl-encoder --example adaptive_still_panel
target/debug/examples/adaptive_still_panel --mode=iterate --rounds=6 --format=csv
```

The panel crosses distances 1 and 4 with one and four requested workers.
Its interleaved arms cover ordinary efforts 5 and 7, a control-only
adaptive request, a two-trial window, one trial with either ordering,
progress reporting, and a 25 ms budget. The optional receipt export
writes streams, byte counts, reservation peaks, timing and
`how-far-really` checkpoint measurements.

## Local panel results

The Linux x86-64 panel used six photo and graphic inputs from 128×128 to
1,118×1,105, with 24 image, distance and worker combinations. jxl-rs 0.4.3
and djxl 0.13.0 each rendered all 192 files. Each decoder reproduced every
baseline sample in 144 comparisons. The control-only files also matched
the ordinary effort-5 streams byte for byte.

| Schedule | Aggregate saving at the effort-5 pixels | Median time vs effort 5 |
|---|---:|---:|
| Control only | 0 B | 1.01× |
| Two trials | 408 B (0.021%) | 1.42× |
| One trial, fixed order | 292 B | 1.27× |
| One trial, guided order | 258 B | 1.27× |
| Two trials with progress | 408 B | 1.43× |
| 25 ms budget | 17 B | 1.13× |

The two-trial window improved 16 of 24 cases. The largest saving was 126 B.
The one-trial ablation fired on the mostly flat graphic. Integer coding
first saved eight or nine bytes at each distance under both worker counts.
Clustering first reproduced the baseline size in those four cases. This
supports the fixed order as the default for this opt-in feature.

These are exploratory six-round timings with CPU affinity on a shared host.
Median effort-5 time to a complete file ranged from 2.7 to 192 ms by case.
For the fixed effort-7 arm, the median ratio to effort 5 was 1.61× at its own
configured operating point. Progress reporting took 1.003× the median
bounded time in the per-case paired comparison.

The 25 ms probe admitted trials in 14 cases and overran in eight. The
largest overrun was 158 ms. Estimated trial time was 1.16–3.07× the measured
time for admitted trials, with a median of 1.77×. Every timed case that
declined all trials recorded the same guarded-memory peak as its effort-5
baseline. The largest internal reservation peaks were 38.8 MiB for effort 5
and 115.9 MiB with bounded trials. The benchmark process peaked at 612 MiB
RSS, including loaded inputs and all arms.

Finish signals injected at the first optional-trial checkpoint returned a
complete baseline in a median 0.87 ms and at most 14.7 ms.

## Cancellation checkpoints

The original phase profiler reported a median gap of 11.4 ms and a maximum
of 163 ms. The encoder polled the root pulse, leaving the baseline and
refinement spans with zero checks recorded. The panel now reports checks on
the active phase and records `checkpoint-full` using an independent stop
probe that spans the request. `checkpoint-site` identifies the next poll
after a long gap, and `checkpoint-phase` reports per-phase totals.

The largest graphic exposed two gaps. An intermediate replay measured up
to 59.117 ms in baseline ANS code construction and 31.083 ms in optional ANS
clustering. The baseline now passes the request's stop signal into the DC
and AC ANS builders. Both baseline and refinement poll during clustering,
including pair-merge refinement, and between the major code-building steps.

| Requested workers | Before, whole request | After, whole request |
|---|---:|---:|
| 1 | 60.615 ms | 12.438 ms |
| 4 | 49.994 ms | 8.149 ms |

These are the maxima across the same six inputs and two distances on Linux
x86-64, using the test profile at optimization level 2. Both after runs
covered all 24 cells, with a 20 ms target.
The largest remaining sampled gap was in input preparation on the largest
graphic at distance 4. Cancel-at-checkpoint regression tests reach baseline
ANS clustering and verify that a cancelled still returns `Cancelled` before
producing a file. A separate control checks cancellation through the active
progress phase.
