# JPEG XL VarDCT & `zenpsy-api`: Stages, Map Requirements, and Per-Role Metric Retrospective

**Status:** Engineering Retrospective & Design Record (`jxl-encoder` `psy-loop` and `adaptive-rdo-polish`)  
**Companion Contract:** See [`PLUGGABLE_IQA_JXL_METHODOLOGY.md`](PLUGGABLE_IQA_JXL_METHODOLOGY.md) for formal mathematical contracts, calibration formulas, and paper evaluation protocols.  
**Scope:** How `jxl-encoder` wires `zenpsy-api` across VarDCT encoding stages, what each stage requires from spatial maps, scalar scores, and incremental sessions, and what empirically worked well—or failed—across five published metric families (`butteraugli`, `margarine`, `ssimulacra2`, `cvvdp`, `zensim-a`/`zensim-b`) and three internal research archetypes (`DyadicSubband`, `LaplacianVif`, `CellMoments`).

---

## 1. Encoder Hook Topology & Wiring Lessons

`jxl-encoder` drives perceptual rate-distortion optimization through two distinct pipelines that connect to `zenpsy-api` at different granularities:

1. **Standard VarDCT Outer Loop (`E7..E11`, `vardct/perceptual_loop.rs` + `loop_metric/psy.rs`):**
   - `PsyLoopMetric<M: PrepareReference>` adapts any `zenpsy-api` metric into `ExternalLoopMetric`.
   - Passes **zero-copy independently strided planar linear-sRGB `f32`** (`zenpixels::PlanarView`) directly from JXL's stream-faithful XYB reconstruction—metrics must read only active `[0..width)` samples per row and ignore stride-gutter padding.
   - Uses `PreparedReference::with_evaluation` (lending retained scratch with zero per-iteration heap churn), `ScoreSpec::loss()` polarity/anchor normalization, conservative `MapGrid` area projection (`MapView::visit_rect_densities`), `WarmReference::release_scratch()` between passes, and `WarmReference::is_deterministic()` fixed-point early exit.
   - At `E10+`, multi-seed search selects the highest `mean_qf` seed satisfying `final_score <= 1.05 * T`, which requires `tile_dist[b]`, `final_score`, and `T(d)` to share identical physical units.

2. **`AdaptiveRdo` Pipeline (`E12..E13`, `vardct/adaptive_rdo/` + `vardct/mode2_loop/` + `loop_metric/psy_judge.rs`):**
   - Runs outer spatial quant-field refinement (`Role 4`) followed by per-`256×256` AC-group terminal polish (`Role 5`) and 4-octave asymmetric EPF sharpness fitting (`Role 6`).
   - Role-5 dependency injection uses **lock-free two-step type erasure** (`PsyJudgeConfig<M>` -> `Arc<dyn ErasedPatchJudge + Send + Sync>` -> worker-local `Box<dyn ErasedPreparedGroup + Send>` -> borrowing `ErasedLocalRanker` / `ErasedLocalVeto`) attached via `EncodeRequest::{with_rdo_ranker*, with_rdo_veto*, without_rdo_veto}`. This keeps each prepared group reference on its Rayon worker's stack above the borrowing `PatchSession` with zero mutexes, `#![forbid(unsafe_code)]`, and `1T == 4T` byte-for-byte determinism.

### Two Concrete Wiring Hazards Caught in Testing

- **Silent outer-loop bypass in `AdaptiveRdo`:** Early `AdaptiveRdo` builds set an internal native-SSIMULACRA2 flag that silently bypassed `with_psy_metric` (`0` preparations and `0` evaluations across `70/70` `E12`/`E13` encodes, while standard `E10` invoked `3–5` evaluations per encode). Always instrument preparation and evaluation counters in integration tests to prove a plugged metric actually executed; `AdaptiveRdo` now routes `with_psy_metric` through outer Role 4 explicitly.
- **Narrow edge-group `min_size` failures:** 6-octave pyramid metrics require `min_size` of `(129, 129)` to `(256, 256)`. On non-multiple-of-256 images (such as `281×281` or multi-MP native frames), narrow right/bottom AC groups (`width < min_size.0` or `height < min_size.1`) either returned `ErrorKind::TooSmall` or triggered octave weight shifts. Expanding edge-group preparation windows inward to satisfy `ErasedPatchJudge::min_size()`—while restricting mutable patch writes to the true group coordinates—resolved the failure cleanly.

---

## 2. Stage-by-Stage Requirements & Empirical Outcomes

| Role | JXL Stage | Calls / Frame | Spatial Support | Primary `zenpsy-api` Surface |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Pre-loop masking & salience (`aq.rs`, `salience.rs`) | `1` | `1×1..8×8` | Reference-only mask + `zenpsy_api::cues` / `SalienceMap` |
| **2** | `AcStrategy` (27 shapes), CfL & RGB Patches | `10^3–10^4` | `8×8..128×128` | Additive DP sensitivity + Role-5 `late_layout` re-quote |
| **3** | Analytical deadzone & trellis RDOQ (`rdoq.rs`) | `10^5–10^7` | Single DCT coeff | `O(1)` diagonal Hessian / block `Owner` merit weight |
| **4** | Outer & Mode-2 spatial quant-field loop | `2–12` | Full frame (`W×H`) | Strided linear `PlanarView` + intensive `MapView` + `PowerLaw` |
| **5** | Group terminal polish & transactional veto | `10^2–10^4` | `8×8..256×256` | `PreparePatchSession` / `PrepareRegion` + `LinearEnergy` |
| **6** | In-loop restoration & EPF sharpness (`epf_fit`) | `8` / group | `8×8` + filter halo | Asymmetric `detail_loss` vs `artifact` (`DiagnosticField`) |

### Role 1 — Pre-Loop Reference Masking, Clamp Envelope & Salience

- **What this stage needs:** Before any candidate reconstruction exists, `adaptive_quant` computes a reference-only masking field `M(b)` to initialize `q_0(b) ∝ M(b)^{-γ}` and dynamic quantizer clamps `[qf_lower, qf_higher]`. Full-reference distortion metrics cannot run here unless they expose a reference-only adaptation/masking front-end.
- **What worked well:** Native XYB luma/chroma modulation with fuzzy erosion, combined with opt-in `SalienceMap` / `zenpsy_api::cues` dependency injection: geometric-mean-normalized `qf_gain` in Role 1, arithmetic-mean-normalized `merit_weight` in Roles 3–5, `b_qm_scale >= 3` blue-chroma protection, strictly unweighted hotspot/veto guardrails, and `contrast_gate` auto-attenuation to 0-byte identity on non-focal scenes. Measured BD-rate gains on independent salience-IQA (`sal_ba3`, `top25_ba3`, `face_ba3`): `-3.28%` `sal_ba3` / `-4.11%` `face_ba3` on open-dev photos and `-5.11%` `sal_ba3` / `-4.75%` `face_ba3` on focal portraits at `+0.01..0.29 s` and `<= 4 MiB` RSS.
- **What did not work:** Feeding a static distortion map from a pilot encode (`32×32` or `64×64` finite-difference tile knockouts) into Role 1 as a fixed salience mask regressed both quality metrics (`+0.48%..+1.04%` SSIMULACRA2 and `+0.14%..+1.22%` Butteraugli), because static pre-weights ignore how joint-frame quantization redistributes bits across blocks.

### Role 2 — Transform Selection (`AcStrategy`), CfL & RGB JXL Patches

- **What this stage needs:** Fast additive block sensitivity for bottom-up 2D guillotine DP (`layout/retile.rs`), followed by Role-5 `late_layout` re-quoting of top transform candidates (including sharp-edge `1×1` retiling at `d ∈ [1.5, 3.0]`).
- **What worked well:** Threading 3-channel RGB JXL Patches (`overlay_xyb`) directly into closed-loop spatial QF and terminal polish (`linear_window_with_overlay`) so the perceptual metric scores the true composited reconstruction. On UI/text (`text_edges_256x256`), overlay-aware closed-loop Patches saved `-55.33%` SSIMULACRA2, `-51.12%` Butteraugli, and `-50.57%` CVVDP vs single-layer VarDCT.
- **What did not work:** Evaluating full pyramid IQA per initial DP partition (orders of magnitude too slow, plus pyramid halo leakage across candidate transform borders) or running Role 4 without compositing active RGB Patches first (causing VarDCT to waste bits fighting residual edges already covered by Patches).

### Role 3 — Coefficient Trellis & Analytical Deadzone RDOQ

- **What this stage needs:** `O(1)` per-coefficient quadratic sensitivity `w_{b,c,k}` (`½ Σ w_{b,c,k} (c_k - q_k Δ_k)^2 + λ ΔR`).
- **What worked well:** Keeping trellis quantization analytical with shared `quant_weights` and arithmetic-mean-normalized block `Owner` merit weights from Role 1/4, reserving external `zenpsy-api` evaluations for block/group moves in Roles 4–5.

### Role 4 — Outer Full-Frame & Mode-2 Spatial Quant-Field Refinement

- **What this stage needs:**
  1. Zero-copy strided linear-sRGB planar `f32` ingress (`PlanarView`).
  2. Intensive local `MapNormalization::Density` maps—or automatic geometric area conversion `d_p = (W · H) · m_p` via `MapView::visit_rect_densities` for `MapNormalization::AdditiveShare` maps.
  3. Local, crop-invariant `PsySteeringPolicy::PowerLaw { scale, exponent, block_p_norm }` calibrated on a disjoint training corpus so `median_i geom_mean_b(tile_dist[b] / T(d)) = 1.0` (compensating the AM-GM block crest gap).
  4. Stream-faithful internal reconstruction (WP-DC, Gaborish, EPF, Patches, Splines, `XybCubeRoot::MidP`), contrast-masked `L3` coarsening hotspot guards, multi-MP tile caps (`0.38` for `> 400` tiles), and mean-normalized `smooth_chroma` protection.
  5. **Grid-only evaluation path:** When a loop iteration only consumes the spatial map and does not need a scalar headline score, skipping global pooled norm reductions, feature dot-products, and psychophysical remaps cut per-map evaluation time by **`12–19%`** on `1024×1024` (`6.81 -> 5.56 ms` and `7.69 -> 6.45 ms` on `DyadicSubband-Luma`, `50.30 -> 41.53 ms` on `DyadicSubband-LocalMask`) with `384/384` bitwise-identical maps and `96/96` identical encodes.
- **What failed (with measured regressions):**
  - **`RelativeToScore` global rescaling:** Dividing by `rms_frame` destroys crop invariance and explodes mild regions on sparse-error frames. In `E10` steering, an attenuated `RelativeToScore` map from `CellMoments-RefChroma` cost **`+4.45%` SSIMULACRA2 and `+6.98%` Butteraugli** vs stock `E10`—worse than a spatially flat uniform map (`+2.41% / +2.21%`).
  - **Uncalibrated heuristic exponents vs. disjoint-train `PowerLaw`:** Using generic `Auto` parameters `(92, 0.65, 8)` instead of calibrated `(906.57, 0.7623, 2.0)` on `DyadicSubband-Luma` cost **`+2.99%` to `+4.72%` SSIMULACRA2 and `+4.93%` to `+7.95%` Butteraugli** on natural photos. Including coarse octaves `L5..L6` with `p = 2.0` improved `8×8` Butteraugli-tile `log-r` by `+0.021..+0.027` (`0.892 -> 0.914`) over `L1..L4`-only weights.
  - **Extensive vs. intensive `W × H` collapse:** Averaging raw `AdditiveShare` maps (`fast-ssim2`) shrank `tile_dist` by `65,536×` at `256×256` (`8.3×10^6×` at 4K), clamping every block to `qf_lower`.
  - **Unscaled `bad_rate` bloat:** Comparing raw CVVDP `D_px ∈ [2, 40]` against `10 - JOD ∈ [0.0029, 0.30]` inflated bitrates by **`+155%..+286%`** until `0.00288 * L16(D_px)` and display-matched `T(d, display)` aligned units.
  - **Spatial map blending vs. candidate veto (matched-control E13 finding, 18 photos + 5 screens):** Adding two extra Mode-2 `SSIMULACRA2` QF passes saved **`-2.55%` SSIMULACRA2** vs stock E13 on photos, but cost **`+6.23%` Butteraugli**. Blending `25%` `DyadicSubband-Luma` spatial map trimmed that Butteraugli cost to `+4.26%` (`-1.68%` vs matched search at `+0.23%` SSIMULACRA2), whereas applying an orthogonal **candidate veto** recovered **`-2.42%` to `-3.73%` Butteraugli** vs matched search. Reason: a spatial map only reports *where total damage sits*, while a veto prices *whether a concrete quantizer proposal justifies its Δbits*.
  - **Directional loss/gain splitting in Role 4:** Splitting each `8×8` subband residual into separate missing-detail (`|r| > |t|`) vs added-detail (`|t| > |r|`) channels and fitting nonnegative ridge weights on `826` real proposals (`279` held-out) gave `0.8966` SROCC vs `0.9053` for tied weights (`95%` source-bootstrap CI `-0.0251..+0.0076`) and cost `+0.016%` SSIMULACRA2 / `+0.532%` Butteraugli at `25%` blend on photos—no general Role-4 advantage over symmetric subband magnitude.

### Role 5 — Regional Terminal Polish & Transactional Cross-Metric Veto

- **What this stage needs:**
  1. **True `O(patch_area)` `PreparePatchSession`** (for multi-scale pyramids) or **zero-copy `PrepareRegion`** (for local/row-streamed metrics).
  2. **Zero-subtraction deterministic reductions:** Subtracting old tiles from running `f64` totals accumulates cancellation drift across trials and breaks `PatchSession::is_deterministic()` (`(10^{-14})^{1/4} ≈ 3.16e-4` under `L4` roots). Replacing global subtraction with a 2D `4×4` `QuadSumTree` (read-only scratch propagation on `try_patch`, row-copy on `Commit`) achieved **`0.000e0` diff** vs full-frame `evaluate()` across 20 sequential interior/edge/corner probes and exact `0.0` upon restoring the reference, while delivering **`175.6×` speedup** on `1 MP` `64×64` probes (`60.2 µs` vs `10.57 ms`).
  3. **Pre-compression `ScoreScale::LinearEnergy`:** Selecting `ssimulacra2.weighted_sum` or `cvvdp.distortion` with chain-rule `λ_E = λ_score / |df/dE(E_0)|` keeps regional `ΔE + λ_E · ΔR` additive across quality tiers.
  4. **Deferred primary-winner veto evaluation:** Evaluating a secondary veto *only* on candidates that beat the incumbent under the primary ranker (and memoizing incumbent endpoints) cut secondary veto calls by **`42.2%` (`1,513 -> 874` across 96 encodes)** with **`96/96` bit-identical files**.
- **What did not work:**
  - **Heuristic near-tie proxy gating:** Invoking a richer secondary veto (`CellMoments-RefChroma`) only when a fast proxy veto (`DyadicSubband-Luma`) was within `0.15%` rate-equivalent margin caught **only `11/86` real disagreements** (`55/72` exact photo files). Even adding chroma-opponent and extreme-distance triggers (`414` calls) missed `3/72` photos and `4/20` screens (`+0.65%` screen Butteraugli). Exact primary-winner deferral beats heuristic gating on both simplicity and fidelity.
  - **Single-metric Role-5 search without a veto:** Removing the `CVVDP` veto from either `SSIMULACRA2` or `DyadicSubband-FlatChroma` primary ranking degraded held-out metrics across the board, confirming transactional cross-metric vetoing as essential.

### Role 6 — In-Loop Restoration & EPF Sharpness Fitting

- **What this stage needs:** An asymmetric directional objective penalizing fine-texture erasure (`w_blur * max(0, ||∇_ref|| - ||∇_cand||)`) more heavily than minor residual noise (`w_art * max(0, ||∇_cand|| - ||∇_ref||)`), or explicit `MapNormalization::DiagnosticField` `detail_loss` and `artifact` channels.
- **Why standard scalar/diffmap metrics failed here:** On a 23-source reference↔candidate swap probe (`3×3` binomial blur and E7 `d=2` reconstructions), `Zensim-A`'s scalar score dropped by a median `10.63` points (`1.92` on `d=2`) on `23/23` sharp→blurred pairs, **yet its default SSIM-based `diffmap` changed by only `0.000132%` (`0.000378%` on `d=2`)—essentially 100% symmetric**. Mixing edge/MSE/HF diffmap options introduced `17.8–21.6%` asymmetry, but assigned sharp→blurred `-17.53%` *lower* amplitude than blurred→sharp, failing to identify blocks that need deblocking vs sharpening. Role 6 therefore stays on `jxl-encoder`'s dedicated 4-octave SoA asymmetric EPF kernel (`epf_fit/mod.rs`).

### Campaign / Recipe-Selection Meta-Role (Repeated Optimization Overfit)

- Across `234,256` fixed `E13` distance schedules (`50,000` adaptive search attempts using 6 development photos and evaluating on 12 held-out photos + 5 screens):
  - Single-metric `SSIMULACRA2` search saturated by **`~100` attempts** (`-2.28%` dev SSIMULACRA2, **`+3.41%` held-out Butteraugli**); **every single one of the `554` near-optimal policies** within `0.05 pp` of peak SSIMULACRA2 increased held-out Butteraugli (`+2.99%` to `+5.50%`).
  - Adding a multi-family non-regression constraint (`Butteraugli` and `Zensim-A` non-positive dev BD-rate) flipped the outcome to **`-0.54%` SSIMULACRA2 and `-0.42%` Butteraugli** simultaneously (`419` near-best feasible policies in `[-0.57%, +0.02%]` BA3).
  - Curve interpolation itself can be Goodharted on sparse 4-point ladders: of `767` policies saving `> 0.10%` under cubic PCHIP, `205` cost `> 0.10%` under linear interpolation. Always verify finalists at undisclosed intermediate distances and matched-byte pairs.

---

## 3. Metric-by-Metric Report Card Across Roles

| Metric Family | Strongest Roles | Key Failure Modes & Limits |
| :--- | :--- | :--- |
| **`Butteraugli`** (`butteraugli 0.10.0`) | **Role 4** outer loop (`L16`, `s=1.2`, `T=d`), peak/ringing & chroma-fringe guard, promotion constraint | High pyramid RAM/CPU; solo Role 5 chases isolated `L16` peaks |
| **`Margarine`** | **Role 4** low-RAM fast loop (`~4×` faster, `~¼` RAM), **Role 5** zero-copy `PrepareRegion` ranker (`+CVVDP` veto) | Weaker cross-distortion ranking (`0.61–0.71` pooled KADID/TID, `0.847` CID22); keep scoped to compression |
| **`SSIMULACRA2`** (`fast-ssim2 0.10.1`) | **Role 5** linear-energy (`weighted_sum`) `PatchSession` primary ranker & Mode-2 proposal driver (`-31.8%` vs `std_e10`) | `AdditiveShare` `W·H` collapse; concave `S(E)`; `< 256×256` weight shift; `L4` subtraction dust; `+3.6..+6.4%` BA3 Goodharting solo |
| **`ColorVideoVDP`** (`cvvdp`) | **Role 5** orthogonal `PatchSession` veto (`cvvdp.distortion`, default `AdaptiveRdo` arbiter), **Role 4** SDR/Phone/HDR display steering | Unscaled `D_px` vs `10 - JOD` caused `+155..+286%` bloat before `0.00288 * L16` + `T(d, display)`; single-display blind spots if solo |
| **`Zensim-A` / `Zensim-B`** (`zensim`) | Open-loop targets (`ApproxZensimA`/`B`, `B` lightweight at `~9.4 ms` 1T `1024²`), full-frame E13 veto (`B`: `-2.81..-3.72%` BA3 vs matched search), screen E7 steering (`B`: `-2.19%` A), adapter-fixed photo E7 (`B`: `-1.04%` `ZenB`, `-0.61%` `ZenA`) | **Adapter gaps (§4):** default `zenpsy` wrapper hardcodes `DiffmapOptions::default()` on `A`, sums signed edge/HF channels (`99.999%` symmetric), and `Auto` routes both `A`/`B` to uncalibrated `ZensimA` (`76.6×` unit collapse). **Model limits (§4):** MLP predicts `0..100` directly (`raw_distance() == score()`, no `LinearEnergy`); `L2` maps leave `+24.2..+32.9%` `BA_max`; `A` static diffmap lags its MLP |
| **`DyadicSubband`** (`-Luma`, `-FlatChroma`, `-LocalMask`, `-Down2`) | Fast linear-`f32` **Role 4** map (`5.6–10.5 ms` `1024²` 1T, `0.914` tile `log-r`, `8.05×` texture damping, flat-sky `{X,Y,B}` chroma), **`175.6×` `QuadSumTree` Role-5 `PatchSession`** (`-21.5..-27.2%` E13 wall, `-20.3..-22.0%` RSS), `-Down2` balanced E13 veto | `-Luma` misses pure chroma (`ΔB = 3.3e-7` vs `0.0424` with `-FlatChroma`); needs `L5..L6` + `p=2.0` + explicit `PowerLaw` (heuristic `Auto` costs `3–8%`); untuned `veto_scale=1.0` in Role 5 gave up `+3.59%` SSIM2 / `+5.46%` CVVDP; solo Role 5 worse without `CVVDP` veto |
| **`LaplacianVif`** (`-1D`, `-2D`) | Offline whole-image `Rgb8` benchmark observer only | **Adapter gaps (§4):** `Rgb8`-only and `ErrorKind::NoMap` were wrapper omissions (engine already has `<= 9.0e-8` exact maps). **Model limits (§4):** `86.1%` coarse `40×40`/`80×80` mass (`0.4%` chroma, `0.033` `8×8` `log-r`); global `contribution/eps_sum` rescaling + `5×5` phase breaks crop invariance (`130–260×` JND drop); weaker cross-codec tie-breaking (`0.869` CID22 SROCC, `57.0%` pair match) |
| **`CellMoments`** (`-Sym`, `-RefChroma`) | Top offline cross-codec JND ranking (`0.9458` 6-set SROCC, `68.4–68.7%` accuracy at `<= 0.25 JND`), strong deferred full-frame E13 veto (`-3.47..-4.49%` BA3 vs matched search, `42.2%` fewer calls exact `96/96`) | **Adapter gaps (§4):** `Rgb8`-only cache (`~52 ms` setup at 12 MP), missing linear-`f32`, analytic per-cell map, and `QuadSumTree` `PatchSession`. **Model limit (§4):** global `L2`/`L4` pooling dilutes localized `0.1%`/`0.01%` spikes (`32×`/`100×` `L2`, `5.66×`/`10×` `L4`), causing `0/120` pass rate on extreme localized chroma corruptions |

### Practical Summary by Encoder Goal

- **Best current default high-effort `AdaptiveRdo` pairing:** `SSIMULACRA2` (`ssimulacra2.weighted_sum`) primary Role-5 ranker + `ColorVideoVDP` (`cvvdp.distortion`) transactional veto + native asymmetric 4-octave EPF (Role 6) + overlay-aware RGB Patches (Role 2).
- **Best fast / low-RAM custom DI pairing:** `SSIMULACRA2` or `Margarine` (`PrepareRegion`) paired with a `QuadSumTree`-backed `DyadicSubband-FlatChroma` `PatchSession` (`-21.5%..-27.2%` wall time, `-20.3%..-22.0%` peak RSS once `veto_scale` is calibrated to the target quality trade-off).
- **Best display-aware HDR / SDR outer loop (Role 4):** `ColorVideoVDP` with `0.00288 * L16(D_px)` and display-matched `T(d, display)` (`WebSdr80` / `Phone` / `Tv`), or `Margarine` for low-RAM SDR parity with Butteraugli.
- **Best offline evaluation & multi-judge promotion guard:** Combine an orthogonal pair (`Butteraugli` + `SSIMULACRA2` + `Zensim-A`/`B` or `CellMoments-RefChroma`) on held-out sources, with separate photo and screen strata (screens frequently invert photo BD-rate signs on `Zensim-A/B` vs `Butteraugli`).

---

## 4. Implementation-Specific Gaps vs. Fundamental IQA Model Limitations

A surgical empirical audit separates **fixable adapter/wiring bugs** from **fundamental mathematical properties** of each IQA model:

| Metric Family | Fixable Adapter / Wiring Gaps | Fundamental Model Limits |
| :--- | :--- | :--- |
| **`Zensim-A` / `Zensim-B`** | `zensim::zenpsy` hardcodes `DiffmapOptions::default()` on `A` and sums signed edge/HF buffers; `PsyLoopMetric` routes `A` & `B` to uncalibrated `ZensimA` without `T(d)` (`76.6×` unit mismatch) | Global MLP predicts `0..100` directly (`raw_distance() == score()`, no `LinearEnergy` head; `(100 - s) ∝ d^{0.625/0.686}`); `L2` maps leave `BA_max` spikes; `A`'s static linear map is decoupled from its MLP Jacobian |
| **`LaplacianVif`** | Wrapper rejected linear `f32` and returned `ErrorKind::NoMap` despite native exact spatial maps (`<= 9.0e-8` sum error) | `86.1%` of 5-level mass lives in `40×40`/`80×80` blocks (`0.4%` chroma; `0.033` `8×8` tile `log-r`); global level rescaling (`contribution / eps_sum`) + `5×5` phase breaks crop invariance |
| **`CellMoments`** | `Rgb8`-only ingress, no analytic per-cell map, no `QuadSumTree` `PatchSession` | Global `L2`/`L4` cell pooling dilutes localized `0.1%`/`0.01%` spikes by `32×`/`100×` (`L2`) or `5.66×`/`10×` (`L4`) |
| **`SSIMULACRA2` / `CVVDP`** | Extensive `AdditiveShare` `W·H` collapse, unscaled `D_px`, `L4` subtraction drift, `< 256²` edge groups (all fixed in adapters) | Concave headline curves require `LinearEnergy` scalars; solo `SSIMULACRA2` Goodharts `BA3` (`+3.6..+6.4%`); single-display `CVVDP` has cross-display blind spots |
| **`Butteraugli` / `Margarine`** | High pyramid RAM/CPU (partially offset by `Margarine` row streaming) | `Butteraugli` solo Role 5 chases isolated `L16` peaks; `Margarine` is tuned for compression, not broad cross-distortion IQA (`0.61–0.71` KADID/TID) |

### Key Empirical Separations

1. **`Zensim-A`/`B` E7 Steering (`4` held-out `512²` CID22 photos × `d ∈ {1, 2, 4}`, `3` disjoint train photos, dense 9-pt PCHIP BD-rate vs Stock Butteraugli):** Current `PsyLoopMetric(ZenpsyMetric::new(A/B))` regressed **`+10.35%` SSIM2 / `+17.28%` `BA_p3` / `+12.74%` `ZenA`** (`A`) and **`+8.64%` / `+12.39%` / `+8.85%` `ZenB`** (`B`) because `0.90·√mean(diffmap) ≈ 0.026` at `d=2` vs raw `target = 2.0` collapsed bitrates by `30–45%`. Disjoint-train calibrated `PowerLaw` + `T(d)` with `DiffmapOptions { include_edge_mse: true, include_hf: true, masking_strength: Some(4.0), sqrt: true }` (`A`) or `masking_strength: Some(4.0), sqrt: true` (`B`, native map `0.536` `8×8` `log-r` vs `A`'s `0.266–0.283`) recovered **`85.7%`** of `A`'s SSIM2 gap (`+1.48%` SSIM2, `+2.19%` `ZenA`, `+7.12%` `BA_p3`) and flipped `B` to an **own-metric win (`-1.04%` `ZenB`, `-0.61%` `ZenA`, `+2.38%` SSIM2, `+5.84%` `BA_p3`)**. Residual model limits: neither MLP has a `LinearEnergy` scalar (`raw_distance() == score()`; `(100 - s)` log-log slope vs `d` is `0.625` [`R²=0.987`] on `A`, `0.686` [`R²=0.992`] on `B`), `A`'s static diffmap still lags its MLP (`+2.19%`), and `L2` maps leave `BA_max` at **`+32.87%` (`A`) / `+24.16%` (`B`)**.
2. **`Zensim-A` Role-6 Symmetry Was 100% Adapter Wiring:** `DiffmapOptions::default()` showed `0.00004–0.00019%` swap asymmetry across 4 `512²` natural/UI images, yet `ZensimResult`'s already-computed per-pixel edge/HF signals cleanly separated `3×3` blur (scale-0 Y `det/art = 4.28–10.57×`, mean `6.57×`; `hf_energy_loss = 0.345–0.455`, `hf_energy_gain = 0`) from `EPF=0` `d=2` ringing (`det/art = 0.86–1.37×`, mean `1.17×`; `hf_energy_loss = 0.018–0.049`). Emitting separate `detail_loss` and `artifact` `DiagnosticField` maps resolves this directly.
3. **`LaplacianVif` Coarse-Scale & Crop-Invariance Limits (`4 × 256²`, JPEG `Q ∈ {50, 75, 90}`):** Native maps already conserve score energy (`<= 9.0e-8`), but 5-level mass concentrates at `L3` (`40×40`, `53.6%`) and `L4` (`80×80`, `32.5%`, chroma `0.4%`), yielding `0.033` `8×8` `log-r` (`0.194` 2D, `0.464` YCbCr curve). Padding a `256²` distorted crop by `128 px` clean border (`512²`) swung `L0` scale `0.61–1.89×`, shifted interior density `-4.2%` (`+283%` if `4×` area-scaled), and collapsed JND `130–260×` (`0.0038–0.0077×`); phase-aligned `160 px` padding (`576²`) still kept `0.92–1.15×` `L0` drift (`+355%` area-scaled) from global `scale = contribution / eps_sum`.
4. **Global `L_p` Tail Dilution (`CellMoments`):** Localized defect area fraction `f` attenuates by `f^{1/p}`: at `f = 1/1024` (`8×8` in `256²`, `~0.1%`), **`32.0×` (`L2`)**, **`5.66×` (`L4`)**, `2.38×` (`L8`), `1.54×` (`L16`), `1.00×` (`L∞`); at `f = 10^{-4}` (`0.01%`), **`100×` (`L2`)**, **`10×` (`L4`)**, `3.16×` (`L8`), `1.78×` (`L16`). Linear-`f32` maps + `QuadSumTree` fix `CellMoments`'s API/speed gaps, but global `L2`/`L4` still needs an `L16`/`L∞` peak guard.
5. **Minimal `zenpsy-api` Extensions:** (a) **score-free map-only `EvalOpts` hint** relaxing `validate()`'s `n >= 1` scalar check for the `12–19%` Role-4 speedup; (b) **multi-key `MapRequest` + canonical `DiagnosticField` keys (`"detail_loss"`, `"artifact"`)** for Role 6.

---

## 5. Concrete `zenpsy-api` Checklist for Future Codec & Metric Authors

1. **Accept strided planar linear-sRGB `f32` (`PlanarView`) zero-copy** and validate finiteness strictly inside `[0..width)` active samples—never reject linear `f32` (`LaplacianVif` blocker) and never scan stride gutters.
2. **Expose a `ScoreScale::LinearEnergy` scalar** alongside any concave human-calibrated headline score (`ScoreScale::Psychophysical`) so Role 4/5 Lagrangians stay scale-invariant across distances.
3. **Declare honest `MapNormalization` (`Density` vs `AdditiveShare`) and `SpatialPooling`** on every map spec, and consume maps exclusively via `MapView::visit_rect_densities` + calibrated local `PowerLaw` (never `RelativeToScore`).
4. **Offer a map-only evaluation path** when metrics carry expensive global pooling/MLP heads (`12–19%` free speedup in Role 4).
5. **Use zero-subtraction tree reductions (`QuadSumTree`) in `PreparePatchSession`** so long sequences of commits and rollbacks stay `0.000e0` deterministic without `L4`-root cancellation noise.
6. **Defer secondary veto evaluation to primary winners** (`42.2%` fewer veto calls with `100%` exact parity) rather than approximating vetoes with heuristic near-tie triggers.
7. **Handle `min_size` on edge groups via inward window expansion** so multi-octave metrics work cleanly on arbitrary non-multiple-of-256 dimensions.
8. **Separate `detail_loss` from `artifact` (`MapNormalization::DiagnosticField`)** before attempting to replace dedicated asymmetric Role-6 restoration kernels with a `zenpsy-api` metric.
