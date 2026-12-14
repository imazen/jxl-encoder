# Effective, Optimal, and Pluggable Perceptual Quality Control Across JPEG XL VarDCT Encoding Roles

**Status:** Design & Experimental Methodology Reference (`jxl-encoder` `psy-loop` & `adaptive-rdo-polish`)  
**Empirical Retrospective:** See [`ZENPSY_ROLE_RETROSPECTIVE.md`](ZENPSY_ROLE_RETROSPECTIVE.md) for concrete `jxl-encoder` hook wiring lessons, per-stage `zenpsy-api` requirements, and empirical metric-by-metric outcomes across roles.  
**Scope:** Mathematical contracts, spatial map normalizations, per-role adapters, shipped multi-metric calibrations, and publication evaluation protocol for plugging `zenpsy-api` image quality assessment (IQA) metrics into JPEG XL VarDCT encoding.

---

## Abstract

A JPEG XL VarDCT encoder executes six distinct rate-distortion and masking stages—pre-loop reference masking, transform-shape selection, coefficient trellis quantization, iterative full-frame quant-field refinement, regional terminal search, and in-loop edge-preserving filter (EPF) fitting—spanning `10^0` to `10^7` evaluations per frame. Naively substituting an arbitrary IQA metric into an encoder built around Butteraugli fails severely: bitrates collapse by `W × H` or bloat by `+155%..+286%`, local quantization loses crop invariance, pyramid halos bias regional search, and single-metric optimization Goodharts metric blind spots.

This document formalizes the **role-stratified pluggable IQA architecture** in `jxl-encoder` over `zenpsy-api`. We catalog seven empirical failure modes across five built-in metric families (`butteraugli`, `margarine`, `ssimulacra2`, `cvvdp`, and `zensim-a`) plus custom `zenpsy-api` metrics via `PsySteeringPolicy::PowerLaw` dependency injection, define mathematical contracts for all six JXL roles, document the shipped calibration matrix and a three-step onboarding protocol, and specify a zero-leakage experimental methodology and ablation ladder for publication.

---

## 1. Seven Empirical Failure Modes of Naive IQA Plug-In

Every failure mode below was encountered directly while integrating published `zenpsy-api` metrics into `jxl-encoder`.

### 1.1 Polarity, Anchor, and Ordering Mismatch
Metrics disagree on polarity and origin: Butteraugli and Margarine are lower-is-better (`perfect = 0.0`); SSIMULACRA2 is higher-is-better on `(-∞, 100]` (`perfect = 100.0`); ColorVideoVDP (CVVDP) is higher-is-better on `[0, 10]` JOD (`perfect = 10.0`). Raw scores invert optimization or add constant offsets that break ratio updates `tile_dist / T`.

*Contract:* Every scalar and map sample must pass through `ScoreSpec::loss(raw)` (`|raw - perfect|` with direction verification, rejecting `Direction::Unordered`, non-finite values, and missing finite `perfect` anchors).

### 1.2 Sub-Linear and Saturating Psychophysical Compression
Headline human-calibrated scores wrap an underlying distortion energy `E` in a concave nonlinearity `f(E)`:

- **SSIMULACRA2:** `S(E) = 100 - 10 · g(0.95624 · E)^{0.62763}`, with `g(u) = 2.32677 u - 0.02088 u^2 + 6.2485×10^{-5} u^3`. Near zero error, `|dS/dE| ∝ E^{-0.372}` diverges; across `d ∈ [1, 4]`, `100 - S` grows sub-linearly (`~ d^{0.63}`) while `E = weighted_sum` grows linearly (`~ d^{1.0}`).
- **CVVDP:** `10 - JOD(D)` compresses large distortions toward `0` JOD while remaining steep near `10` JOD.

Driving multiplicative loop updates `q_{t+1} = q_t · (tile_dist / T)^γ` or additive regional Lagrangians `ΔD + λ ΔR` directly with `f(E)` breaks stability: fixed `λ` overspends bits on clean frames (steep `|df/dE|`) and underspends on degraded frames (flat `|df/dE|`).

### 1.3 Extensive Euler Shares vs. Intensive Density Maps (`W × H` Collapse)
Spatial error maps fall into two incompatible normalization classes:

1. **Intensive density maps** (`butteraugli`, `margarine`, `cvvdp`, `zensim-a`, custom wavelet/subband maps, and `fast_ssim2::Ssimulacra2Maps::diffmap()`): pixel values `d_p` are `O(1)` local densities independent of image area `N = W · H`, with `mean(d) ≈ E`.
2. **Extensive Euler attribution share maps** (`fast_ssim2::zenpsy::Ssimulacra2`'s `"diffmap"`): Euler's theorem decomposes `E = Σ_p m_p` so the **sum** over all pixels equals `weighted_sum`, hence `mean(m) = E / (W · H)`.

Block-averaging an extensive share map `((1/|B|) Σ_{p ∈ B} m_p^p)^{1/p}` without multiplying by `W · H` shrinks `tile_dist` by `4,096×` (`64×64`), `65,536×` (`256×256`), and `8.3×10^6×` (4K), slamming every block onto `qf_lower` on iteration 1. Restoring intensive density via the pure geometric factor `d_p = (W · H) · m_p` (detected whenever `Σ_p m_p < 4 · E`, vs `Σ_p d_p = (W · H) · E ≥ 64 · E` for `≥ 8×8`) restores both resolution invariance and crop invariance.

### 1.4 Spatial Distribution Shape, AM-GM Equilibrium, and the `bad_rate` Trap
Outer quant-field loops combine per-block ratios `r_b = tile_dist[b] / T` with overshoot protection (`bad_rate = fraction(r_b > 1)`):

- **AM-GM crest gap:** For an intensive map with `arith_mean(d) = E` (area-normalized SSIMULACRA2, where coarse octaves `s ∈ {2, 3, 4}` carry `85%` of weight so `L_4(block) ≈ 1.02 · mean(block)`), heterogeneous blocks satisfy `geom_mean(d_b) < arith_mean(d_b)` (`≈ 0.78..0.85 · E`). Because multiplicative updates shift `ln q_b` linearly in `ln r_b`, `scale = 1.0` equilibrates at `E > T` (under-encoding and failing `final_score ≤ 1.05 T`). Scaling by `1.15` centers geometric-mean equilibrium at `E ≈ T`.
- **The `bad_rate` trap:** Comparing uncalibrated raw CVVDP `D_px` (`~ 2..40`) against `10 - JOD` targets `T ∈ [0.0029, 0.30]` pushes nearly every block into `r_b > 1`, triggering uniform quantizer inflation (`+quantizer_scale`) and **`+155%` to `+286%` empirical bitrate bloat** until CVVDP Phase 8c (`0.018`) × Phase 8g (`0.16`, combined `0.00288` with `L_16`) aligned `tile_dist` onto `10 - JOD`.

### 1.5 `RelativeToScore` Non-Locality and Crop-Invariance Breakdown
Global ratio rescaling `tile_dist[b] = tile_scale · rms_b · (frame_loss / rms_frame)` couples disjoint image regions via `rms_frame`. Appending a clean border lowers `rms_frame`, inflating `tile_dist[b]` inside unchanged subject blocks and breaking crop invariance; sparse high-peak frames explode mild background blocks. Calibrated `PowerLaw` policies must therefore replace `RelativeToScore` for every production family.

### 1.6 Pyramid Halo Bias, Minimum Spatial Support, and `L_4`-Root Cancellation
Multi-octave pyramids introduce three structural hazards:

1. **Boundary halo mismatch:** A `k`-octave pyramid with per-scale radius `r` dilates a local edit across radius `R_halo ≈ r · (2^k - 1)` (`±4 px` per scale across 6 octaves in SSIMULACRA2). Scoring cropped `256×256` groups independently disagrees with full-frame deltas along borders; exact regional RDO requires full-frame dirty-cone `PatchSession` updates or explicit halo padding.
2. **Minimum spatial support (`< 256×256`):** SSIMULACRA2 stops downsampling below `8 px`, yielding `n_scales < 6` when `min(w, h) < 256`. Because the canonical libjxl specification indexes its flat 108-element weight vector as `(channel · n_scales + scale) · 6`, images under `256×256` shift luma `Y` (`c = 1`) onto `X`'s near-zero coarse weights (`Σ w ≈ 35` vs `~556`), shrinking `weighted_sum` by `~3–4×`. Calibration and test suites must enforce `min(w, h) ≥ 256` for 6-octave metrics.
3. **`L_4`-root cancellation:** Subtracting an incumbent full-frame `L_4^4` baseline can leave `~10^{-14}` IEEE-754 dust at exact identity, whose 4th root is `(10^{-14})^{1/4} ≈ 3.16 × 10^{-4}`. Full-frame patch replacements must bypass differential subtraction and recompute directly.

### 1.7 Single-Metric Goodharting
Unconstrained high-effort optimization against a single IQA formula exploits metric blind spots: pure SSIMULACRA2 tolerates localized ringing averaged away in coarse `L_1`/`L_4` pools; pure Butteraugli overspends on isolated worst-case peaks; single-preset CVVDP under-protects frequencies attenuated by that viewing geometry. Preventing Goodharting requires pairing a primary linear-energy ranker with an independent cross-metric veto in Role 5.

---

## 2. Six JPEG XL VarDCT Encoding Roles & Mathematical Contracts

Pluggability is a set of six role-specific mathematical contracts matched to each stage's spatial support and call budget:

| Role | JXL Stage | Calls/Frame | Spatial Support | Required Metric Contract |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Reference Masking (`aq`) | `1` | `1×1..8×8` | Reference-only masking field `M(x)` |
| **2** | Transform & CfL (`AcStrategy`) | `10^3–10^4` | `8×8..128×128` | Additive block sensitivity / DP cost |
| **3** | Coeff Trellis / RDOQ | `10^5–10^7` | Single DCT coeff | Diagonal Hessian / adjoint `w_{b,c,k}` |
| **4** | Outer Quant-Field Loop | `2–12` | Full frame (`W×H`) | Intensive `PowerLaw` map + coherent `T(d)` |
| **5** | Group Terminal Polish | `10^2–10^4` | `8×8..128×128` | Linear `PatchSession`/`PrepareRegion` + veto |
| **6** | EPF Sharpness Fitting | `8` trials/grp | `8×8` + EPF halo | Asymmetric blur vs. artifact objective |

### Role 1 — Pre-Loop Reference Masking & Initial Quant Field (`aq`)
`adaptive_quant` derives a per-block masking field `M(b)` from reference XYB luma/chroma modulation and fuzzy erosion (`aq.rs`), seeding `q_0(b) ∝ M(b)^{-γ}` and setting dynamic clamps `[qf_lower, qf_higher]`. Full-reference distortion metrics cannot run before a candidate exists, but reference-only HVS front-ends (CVVDP Weber CSF adaptation or Butteraugli masking pyramids cached during `PrepareReference::warm_reference`) satisfy the same `M(x) -> q_0(b)` contract so Role 4 starts near equilibrium.

### Role 2 — Semi-Local Transform (`AcStrategy`) & CfL Selection
VarDCT selects among 27 transform shapes (`DCT8×8..DCT128×128`, `AFV`, `HORNWALL`, `DCT2×2`, `DCT4×4`, `IDENTITY`) and `64×64` CfL predictors. External metrics project into Role 2 through local masking weights from Role 1/4 and through late-stage layout refinement in Role 5 (`mode2_loop::late_layout`), which re-quotes top candidate shapes directly against the stateful `GroupJudge`.

### Role 3 — Coefficient Trellis & Deadzone RDOQ
Within a transform block `b` and channel `c`, trellis RDOQ minimizes `½ Σ_k w_{b,c,k} (c_k - q_k Δ_k)^2 + λ R(q)`. At `10^5–10^7` coefficients/frame, external IQA metrics connect to Role 3 via their **local diagonal Hessian (Parseval frequency sensitivity)** `w_{b,c,k} = ∂^2 E / ∂c_{b,c,k}^2` (or metric-adjoint weighting `|∂E/∂x|` projected into DCT bands), keeping trellis evaluation `O(1)` per coefficient while matching the metric's frequency response.

### Role 4 — Outer Full-Frame Quant-Field Loop (`perceptual_loop.rs` & `loop_metric/psy.rs`)
Role 4 reconstructs the full frame, evaluates `ExternalLoopMetric`, reduces its map to per-tile `tile_dist[b]`, and updates `quant_field_float[b]` (`q · r_b^{γ_t}` for `r_b ≤ 1`; `q · min(r_b, M_max)` with minimum step `+quantizer_scale` for `r_b > 1`), while multi-seed search (`effort ≥ 10`) selects the highest `mean_qf` seed meeting `final_score ≤ 1.05 · T`.

Five invariants are mandatory:
1. **Degree-1 Homogeneity (`PowerLaw`):** Form intensive density `d_p = g_area · l_p` (`g_area = W · H` if extensive Euler share, else `1.0`) and pool over each `AcStrategy` tile `B`:
   `tile_dist[B] = s · ((1 / |B|) · Σ_{p ∈ B} (d_p^α)^p)^{1/p}`
   with `α` chosen so `d_p^α ∝ d^{1.0}`.
2. **Dual-Use Target Coherence:** `tile_dist[B]`, `final_score`, and `T = configure_target(d, override)` must share identical units so both `diff_raw = tile_dist / T` and `final_score ≤ 1.05 · T` stay aligned.
3. **Conservative `MapGrid` Projection:** Subsampled or offset `MapGrid` cells integrate exact overlap areas onto variable-size `AcStrategy` tiles (`8×8..128×128`), conserving energy on non-mod-8 borders.
4. **Stream-Faithful Reconstruction:** Internal reconstruction runs WP-DC smoothing, Gaborish, EPF, patches, splines, and `XybCubeRoot::MidP` / exact inverse XYB so Role 4 optimizes decoded pixels rather than a proxy.
5. **Display-Referenced Dual-Scaling (CVVDP):** Moving from `Standard4k` (200 cd/m², 250 lux) to `LgOled2026HdrPq` (3000 cd/m² PQ, 5 lux) amplifies both `D_px` and `10 - JOD` by `3×–20×`. Under default `Auto` nominal distance `d`, `configure_target` dispatches `cvvdp_target_score_for_distance_and_display(d, display)` (`0.0724` / `0.0962` / `0.2483` at `d = 2.0`), preserving nominal-`d` bitrate coherence while reallocating spatial bits per display CSF. Under explicit fixed quality (`with_perceptual_target_score(Some(ΔJOD))`), holding `T = ΔJOD` constant spends strictly more bytes on brighter, dimmer-ambient displays.

### Role 5 — Regional / Group Terminal Search (`GroupJudge` in `mode2_loop`)
Terminal search explores discrete local moves inside each `256×256` group under three contracts:

1. **Incremental Interface (`PatchSession` vs. `PrepareRegion`):** Multi-scale pyramid metrics (`fast-ssim2`, `cvvdp`) implement `PreparePatchSession` (dirty-cone full-frame update + bit-exact `rollback()`). Local/row-streamed metrics (`margarine`) implement zero-copy `PrepareRegion` borrowing the parent cache (`PsyRegionRanker`).
2. **Linear Internal Energy + Chain-Rule `λ`:** `PsyPatchRanker::new_auto` and `PsyPatchVeto::new_auto` automatically prefer pre-compression linear energy keys (`KNOWN_LINEAR_LOSS_KEYS = ["ssimulacra2.weighted_sum", "cvvdp.distortion"]`) over nonlinear headline scores. Given a headline multiplier `λ_score`, local linearization sets `λ_E = λ_score / |df/dE(E_0)|`, keeping `ΔE + λ_E · ΔR` additive and curvature-free across every group probe.
3. **Transactional Cross-Metric Veto:** Accept move `m` iff `ΔE_rank(m) + λ_E · ΔR(m) < 0` **and** `ΔE_veto(m) ≤ ε_veto`. Any veto rejection rolls back the primary ranker without advancing state, supporting heterogeneous pairs (`Ssimulacra2 + Cvvdp`, `Cvvdp + Ssimulacra2`, `Margarine + Cvvdp`).

### Role 6 — Restoration & EPF Sharpness Fitting (`mode2_loop::epf`)
Symmetric MSE/SSIM metrics over-blur micro-texture when choosing per-block EPF sharpness `s ∈ {0..7}`. Role 6 requires an **asymmetric 4-octave directional objective** separating texture erasure from ringing suppression:

`O(e) = w_blur · max(0, ||∇_ref|| - ||∇_cand||) + w_art · max(0, ||∇_cand|| - ||∇_ref||)`

with `w_blur > w_art` on textured blocks. External IQA metrics plugged into Role 6 must either expose separate `detail_loss` and `artifact` channels or delegate EPF sharpness selection to this asymmetric kernel while Roles 4–5 govern global perceptual balance.

---

## 3. Shipped Calibration Matrix & 3-Step Onboarding Protocol

### 3.1 Shipped Multi-Family Matrix (`jxl-encoder`)

All five built-in `zenpsy-api` families work out-of-the-box under `PsyLoopMetric::new(metric)` (`Auto`) and `GroupJudge` (`new_auto` / `PsyRegionRanker`), while custom metrics supply calibrated `PowerLaw` parameters either via `MetricId` config metadata (`jxl.steering.*`) or explicit `PsyLoopMetric::with_policy(PsySteeringPolicy::PowerLaw { .. })` DI:

| Family | Role 4 Score Key | Map Norm | Role 4 `(s, α, p)` | Role 4 Target `T(d)` | Role 5 Linear Key & Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`butteraugli`** | `"max"` | intensive | `(1.2, 1.0, 16)` | `d` | Native / `PrepareRegion` |
| **`margarine`** | `"max"` | intensive | `(1.2, 1.0, 16)` | `d` | `"max"` (`PrepareRegion`) |
| **`ssimulacra2`** | `"ssimulacra2.weighted_sum"` | auto `W·H` ext->int | `(1.15, 1.0, 4)` | `S^{-1}(target_ssim2(d))` | `"ssimulacra2.weighted_sum"` (`PatchSession`) |
| **`ssimulacra2`** (fallback) | `"ssimulacra2"` | auto `W·H` ext->int | `(14.5, 0.628, 4)` | `100 - target_ssim2(d)` | `"ssimulacra2"` (`PatchSession`) |
| **`cvvdp`** (`WebSdr80`) | `"cvvdp"` (`10 - JOD`) | intensive `D_px` | `(0.00288, 1.0, 16)` | `0.0029..0.3005` (`0.0724 @ d=2`) | `"cvvdp.distortion"` (`PatchSession`) |
| **`cvvdp`** (`Phone`) | `"cvvdp"` (`10 - JOD`) | intensive `D_px` | `(0.00288, 1.0, 16)` | `0.0072..0.3146` (`0.0962 @ d=2`) | `"cvvdp.distortion"` (`PatchSession`) |
| **`cvvdp`** (`Tv` / HDR) | `"cvvdp"` (`10 - JOD`) | intensive `D_px` | `(0.00288, 1.0, 16)` | `0.0517..0.5310` (`0.2483 @ d=2`) | `"cvvdp.distortion"` (`PatchSession`) |
| **`zensim` / `zensim-a`** | primary loss | intensive | `sqrt` + `L_2` | `d` | Primary (`PatchSession`) |
| **`custom-*`** (DI / `jxl.steering.*`) | primary loss | intensive map | Explicit `PowerLaw` DI | `d` or override | Primary (`PatchSession` / `PrepareRegion`) |

### 3.2 Reproducible 3-Step Onboarding Protocol for Any New IQA Metric

1. **Step A — Reference-Corpus Log-Log Regression `(α, s, p)` & `T(d)`:**
   - Encode `≥ 40` disjoint natural + UI calibration images (`min(w, h) ≥ 256`) with baseline Butteraugli at `d ∈ {0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0}` and score with `M` (preferring an advertised linear energy key `E`).
   - Check whether the map is intensive (`mean ≈ E`) or extensive (`sum ≈ E`); multiply extensive shares by `W · H`.
   - Set `T(d) = median_i(L(i, d))` (monotone-interpolated across the 7 bands).
   - Regress `ln(L_p(d_b))` on `ln(T(d))` to obtain `α` (`p = 4` for SSIM/dyadic-subband averages, `p = 16` for peak-sensitive HVS maps), then solve `s` so `median_i geom_mean_b(s · L_p(d_b^α) / T(d)) = 1.00`.
2. **Step B — Closed-Loop Sanity & Invariance Gate:**
   - Run `effort = 7, iters = 3` and multi-seed `effort = 10, iters = 2` on a `≥ 256×256` multi-region frame (gradient + `8×8`-misaligned edges + structured multi-octave texture) across `d ∈ {1.0, 2.0, 4.0}`.
   - Require: `bytes(1) > bytes(2) > bytes(4)`, `loss(1) < loss(2) < loss(4)`, `0.40 ≤ bytes_M / bytes_BA ≤ 2.50`, and `< 5%` interior `tile_dist` shift under canvas padding/tiling.
3. **Step C — Role 5 Incremental Wiring:**
   - Expose a pre-compression linear energy key in `Metric::score_specs()` (register in `KNOWN_LINEAR_LOSS_KEYS`), implement `PreparePatchSession` or `PrepareRegion`, and verify bit-exact rollback and transactional veto isolation.

---

## 4. Paper Experimental Methodology & Ablation Ladder

### 4.1 Disjoint Corpora & Zero-Leakage Splits

| Split | Corpora | Size | Purpose |
| :--- | :--- | :--- | :--- |
| **Calibration (Train)** | CID22-train + CLIC-2024-train | `80` images (`≥ 512×512`) | Fit `T(d)`, `(s, α, p)`, `λ_E` |
| **Validation (Dev)** | CID22-val + GB82-SC-val | `40` images (`≥ 256×256`) | Select `p`, `ε_veto`, ablations |
| **Held-Out Test (SDR)** | CID22-test + CLIC-2024-test + GB82-SC-test | `150` images (photo/UI/synth) | Final `N × M` BD-rate & Pareto tables |
| **Held-Out Test (HDR)** | BT.2100 PQ 10-bit stills (`1000–4000` nit) | `30` frames | Display-referenced CVVDP dual-scaling |

### 4.2 Quantitative Evaluation Suite
Evaluate steering arms `A ∈ {Butteraugli, Margarine, SSIMULACRA2, CVVDP-SDR, CVVDP-HDR, Zensim-A, SSIM2+CVVDP-veto, CVVDP+SSIM2-veto}` against held-out metrics `B ∈ {Butteraugli-p3, Butteraugli-max, SSIMULACRA2, CVVDP-4K, CVVDP-Phone, CVVDP-HDR, Zensim-A, Zensim-B}` across `d ∈ {0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0}`:

1. **`N × M` Piecewise-Cubic BD-Rate Matrix (`BD_B(A)`):** Akima/PCHIP rate savings (`%`, negative = better) vs. baseline Butteraugli.
2. **Goodhart Gap (`G(A, B)`):** `BD_B(steer = A) - BD_B(steer = A, veto = B)`. Positive `G(A, B)` with `|BD_A(A, veto=B) - BD_A(A)| < 0.3%` quantifies Goodhart suppression at near-zero self-metric cost.
3. **Pareto-Front Occupancy (`%`):** Share of `(A, d)` points non-dominated in `(rate, -SSIM2, -CVVDP, Butteraugli_p3)`.
4. **Systems Envelope:** Median wall time (`ms/MP`, pinned 1-thread and multi-thread) and peak RSS (`MB/MP` via `/usr/bin/time -v` / `heaptrack`), highlighting Margarine (`~4×` faster, `~¼` RAM) and dirty-cone `PatchSession` speedups.
5. **2AFC Human Validation:** Bitrate-matched (`±2%`) two-alternative forced choice on calibrated SDR (`Standard4k`) and HDR (`LG OLED PQ`) displays (`30` held-out crops × `3` tiers), scaled via Bradley-Terry / JOD with `95%` bootstrap CIs.

### 4.3 Controlled Six-Step Ablation Ladder (`A1` -> `A6`)

| Step | Configuration Delta | Failure Mode Isolated | Expected Quantitative Signature |
| :--- | :--- | :--- | :--- |
| **`A1`** | Naive plug-in (`RelativeToScore`, headline score, `T = d`) | §1.2–§1.5 | `> 2×` bitrate drift, crop non-invariance |
| **`A2`** | `+` Calibrated `PowerLaw (s, α, p)`, `W·H` ext->int norm, `T(d)` | §1.3–§1.5 | Bitrate band tightens to `[0.7x, 1.4x]`; eliminates bloat & collapse |
| **`A3`** | `+` Stream-faithful recon (WP-DC + Gaborish + EPF + `MidP` XYB) | Decode mismatch | `0.5%–2.0%` BD-rate gain across all metrics |
| **`A4`** | `+` Role 5 linear internal energy (`weighted_sum`/`distortion`) vs headline score | §1.2, §1.6 | Stable `λ_E` across `d ∈ [0.5, 5.0]`; faster convergence |
| **`A5`** | `+` Role 5 heterogeneous cross-metric veto (`Ssimulacra2 + Cvvdp`, `Margarine + Cvvdp`) | §1.7 (Goodhart) | `50%–80%` drop in worst held-out BD regression, `< 0.3%` self-BD cost |
| **`A6`** | `+` Role 6 asymmetric 4-octave `O(e)` EPF sharpness fitting | Symmetric blur | `+1–3` SSIM2 / higher 2AFC texture preference without blocking |

---

## 5. Key Takeaways

1. **Pluggability is a role contract, not a single callback:** Partitioning reference masking (Role 1), quadratic surrogates (Roles 2–3), degree-1 homogeneous full-frame maps (Role 4), linear-energy incremental patch search with veto (Role 5), and asymmetric edge restoration (Role 6) enables diverse built-in and custom IQA families to steer JPEG XL cleanly through one unified `zenpsy-api` interface.
2. **Normalization geometry is as load-bearing as HVS math:** Converting extensive Euler shares (`Σ m_p = E`) to intensive densities (`d_p = (W · H) m_p`), compensating the AM-GM block crest gap, and aligning `tile_dist`, `final_score`, and `T(d)` units are necessary and sufficient for resolution- and display-coherent closed-loop control.
3. **Heterogeneous judging turns pluggability into optimality:** Pairing a linear-energy ranker with an orthogonal cross-metric veto closes the Goodhart gap and pushes encoding onto the multi-metric perceptual Pareto frontier.
