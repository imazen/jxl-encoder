# JPEG XL Encoder (Rust) - Claude Code Instructions

## CI test harnesses and release feature closure (2026-12-04)

[CI test layout](docs/CI_TESTS.md): `autotests = false` registers 21 integration
targets. Existing top-level sources remain module inputs to four shared
harnesses; use module-qualified filters and run `scripts/check_ci_test_targets.py`
after changing targets or recipes. Process-global overrides and single-install
tuning tests retain separate processes. Native runtime commands share the release
feature closure, including the tuning runner's `tuning-override`; disabled-feature
contracts retain small separate closures. Four expert shards divide core, alpha,
geometry, and prepared/color/CLI work. Parallel alpha validation discovers the
complete nine-cell artifact run rather than assuming `run-0`.

## September 15: candidate tiles consume max refinement

[Contract and validation](docs/ZENSIM_REFINEMENT_2026-09-15.md): candidate tile
queries use complete `ScoredAttribution::refinement_gain`, including max terms;
coverage checks use the matching refinement list. Named-profile density
controls are unchanged. Both frozen Rev3 recovery ensembles finish native
assessment, 756 neutral ladder pairs exact and 1,782 old/new fast records exact.
RD/target gates still fail; do not promote or tune from these EVAL results.


## September 14: frozen ensembles and native neutral control

[Current evidence](docs/ZENSIM_ENSEMBLE_NATIVE_2026-09-14.md): optional candidate
mounts accept hash-bound ensembles through the existing Rust scorer. Native
calibration binds complete composition and actual formula revision. Preserve the
original discrete seed when its float quantizer field is unchanged: recomputing
it changed zero-gain outputs. All 2,646 neutral ladder pairs now match exactly;
seven models complete native assessment, four refuse unsupported spatial terms.
No model is promoted; see the sibling zensim report for independent RD diagnostics.


## Weekly conformance sweep (2026-10-25)

`tools/conformance-sweep` encodes random real-image cells (corpus crop, size
1x1 to 2049-wide, 24 layouts, lossless or lossy, effort, distance, option
set, streaming, ICC, EXIF/XMP) and checks each with **three decoders**:
djxl v0.13, upstream jxl-rs (crates.io `jxl`, latest release) and
zenjxl-decoder (sibling checkout). Every cell derives from `(seed, index)`;
replay with `--seed S --only N` and the same `--images`/`--icc` inputs.
Verdicts: `FAIL` = ours (all decoders agree, djxl fails, or both Rust
decoders against djxl); `DECODER` = one Rust decoder is the odd one out,
logged for `docs/DECODER_FINDINGS.md` (the ledger of decoder bugs and their
upstream report status; reports outside imazen/lilith need owner approval).
Completed cells are appended to `results.partial.tsv` during a run; final
`results.tsv` keeps index order. An interrupted journal is partial evidence,
not a successful sweep. `just conformance-journal-check <out>` verifies a
completed journal against its final table.
Run: `just conformance-sweep <out> <icc-dir> <images>... [--seed N]
[--minutes N]`, ICC set from `scripts/fetch_icc_profiles.sh`. Scheduled
weekly by `.github/workflows/weekly-conformance.yml` (Monday 05:00 UTC,
seed = week number); it opens or comments on one issue labelled
`conformance-sweep`, assigned to lilith, and uploads failing streams. The
first 20-minute local run (121k cells) found six encoder bugs, all fixed
the same day (see Resolved Bugs 2026-10-25). Harness traps: djxl's integer
output is clamped and 8-bit output dithered (compare clamped values); djxl
ignores `--bits_per_sample` for PAM; lossy alpha is inexact whenever
`effective_resampling() > 1`, which includes `EncoderStrategy::Libjxl` at
d >= 10; SimplifyInvisible rewrites colour under alpha 0. PQ/HLG/BT.709 float layouts (2026-10-25): compared in
the clamped [0, 1] signal range (lossy decodes, cjxl's included, go far
negative in PQ near black) and held to cjxl's error on the same source,
`ours <= 1.5 * cjxl + 0.015` unless our file is >= 15% smaller (e8+ sits
at a lower rate than cjxl: 2x its signal error for 6-15% fewer bytes on dark
BT.709), on cells >= 32 px without noise, LF frame or progressive DC. The
fixed bound catches a halved PQ light level in 3 of 40 cells; this, 25. HLG skips the cross-decoder check (DECODER_FINDINGS Z1).
Images under 1024 px get twice the fixed bound (2026-10-26): a mean over a
few samples does not average out one bad block, and cjxl v0.12 itself
reaches 1.22x the plain bound there at e<=7 (3.8x at e8+), ours 1.13x,
against at most 0.79x / 0.66x from 64x48 up (51,936 cells, seeds 7-9).
`--reference-study [--study-max-pixels N]` re-measures this: it encodes
each small lossy cell with cjxl too (mapped options: noise, gaborish, epf,
lf_frame/progressive_dc, patches, dots, faster_decoding) and writes
`reference_study.tsv`. Since November 4 the shared reference writer preserves
alpha through PAM and passes the supported per-cell options; older records
that used alpha-free PPM do not supply a like-for-like byte comparison.
[Record](benchmarks/sweep_tiny_bound_2026-10-26.md).

## Project Overview

This is a work-in-progress Rust implementation of a JPEG XL encoder.

**Reference Target: Full libjxl** — We started by porting libjxl-tiny as a stepping stone,
but now target full libjxl quality and feature parity. libjxl-tiny was useful for initial
correctness verification, but is no longer the reference for quality comparisons or new features.

## Reference Implementations

The live reference is [libjxl v0.13.0](https://github.com/libjxl/libjxl/releases/tag/v0.13.0)
at `5a7da83447212fe4900fc29ce97430b881caa67e`. CI verifies the release
archives or builds tools from the pinned tag. Set `CJXL_PATH` and
`DJXL_PATH` to the verified tools when running tests locally. A build
under `~/tmp/libjxl-v013-build/tools/` is also discovered on Linux.

Resolve runtime calls through `jxl_encoder::test_helpers::{cjxl_path, djxl_path}`.
Both require the exact release token and report the tool path and raw banner
when version probing fails. The packaged v0.11.1 tools are unsuitable for
the current gates. They use a different 2x downsampling policy, which
distorted the earlier issue-102 comparison.

Historical v0.12.0 native object oracles, frozen reference CSVs and
benchmark replays retain their own pins. The envelope sweep accepts both
release paths explicitly. Record the actual banner because the v0.12.0
Linux release archive and source tag report different commit IDs.

- **libjxl (C++)**: `~/work/jxl-efforts/libjxl` - **PRIMARY** reference encoder/decoder
  - Use cjxl for quality comparisons and RD benchmarks
  - Use djxl for decode verification
- **libjxl-tiny (C++)**: `~/work/libjxl-tiny` - Historical stepping stone (DO NOT USE FOR REFERENCE)
  - Was used for initial port verification, now superseded
  - See [docs/archive/LIBJXL_TINY_PORT.md](docs/archive/LIBJXL_TINY_PORT.md) for historical port details
- **jxl-rs (Rust decoder)**: `~/work/jxl-rs` - **PRIMARY** Rust decoder for roundtrip tests
  - GitHub: https://github.com/lilith/jxl-rs (more conformant and complete)
- **jxl-oxide (Rust decoder)**: `~/work/jxl-efforts/jxl-oxide` - Alternative Rust decoder

## IMPORTANT: Reference Target is libjxl, NOT libjxl-tiny

**libjxl-tiny was a stepping stone. It is no longer the reference for quality or features.**

Quality comparisons should use cjxl (full libjxl) as the baseline. libjxl-tiny produces
lower quality at the same distance parameter due to different quantization constants and
lack of advanced features (error diffusion, better cost models, etc.).

**DO NOT:**
- Compare our output with libjxl-tiny for quality assessment
- Use libjxl-tiny constants or algorithms without checking full libjxl

**DO:**
- Compare RD curves against cjxl at effort 5-7 (Hare/Wombat/Squirrel)
- Read full libjxl source for algorithm details
- Use djxl for decode verification (works for both)

## IMPORTANT: Decoder Testing Priority

**ALWAYS use jxl-rs as the primary decoder for roundtrip validation tests.**

1. **jxl-rs** (`~/work/jxl-rs`) - Use FIRST for all roundtrip tests
2. **djxl** (libjxl CLI) - Use for compatibility verification with reference implementation
3. **jxl-oxide** - Use as secondary/alternative decoder

When adding or modifying roundtrip tests, ensure BOTH jxl-rs and djxl are tested.
Never omit jxl-rs from decoder validation.

## CRITICAL: PNG Color Metadata Causes Bogus Butteraugli Scores

**This has wasted days of investigation TWICE. Read this before any butteraugli comparison.**

**The problem**: `butteraugli_main` (libjxl CLI) uses the CMS to linearize input images.
Different PNG color metadata → different linearization → different scores, even for
identical pixel data. This produces up to **2x score inflation** that looks like a quality bug.

**How it happens**:
- Most codec-corpus PNGs have `gAMA=0.45455 + cHRM` chunks (no `sRGB` chunk)
- `butteraugli_main` linearizes these with pure gamma 2.2: `pixel^2.2`
- Our JXL files declare `TransferFunction::Srgb` (the correct thing to do)
- `butteraugli_main` linearizes JXL with sRGB TF: linear segment below 0.04045, then `((x+0.055)/1.055)^2.4`
- These differ significantly in darks — gamma 2.2 vs sRGB TF diverge by up to 5% near black
- Result: `butteraugli_main source.png our.jxl` compares gamma-2.2-linearized vs sRGB-linearized → inflated score

**The fix — three valid approaches**:
1. **Use Rust butteraugli** (always applies sRGB TF consistently to both images) — PREFERRED
2. **Strip PNG metadata** before comparison: `convert source.png -strip stripped.png`
3. **Add sRGB chunk** to source: both images linearize with sRGB TF

**What does NOT work**:
- Comparing `butteraugli_main source.png our.jxl` directly (metadata mismatch)
- Decoding our JXL to PFM and comparing (PFM is assumed nonlinear sRGB by butteraugli_main)
- Assuming inflated scores mean quality is bad (they might just mean metadata mismatch)

**History**:
- Feb 15, 2026: wasted a session investigating "2x worse external scores" — was metadata mismatch
- Previously in butteraugli crate: similar TF mismatch caused months of wrong parity conclusions

**The old comparison scripts at `/tmp/run_cmp3.sh` (was /tmp — wiped; use ~/tmp
for any rebuild) used `butteraugli_main` and are UNRELIABLE unless source PNGs
are metadata-stripped first.**

**The correct way to compare quality against cjxl:** `just quality-compare` — uses in-process
Rust butteraugli on both encoders' output, decoded via jxl-oxide in linear RGB. Completely
immune to PNG metadata issues.

## Multi-Metric Perceptual Backend (2026-05-25)

The iterative quantization loop ("buttloop") is now **metric-agnostic**.
It is driven by a pluggable `PerceptualBackend` trait (`vardct/perceptual_backend.rs`)
with three selectable metrics, chosen explicitly by the caller:

```rust
LossyConfig::new(distance)
    .with_perceptual_metric(PerceptualMetric::Butteraugli) // default
    // or Cvvdp, or Zensim
    .with_perceptual_device(PerceptualDevice::Auto)        // Auto | Cpu | Gpu
```

**Metrics + verdicts** (from the 7-backend × 1,134-cell tracking sweep,
`benchmarks/cvvdp_vs_buttloop_tracking_2026-05-24.tsv`):

| Metric | Cargo features | Pareto-front | Verdict |
|---|---|---|---|
| **Butteraugli** | (default) | 67.7% | DEFAULT — Pareto-optimal, all W44 calibration built on it |
| **CVVDP** | `cvvdp-loop` (+ `cvvdp-loop-cpu`, `cvvdp-loop-tighten`) | **95.4%** | OPT_IN (improved) — after Phase 8 refit; -7.4% bytes, -27% wall vs B |
| **Zensim** | `zensim-loop` (+ `zensim-loop-gpu`) | 65.3% | OPT_IN — calibration over-loose; Phase 8-zensim refit pending |

**Invariants** (binding, verified by tests on every change):
- Default path (butteraugli, no opt-in) is BYTE-IDENTICAL regardless of
  which metric cargo features are compiled (hash-locks 36/36).
- `EncoderStrategy::Libjxl` ALWAYS forces Butteraugli via
  `resolve_perceptual_metric()` — strict cjxl-parity (byte-lock 4/4),
  regardless of `with_perceptual_metric()`.
- Per-content-class auto-dispatch is intentionally OUT OF SCOPE — the
  user explicitly selects the metric.

**Score direction**: the trait normalizes every metric to butteraugli
direction (smaller = better). CVVDP JOD → `(10 - jod).clamp(0, 10)`;
zensim 0-100 → `(100 - score).clamp(0, 100)`.

**Per-metric tuning**: each backend ships its own block-reducer constants.
The critical one is `K_TILE_NORM` (the 16th-power-norm premultiplier in
the per-block reducer): Butteraugli 1.2, CVVDP **0.16** (Phase 8g refit —
the single change that took cvvdp 40%→95% Pareto), Zensim 1.2
(butter-parity placeholder; Phase 8-zensim will refit). CVVDP also has
`CVVDP_DIFFMAP_RENORM_SCALE = 0.018` (Phase 8c — derived as
`(target_c/target_b) × (mean_b/mean_c)`, NOT `mean_b/mean_c`).

**Reference docs**: `docs/RFC_MULTI_METRIC_PERCEPTUAL_BACKEND.md` (API),
`docs/RFC_PERCEPTUAL_METRIC_REQUIREMENTS.md` (what a metric needs),
`docs/CVVDP_FORK_DECISION.md` + `docs/ZENSIM_FORK_DECISION.md` (verdicts),
`docs/CVVDP_W44_GATE_TRANSFER.md` (which W44 gates transfer vs need
re-calibration per-metric). The metric CPU/GPU crates live in
`~/work/zen/zenmetrics/crates/{cvvdp-gpu,cvvdp-cpu,zensim-gpu}` and
`~/work/zen/zensim/`.

**Queued follow-ons**: Phase 8-zensim (K_TILE_NORM refit, 65%→85%+),
Phase 7-zensim (docs), zensim-gpu GPU-native diffmap kernels (currently
CPU-fallback), cvvdp-cpu structural perf (strip-pipeline + f16 for
150ms→50ms at 1024²).

## Complete candidate serving in the zensim loop — September 8, 2026

Custom `bake:<path>` overrides now load per encode and use the complete
`BakeScorer` pixel/attribution surface. Do not restore width probing or a
first-iteration gradient for candidates. Fresh maps begin at the first
reconstruction; explicit stale arms retain their map lag. Signed/abs legacy
signal-fold controls refuse custom bakes. Unsupported spatial integrands
refuse rather than silently dropping model terms. Named-profile defaults
remain historical; the new candidate route is intentionally distinct.

[Binding and RD evidence](benchmarks/zensim_candidate_binding_2026-09-08.md):
840 candidate ladders complete and maps change delivered pixels, but D/H3
has no established broad RD gain. Photo means regress slightly on both
independent judges; documents regress on Butteraugli. Keep this negative
finding when selecting/tuning models. The existing target harness's seed
staircase and old seed head are not canonical train-family calibration.

## Config over flags — the Phase 1 pattern (2026-08-31)

Design doc: [`~/work/zen-workspace/CONFIG_OVER_FLAGS_2026-08-31.md`](../../zen-workspace/CONFIG_OVER_FLAGS_2026-08-31.md).
Owner directives it encodes: *"feature flags are lowkey evil"*, *"env vars are
slow and bad"*, and the constraint that shapes it — *"we will continue exploring
alternate IQA and search methods and encoding modes."* The goal is the **same or
more** exploration surface at a fraction of the build permutations, with every
variant compiled and therefore type-checked, lintable and testable.

**The measurement this repo starts from** (2026-08-31): **37** cargo features,
**205** `env::var` calls across **57** distinct names in `src/`. Only ~29 sit
near a `OnceLock`/`static`, so ~176 are re-read on every call, and ≥ 8 are
inside loop bodies. `env::var` allocates a `String` and takes a process-global
lock per call. Concentration: `vardct/zensim_loop.rs` 27, `vardct/encoder.rs`
22, `modular/tree_learn.rs` 22.

**Phase 1 landed first on `vardct/zensim_loop.rs`** (the densest file) and is the
template for the rest. Copy its shape:

1. **One typed config struct** (`ZensimLoopConfig`) whose `Default` is EXACTLY
   the shipped behaviour, so the fitted constants are visible defaults instead
   of runtime string parses.
2. **One `from_env()` compatibility shim** that parses the environment **once
   per encode** into that struct. Every env name keeps its shipped meaning,
   default and validation, so existing harnesses run unchanged. Phase 2 deletes
   the shim knob by knob as callers learn to set the struct.
3. **Closed sets become enums** — `MapArm` (8 arms, was 8 string literals
   `matches!`-ed at 6 sites), `H3GainMode` (4), `Controller` (2).
4. **Instrumentation becomes an observer**, not env: a `ZensimLoopObserver`
   trait with defaulted no-op methods, plus an `EnvTraceObserver` shim that
   reproduces the old TSV sinks byte for byte.
5. **Exactly one `std::env::var` call site survives per file** (a private
   `env_str` helper). `grep -c 'std::env::var' <file>` is the check, and it must
   print `1`.

### The two shapes the design doc got wrong, corrected against real code

The doc is a proposal, not a contract. Two of its shapes did not survive first
contact and the corrections are load-bearing:

- **`Controller`**: the doc proposed `PowerLaw { exp, clamp }` /
  `Secant { min_eps, min_dlnl }` as alternatives. They are not. The secant falls
  back to the power law *per step* on four documented conditions, so `exp` is
  load-bearing inside `Secant` too, and `clamp` bounds the output of both. Both
  arms carry both. A `Secant` without an `exp` is a controller that cannot take
  its own first step.
- **The observer**: the doc proposed a single
  `on_iteration: Option<&dyn Fn(&IterationRecord)>`. One closure cannot carry
  this loop's instrumentation — four payloads fire at four different points (the
  tile field mid-iteration before redistribution, the compare result after it,
  the controller step at the end of the iteration, the summary once per encode).
  A closure would have to take a sum type and re-dispatch inside, which is a
  `match` pretending to be a signature. Use a trait with defaulted no-op
  methods: a harness implements only what it consumes.

### The bar: byte identity, proven, not asserted

Phase 1 is **behaviour-preserving**. That is the whole property, so it needs
evidence, not a claim.

- Hash locks must be **byte-identical**, and none may be relocked. If a lock
  moves, the shim changed behaviour — stop and find out why.
- The zensim loop has **no hash-lock coverage at all** (it is behind
  `zensim-loop` AND an explicit `PerceptualMetric::Zensim` opt-in), so the locks
  can only prove the absence of collateral damage. Direct evidence comes from
  [`examples/zensim_config_byte_identity.rs`](jxl-encoder/examples/zensim_config_byte_identity.rs)
  + [`scripts/zensim-loop-eff/byte_identity_matrix.sh`](scripts/zensim-loop-eff/byte_identity_matrix.sh):
  per-cell SHA256 over a real corpus across an env matrix, run on both sides of
  the change, `diff -r` empty. **Any file that gets this treatment and has no
  lock coverage needs the same kind of harness before the refactor, not after.**
- **Where a refactor moves ARITHMETIC rather than just a read, pin it with a
  bitwise differential test against the frozen pre-refactor block.**
  `config_tests::controller_step_is_bit_identical_to_the_pre_refactor_block`
  does this for `Controller::step`: ~300k cases on `to_bits()` (not `==` —
  `eps_hat` is NaN on every non-secant branch), plus an assertion that all seven
  branches were actually reached, because silence is not coverage. It found
  nothing, which is the point; it now stands as the gate on any future edit to
  the step rule. This is cheap, needs no build of the rest of the crate, and is
  strictly better evidence than "the bytes did not move on my corpus."
- **Do not "fix" anything while you are in there.** A behaviour change smuggled
  into a mechanical refactor makes the byte-identity proof worthless. Found bugs
  get reported, not fixed in the same commit. `JXL_ZENSIM_TARGET_SCORE` accepts
  `nan`/`inf` because it has no `.filter()`; that survived Phase 1 deliberately.

### Trap: two TSV column shapes are contracts

- `JXL_ZENSIM_TRACE` is **7 columns** and is numerically diffed against
  committed TSVs by the substrate probe in
  `scripts/zensim-loop-eff/analyze_23shot.py verify`. It must not gain columns —
  which is exactly why `JXL_ZENSIM_SECANT_TRACE` (10 columns) is a **separate
  file** rather than extra columns on that one.
- `JXL_ZENSIM_ATTR_PROBE` is **4 columns** and is asserted by
  `tests/zensim_attr_smoke.rs` and `tests/zensim_h_arms_smoke.rs`
  (`split('\t').skip(1)`, then exactly 3 finite floats).

`byte_identity_matrix.sh` captures all four sinks, normalises the wall-clock
columns out, and records the distinct per-sink column counts, so a shape change
shows up as a diff rather than as a silently broken analysis script months
later.

### What Phase 1 could NOT collapse in this file (the Phase 2 input)

Two knobs are structurally late and stay resolved outside the config; both are
already read-once, so neither costs anything per iteration:

- **`JXL_ZENSIM_CTRL_EXP` / `JXL_ZENSIM_S4_EPS`** — the S4 arm-B3 per-image
  elasticity prior reads the IMAGE, so the controller exponent cannot be a
  constant field. The config carries the validated override plus the
  prior-enabled flag; `Controller` is built inside the loop once the exponent
  resolves. Order is load-bearing: an explicit exponent wins outright and the
  prior is then never invoked.
- **`JXL_ZENSIM_RD_PROFILE` / `JXL_ZENSIM_MAP_BAKE`** — both mount through
  process-wide `OnceLock`s (the mount leaks a `ProfileParams`, and
  `RD_BAKE_BYTES` may only be `set` once), and the map-bake mount is
  additionally **lazy on purpose**: it `eprintln!`s and can `panic!`, so
  hoisting it to construction would fire those on encodes that never use the
  arm. Phase 1 moved the env READ into the config and passes the spec/path down;
  the mounts kept their `OnceLock` and their laziness.

## ACTIVE WORK PROGRAM 2026-08-30 — five tasks, root causes established

Owner-directed after the #45/#76/#96 program closed. **Every one of these
touches this repo, so they are strictly sequential — claim `.workongoing`,
finish, release.** Root causes below are MEASURED, not hypothesised; do not
re-derive them from scratch, but do re-verify any premise you are about to
build on (this file has been wrong before).

### T1 — e≤9 resampling domain fix + re-lock — DONE 2026-08-30

Shipped. Full record: "RESOLVED 2026-08-30: e≤9 `with_resampling(N)`
downsampled in the WRONG domain" under Resolved Bugs, plus
`benchmarks/jxl_resampling_domain_2026-08-30.{tsv,meta,md}` and the
`vardct/resampling.rs` divergence row. Headline: the box (4×/8×) and sharper
(2×) wrappers now filter the opsin planes like libjxl does, via the shared
`to_opsin_planes` / `from_opsin_planes` helpers the e≥10 iterative path was
refactored onto byte-identically. Butteraugli −33.6…−41.2 % at 2× and bytes
down at the same time; 53/53 pre-existing hash locks byte-identical, 5 new
`resampling > 1` cells added (there were none below e10 — that is why the bug
survived).

**Two corrections to what this section used to say.** (1) It scoped the fix as
"e≤9". The *sharper* half is e≤9, but the box 4×/8× kernel is
effort-independent, so the fix necessarily moves `r4`/`r8` at e10+ as well
(no lock covered those either). (2) It quoted "butteraugli 19.68/30.20 vs
7.20/10.66" as the size of the effect. Those were two single d1.0 cells; over
the 4-image × 5-distance × 6-effort × 3-factor grid the 2× effect is
21.3–22.8 → 12.6–15.0, i.e. large but not 3×.

**Spun out and also fixed**: the new RGBA lock cell exposed an unrelated
pre-existing defect — lossy `resampling > 1` with alpha wrote
`ec_upsampling = 1` next to colour `upsampling = N`, which is invalid and
undecodable. See the RESOLVED Known Bug of the same date.

### T2 — zensim secant guard thresholds — DONE 2026-08-30, and the brief above
### it was WRONG on three counts

`vardct/zensim_loop.rs`. The controller measures elasticity
`ε̂ = Δln L / Δln S` from the last two iterates. **Sign convention that is easy
to get backwards: higher quant_field = MORE bits = LESS loss, so ε̂ is
NEGATIVE.** That much held. What this section used to say, and what measuring it
showed (full evidence:
[benchmarks/zensim_secant_min_dlnl_2026-08-30.md](benchmarks/zensim_secant_min_dlnl_2026-08-30.md)):

- It said "Fix = a min-|Δln L| guard". **That guard already existed** (since
  `bbc2354c`, as `(cur_log_l - prev_log_l).abs() > 1e-3`). The outstanding work
  was that its threshold was guessed.
- It said the guard catches the overshoot. **At 1e-3 it never fires.** The
  smallest |Δln L| over 1053 secant-eligible steps is 3.11e-3, so every
  threshold ≤ 3e-3 is provably inert. 1e-3 is kept, but as divide-by-zero
  protection only — every value large enough to bite is a secant-disabler.
- It cited an 8.2-point overshoot (t=70, 71.0 → 61.8). **Scored against the
  approach direction, nothing in the sweep exceeds 3.07 and no cell exceeds 5.**
  That figure predates the move to `ctrl_exp` 1.0 + the S4 per-image prior and
  the Profile C bake.

**The axis that governs step size is ε̂ itself, not its numerator.** The step is
`(ln L_t − ln L)/ε̂`, so a SHALLOW measured elasticity extrapolates to a huge
step — and on this substrate ε̂ collapses via a large Δln S (the ±ln 2 clamp
permits it), never via a tiny Δln L. Worst observed cell: |Δln L| = 0.0367
(37× the guessed guard, "healthy") with ε̂ = −0.178, asking for a 41 % scale
cut. A |Δln L| guard cannot catch that at any inert setting.

Fix shipped: the |ε̂| floor that was always present in the shape
`eps_hat < −1e-6` — a sign test, not a trust region — is now
`SECANT_MIN_EPS_DEFAULT = 0.25`, fitted on a threshold sweep (plateau 0.20–0.30
under both emit modes, matching the tail/body split of the measured |ε̂|
distribution: min 0.043, 25/779 steps below 0.20, median 0.589). It removes the
worst overshoot (3.07 → 2.17), halves median overshoot, and leaves decoded
census and median |err| UNCHANGED at both budgets and both emit modes. Both
thresholds are env-overridable (`JXL_ZENSIM_SECANT_MIN_DLNL`,
`JXL_ZENSIM_SECANT_MIN_EPS`) and a controller diagnostic trace is available at
`JXL_ZENSIM_SECANT_TRACE` (separate file from `JXL_ZENSIM_TRACE`, whose 7-column
shape is numerically diffed by the substrate probe and must not gain columns).

Caveats that stay open: n = 27 cells/arm and the adopted guard engages on 2 of
them, so the threshold choice rests on the plateau + the 779-step distribution,
not on the two cells; and the corpus is NOT the registered nine (city/dog/girl +
the gb82 crops live under `/mnt/v`, absent on the mac). Re-running
`scripts/zensim-loop-eff/run_secant_guard_fit.sh` on the `/mnt/v` corpus is the
confirmation this work does not have. Note also that the loop never
entropy-codes, so its traces have no bytes column — per-iterate bytes only come
from separate budget-capped full encodes.

### T3 — e7 sectioned wall via content-adaptive K — DONE 2026-08-31 for e7 t=1
### and BOTH e9 cells; e7 t=8 lands at 1.58x, NOT 1.30x, and here is why

Shipped: the sectioned per-group learns no longer prune a fixed K=8 by root
cost. ONE whole-image probe tree is learned per encode and every group's
learn gets the predictors that tree's leaves actually use, capped at the old
K and cut at a fitted cumulative leaf-mass coverage. The COUNT is chosen by
content (4 on a concentrated photo tree, 8 on a spread document tree), and
the set is chosen BEFORE the gather, so the tokenization and the token/ebit
columns shrink with it — the old prune ran after the gather and only ever
shrank the split search.

Full record: `benchmarks/jxl_sectioned_adaptive_k_2026-08-31.{tsv,meta}`
(+ the `_t1`, `_bar`, `_corpus`, `_picks`, `_leaves*` siblings), the three
constants' own rustdoc in `modular/section.rs`, the LIBJXL_DIVERGENCES.md
section-D row, and `scripts/{select_sectioned_k_corpus.py,
fit_sectioned_k_gate.py,sectioned_k_bar_cell.sh}`.

**Wall vs cjxl v0.12 on the bar cell (photo 3840x2160, min of 5 interleaved
repeats), before -> after:**

| cell | cjxl | before | after | bar |
|---|---|---|---|---|
| e7 t=1 | 7.22 s | 11.52 s (1.60x) | 8.90 s (**1.23x**) | MET |
| e7 t=8 | 1.10 s | 1.96 s (1.78x) | 1.80 s (**1.64x**) | NOT met |
| e9 t=1 | 41.97 s | 44.79 s (1.07x) | 33.14 s (**0.79x**) | MET, and now beats cjxl |
| e9 t=8 | 6.07 s | 6.78 s (1.12x) | 5.85 s (**0.96x**) | MET, and now beats cjxl |

Bytes on that cell +0.32 % (e7) / +0.26 % (e9). **e9 did not regress — it
improved on both axes of the bar.** (Those e9 numbers are explicit
`SectionedTrees::On`; `Auto` still routes e>=8 to the global tree.)

**e7 t=8 is NOT predictor-count-bound and no gate reaches 1.3x there.**
Measured on the same cell: the maximum possible reduction, fixed K=4, lands
at 1.38x with cjxl's process wall as the denominator and ~1.56x against its
encode-only wall. The gate gets 1.78x -> 1.64x and that is the end of this
lever. The remaining t=8 gap is the OTHER lever named in #99 — a cheaper
split search over the kept set — plus the fact that at 8 threads the probe's
~200 ms is 10 % of a 1.7 s encode while at t=1 it is 7 % of 8.9 s.

**Three corrections to what this section used to say.**

1. It framed the fixed K=8 default as the byte-safe baseline that a gate had
   to avoid regressing. The corpus says K=8 is ITSELF a regression: vs no
   pruning at all it costs **+0.38 % bytes mean / +6.54 % max** on the train
   split and **+1.12 % mean** on the gb82-sc screens. The 2026-08-28 sweep
   could not see this because it used K=8 as its own baseline. The gate
   recovers most of that on the content where it fires and leaves the rest
   byte-identical.
2. It said e9 "sits inside the 1.3x bar only because its surrounding encode
   buries the same absolute cost". True before; the fix is worth MORE at e9
   (-26 % t=1) than at e7 (-22 %), because the e9 learns are deeper and the
   one probe amortizes over more work.
3. `find_best_split` at 4.7 s of an 8.5 s learn held up exactly
   (`profile-phases` on the same cell: learn 8.65 s, find_best_split 4.83 s
   of an 11.54 s encode).

**Method traps that cost real time here — do not repeat them.**

- **Block-ordered repeats INVERTED the sign at e7 t=8.** Five reps of arm A
  then five of arm B reported the gate +10.4 % slower; interleaving both arms
  inside each rep reports it **7.9 % faster** (min of 5; a separate 9-rep run
  agrees at -8.7 %). Short multi-thread
  cells drift over a run. `scripts/sectioned_k_bar_cell.sh` now interleaves.
- **The probe must sample EVERY group, not every 4th.** The global probe
  skips groups because it feeds one whole-image tree; the sectioned probe
  feeds N per-group trees and the point of sectioned mode is that groups
  differ. Group-stride 4 cost up to **+12.4 % bytes** on a 4-group crop.
- **Cap the probe TREE SIZE, not just its property resolution.** Uncapped it
  grew 9515 leaves and cost 1.39 s — 14 % of the encode, more than the saving
  it enables. `max_property_values` does not bound node count.
- **A sequential probe is Amdahl serial work**: ~+1 % of wall at t=1, ~+20 %
  at t=8 before it was fanned out across groups.
- **Small probe trees are not trustworthy.** On 362-px chart/line-art crops
  the probe learns 5-15 leaves and its restriction costs up to +8.3 % bytes.
  Hence `SECTIONED_PROBE_MIN_LEAVES`; the gate simply does not fire there.

Held-out honesty: the wall saving generalises (-16.7 % held-out vs -16.1 %
train on fired >= 1 MP cells at t=1) but the byte tail does not (+0.31 % mean
/ **+2.99 % max** held-out vs -0.01 % / +0.92 % train). The +2.99 % is one
cell, a colour patent rescan, and it buys -20.3 % wall on that same cell; it
is present at every coverage below 100 so it is the probe mis-reading that
image, not a threshold that can be nudged.

### T4 — libjxl mimic mode — DONE 2026-08-31 for the ENVELOPE; the brief's
### framing was wrong on scope, and the job surfaced a shipping zen-mode bug

**The codestream envelope is now field-identical to cjxl v0.12.0.** Signature,
`SizeHeader`, `ImageMetadata`, `CustomTransformData`, `FrameHeader` and the TOC
match on every cell of a 196-cell grid (7 fixtures × e{3,5,7,9} ×
d{0.5,1,2,4,7,10,15}); `header_and_toc` went **+24.4 % → +0.3 %**. The whole
residual is inside the entropy-coded sections. Full record:
`docs/LIBJXL_DIVERGENCES.md` §D (the `D-harness` block plus three new rows),
`benchmarks/libjxl_parity_2026-08-31.{tsv,meta}`,
`benchmarks/jxl_dc_smoothing_ab_2026-08-31.{tsv,meta}`,
`benchmarks/jxl_x_qm_scale_ab_2026-08-31.{tsv,meta}`.

**Instrument first.** `scripts/jxl_bitstream_diff.py` (+
`libjxl_parity_sweep.sh`, `make_parity_fixtures.py`) parses the envelope field
by field and prints the first field whose VALUE differs plus the per-TOC-section
byte table, so a residual lands on `LfGlobal` / `LfGroup k` / `HfGlobal` /
`HfGroup p g` instead of "byte 4711 onward". It is a deliberate standalone
re-implementation of the libjxl `d089091a` bit layout — not a call into our
reader or jxl-rs — because a differential that shares code with the encoder
under test cannot see a bug the two share. It self-checks
(`header + TOC + Σ sections == file size`) and says `PARSE INCONSISTENT` rather
than guessing.

**Standing by section** (proportional gap is INVERTED from where the bytes
are): `HfGroup` **+0.9 %** while carrying 85 % of the bytes; `LfGroup` +6.2 %;
`HfGlobal` **+36.2 %**; `LfGlobal` **+34.2 %**; overall +1.9 %. Both global
sections' field-coded prefixes are at parity, so their gap is entirely in the
ANS-coded parts. Per image we already WIN on `gradient_512x512` (−3.3 %), and by
distance at d = 2 and d = 10.

**Three corrections to what this section used to say.**

1. **Scope.** It named the predictor-count / Bernoulli-sampling /
   property-quantisation / dedup gaps as the work. Those are all in
   `LIBJXL_PARITY_TRACKING.md` and all on the **lossless** modular path —
   and `EncoderStrategy` is a `LossyConfig` field. `LosslessConfig` has
   neither the field nor a `with_strategy` setter, and the strategy is read
   only from `LossyConfig::effective_profile_for_image_with_smoothness`. So
   **`EncoderStrategy::Libjxl` is a lossy-VarDCT-only mimic and cannot
   exercise any of them.** Reaching them needs a strategy axis on
   `LosslessConfig` first. (Aside, measured: on lossless our headers are
   already byte-identical to cjxl's and our payload is 20 % smaller.)
2. **The e11 TectonicPlate §A fidelity gaps are in the same bucket** —
   lossless-only, unreachable from the mimic.
3. **"Byte-exactness as an instrument for finding zen bugs" paid off on the
   first serious use**, which is the part of the brief that turned out to
   matter most. See the RESOLVED Known Bug of 2026-08-31: resampling changed
   the image DIMENSIONS on any axis that is not a multiple of the factor, and
   `auto_resampling` made it reachable at `d >= 10` with no caller opt-in.

**What was closed, and the pattern behind it.** Four `all_default` fast paths
existed in the header writers and **not one of them could ever fire**:

- `ImageMetadata`: `is_metadata_default()` was `fn(&self) -> bool { false }` —
  an inert predicate carrying a full doc-comment for a path it never took.
- `ColorEncoding`: the predicate was `is_srgb()`, which demands
  `rendering_intent == Perceptual`; the SPEC default is `kRelative`, which the
  lossy builder sets *to match libjxl*.
- `FrameHeader`: `is_all_default()` demanded `x_qm_scale == 2` (the spec
  default is **3**; only *b*`_qm_scale` is 2) AND `do_ycbcr` (only serialized
  when `!xyb_encoded`). Two independent unreachability bugs, plus a third
  blocker — `flags` was always `0x80`.
- The same predicate also demanded the extra-channel vectors be EMPTY where
  libjxl only needs them at their DEFAULTS, excluding every RGBA frame.

**The lesson worth keeping: a predicate that looks real and is never exercised
drifts from the spec it claims to encode, and nothing notices — because a fast
path that never fires still produces correct output.** The `x_qm_scale == 2`
case was also a latent correctness hazard (a frame emitted `all_default` at 2
would be dequantized at 3). Every one of these is gated on
`header_all_default_fast_paths`, Libjxl-only, so zen-mode hash locks stayed
byte-identical throughout.

**Two divergences closed with measurement, not assumption.**

- `kSkipAdaptiveDCSmoothing` was set on EVERY lossy frame; libjxl sets it only
  for JPEG transcode. **There is no encoder-side algorithm to port** — libjxl's
  own `AdaptiveDCSmoothing` call runs after the DC is already tokenized and
  touches only its private reconstruction copy (its "only useful in tests"
  TODO). It is a pure decoder-side post-filter. Measured A/B: **strongly
  content-dependent** — smooth gradient butteraugli −9…−34 % and ssim2 +0.7…+6.2
  at d ≥ 1, textured photo butteraugli **+0.5…+13.4 %** (a real loss), line art
  and noise neutral. So zen mode's skip flag is a defensible trade, not an
  oversight; doing it *unconditionally* is the open item, and the split falls
  along the `mask1x1` discriminator zen already computes.
- `x_qm_scale` was scored against the auto-resample-REDUCED distance; libjxl
  captures `original_butteraugli_distance` before the rewrite and scores the
  original. 73 of 196 cells affected. Measured with a cjxl reference arm: it is
  a MOVE ALONG THE RD CURVE — the gated arm lands within 0.1–1.7 % of cjxl's
  rate where the ungated arm sat 6–15 % under, and at that rate we beat cjxl
  (ssim2 −18.32 vs −23.17 on frymire e5). Zen adoption needs a matched-rate
  comparison that grid does not provide.

**Named next steps, in the order the harness ranks them.**

1. Port `DecodeContextMap` + an ANS reader into `jxl_bitstream_diff.py`. It is
   the only way past the two global sections' field-coded prefixes, and it is
   what turns "`HfGlobal` +36.2 %" into a structure name.
2. `hfglobal.used_orders` differs on 32 of 196 cells and **goes both ways**
   (11 cells `1 → 0`, but also 2 cells `2 → 3`) — a genuinely different
   coefficient-order selection rule, not an over-spend.
3. `lfglobal.block_ctx_map.qf_thresholds` differs on 12 cells (+3 counts).
4. A content gate for `kSkipAdaptiveDCSmoothing` in zen mode.
5. A strategy axis on `LosslessConfig`, without which the whole of
   `LIBJXL_PARITY_TRACKING.md` stays un-A/B-able.

**Method traps worth not repeating.** (a) The codestream headers are
zero-padded to a byte boundary before the first frame; a parser that misses it
still decodes every later field, just shifted, and emits plausible garbage — a
32×32 image reporting `num_passes = 2` and a custom crop origin — rather than
failing. (b) The original e{3,5,7} × d{0.5,1,4} grid could not see ANY of the
four `all_default` paths, the `x_qm_scale` divergence, or the dimension bug;
widening to e{3,5,7,9} × d{0.5..15} surfaced all of them at once. (c) The RGBA
byte-lock cells earn their place precisely because they are the only ones where
the outer fast path cannot fire — they are what separated the nested
`ColorEncoding` divergence from the outer `ImageMetadata` one.

### T5 — make the sectioned estimator accurate — DONE 2026-08-30, and the
### brief above it framed the problem as the wrong SIGN

Shipped. `estimate_encode_sectioned` is now a MAX of two phases instead of a
sum. Full record:
`benchmarks/jxl_sectioned_thread_dense_2026-08-30.{tsv,meta}` (192 cells × 3
repeats), the constants' own rustdoc in `heuristics.rs`, and
`scripts/mem_sectioned_model_fit.py` (re-run it after any re-measure; it names
the cell that binds each per-worker constant). That script **refuses to run
when its constants have drifted from `heuristics.rs`** — it re-reads all
eleven of them plus `SECTIONED_GROUP_DIM` out of the crate and exits 3 on any
mismatch or rename, because a calibration tool that reports margins for a
model nobody ships is worse than no tool. It also prints the superseded
additive model alongside the current one as a REGRESSION BASELINE, so the
12→0 under-prediction and 2.77×→2.28× improvements stay checkable rather than
being a claim in a commit message.

**The measured root cause was NOT a mis-set per-worker constant.** The brief
said the e9 term over-predicts palette content because 36 MiB/worker was
calibrated on photo while imac_dark measures 4.3 MiB/worker. That 4.3 figure
is an artefact of differencing two cells (t=4 → t=12) where t=4 sits ON THE
PRE-TREE FLOOR, so it measures the floor's own slope, not a group learn.
Threads {1,2,3,4,6,8,12} shows what is actually happening: **the pre-tree
phase and the per-group tree learns are consecutive, and the peak is their
max.** photo 12 MP measures 48.0 B/px marginal at t=2 AND t=12 at both
efforts — twelve group-learn sets cost literally nothing there — while photo
1024² (16 groups) climbs 69 → 443 B/px over the same range. Adding the two
double-counts exactly where the floor wins.

**A second, unreported bug fell out: the additive model UNDER-predicted 12 of
the 192 cells**, worst photo 256² e9 t1 at **0.54×** (TYP 37.0 MB for a
measured 68.6 MB peak). All twelve are 1–9-group images. The old grid could
not see them because it had no cell between 64² and 1024²; under-prediction is
the unsafe direction (admission sizes a cap from TYP).

**The monotonicity conflict dissolved — no contract change was needed.** A
`max()` is only non-decreasing, but the plateau is not actually flat: it rises
**+7.3 KiB per worker**, identically on all four cells that exhibit it,
independent of size/content/effort. Carrying that measured slope as
`SECTIONED_POOL_BYTES_PER_THREAD` keeps the model strictly monotone without
inventing memory, so `heuristics::tests::sectioned_estimate_shape` and all
three `api_tests::encode_preflight_sectioned` walk-down tests pass unchanged.
The shape asserts that described the OLD algebra were replaced with ones that
describe the new (crossover behaviour, the in-flight clamp, per-channel alpha);
no bar was weakened, and the 2.5× tightness bar is now met with room.

Result over the grid: under-predictions **12 → 0**; ≥ 2 MP TYP/measured max
**2.77× → 2.28×**, mean **1.74 → 1.46**; < 2 MP max 19.63× → 8.58×. Residual
error is one-sided (over-prediction only). The loosest ≥ 2 MP cell is still
imac_dark e9 t12 at 2.28× and that is inherent: its palette groups need
~20 MiB/worker where photo needs 33, and the term is content-blind, so it must
cover photo.

**#99 item 2 needed nothing here** — the `RCT_TRIAL_WAVE` streaming fold at
`effective_threads() == 1` had already landed (`88878085`) before this work
started; re-verified in source. The wave's 4 i32 planes/channel are exactly
the 16.0 B/px/channel the t ≥ 2 floor measures (48.0 rgb, 64.0 rgba), which is
where `SECTIONED_WAVE_BPP_PER_CHANNEL` comes from.

**Two calibration facts worth not rediscovering.** (1) Tree-learn-bound cells
vary up to **1.16× run to run** with worker scheduling (reddit 1313×4096 e9
t12: 330729 / 345335 / 384245 KiB in three consecutive runs); floor-bound
cells are reproducible to ~100 KiB. Calibrate on the max over repeats — one
sample under-states the requirement. (2) The estimate assumes the default
256-pixel `modular_group_size_shift`; the knob has no public setter and
neither this model nor its predecessor takes it as an input.

### Cross-cutting facts worth not rediscovering

- **An exported source closure must not share a Cargo target dir with
  another tree** (measured 2026-10-21). Cargo hashes path packages relative to
  their workspace root, and `git archive` stamps sources with the commit time,
  so building a `scripts/prepare_clean_source.py` export (or any archived tree)
  into a target dir that already holds another tree's artifacts can skip the
  rebuild entirely: workspace clippy on a second PR tree "finished" in 0.28 s,
  replaying the first tree's results. The justfile recipes that take
  `manifest=` default to the shared `target/`. Give each export its own
  `CARGO_TARGET_DIR`, or touch its sources before each build; the exporter now
  stamps the sources it extracts, which covers only the first build.
- **`cargo fmt --all` reaches into sibling path-dep repos** and will silently
  reformat them (confirmed live on 2026-08-29: it edited `../zenav1-aom`).
  Always scope: `cargo fmt -p <pkg>`.
- **CI cancellation is high in this workspace** (measured 2026-08-30: 44 % of
  the last 25 CI runs on this repo's main, and 72–80 % in zenmetrics/zensim/
  zenanalyze/zenpipe). A run that ends `cancelled` is an ABSENCE of a verdict,
  not a weak pass — and a real failure can hide among the cancellations because
  a red Lint job fail-fasts the matrix. Always check the job-level tally, and
  re-run if your commit's own run was superseded.
- **`butteraugli 0.9.4` DOES gate this crate.** A 2026-08-29 claim that 0.9.3
  suffices was measured false: `ButteraugliReference::estimated_reference_bytes`
  was introduced after `v0.9.3` and is referenced from
  `tests/it/alloc_budget.rs`. A lib-only compile succeeds against 0.9.3 and
  looks like proof — it is not.
- **RESOLVED: expert examples' private `effort` imports.** No example now
  imports `jxl_encoder::effort::`; they use the existing root exports.
  Both Clippy-platform jobs explicitly run `cargo check --locked -p
  jxl-encoder --features "__expert,parallel,butteraugli-loop,ssim2-loop"
  --examples`. The ARM step passes on the repaired November 5 closure
  (`5587755f`, CI run 42088161188); current-head expert tests also pass
  (`05d71691`, run 42089536509). These are compile/test verdicts, not a
  claim that every optional example passes strict Clippy. The historical
  19-example E0603 failure must not be reported as an active blocker.
- **`fast-ssim2` stays pinned at 0.7.1 — 0.8.2 MOVES EVERY SCORE** (measured
  2026-08-31, `benchmarks/ssim2_071_vs_082_2026-08-31.{tsv,meta}`, harness
  `scripts/ssim2_version_equivalence/`). The pin is at `jxl-encoder/Cargo.toml`
  :65 (dep) and :415 (dev-dep); local and crates.io are both 0.8.2, and this
  repo's lock carries BOTH — `jxl-encoder` on 0.7.1 and the workspace member
  `zenjxl-tuning-runner` on 0.8.2. **0 of 84 comparable cells are
  bit-identical**; max absolute delta **0.416 points on the 0-100 scale**
  (gb82 graph 796×481), max relative 5.2e-3, plus 12 sub-8px cells where 0.7.1
  returns `InvalidImageSize` and 0.8.2 returns a score. `fast-ssim2` feeds
  `ssim2-loop`, which drives encode decisions, so **bumping moves bytes and
  re-bakes hash locks** — same class as the `dssim-core` 3.5.1 change. It is an
  owner decision, not a routine bump. Two traps if you re-open this: (a) the
  fast-ssim2 CHANGELOG claims "bit-identical" for both score-affecting 0.8.x
  changes, and both claims are about an INDIVIDUAL internal change, not the
  composite delta; (b) the 0.8.2 blur vectorisation explicitly does **not**
  affect x86 — it changes the ARM path, so this aarch64 measurement need not
  reproduce on an x86 box. Re-measure per platform. Consequence of staying
  pinned: `CompareContext` / `compare_with` (the zero-alloc warm-reference
  entry point) landed in 0.8.1 and is therefore unreachable from this crate.
- **Published `jxl-encoder 0.3.1` does not build today** under fresh
  resolution (`magetypes 0.9.28` breaks published `jxl-encoder-simd 0.3.0`);
  workaround `cargo update -p magetypes --precise 0.9.23`. The 0.4.0 release
  fixes it. Path-dep local builds never exercise what a registry consumer gets.

## Existing smart efforts and archive policy (2026-09-08)

Owner direction: preserve all work remotely, including rejected approaches
and abandoned experiments under clearly labeled branches. This is an explicit
exception to the main-only workflow for archival purposes. `abandoned/` requires
a documented reason to stop, never merely "recovered" or "not tested". Use
`experiment/` for active evaluation and `superseded/` when replacement is proven.
Posts to imazen
issues are authorized; mention nobody except lilith and do not link to issues
or PRs outside imazen.

Before proposing fractional efforts, read [docs/SMART_EFFORT_AUDIT.md](docs/SMART_EFFORT_AUDIT.md).
Intermediate behavior already exists through strategy bundles, the separate
Experimental mode, per-image feature promotion, adaptive loop budgets, and
lossless e7-lite sampling. Four nonempty dev-only encoder commits were archived;
the original #45 design was recovered from dev's memory directory. The four
commit dispositions are recorded in the audit: dedup and dependency workarounds
are superseded; useful butteraugli timing was adopted into `profile-phases`
(`butteraugli/set_reference`, `butteraugli/compare_into`). Literal
fractional effort remains absent from the current u8 API/CLI. Do not confuse
that missing spelling with missing dispatch machinery.

## Performance work — start at docs/PERFORMANCE.md

[docs/PERFORMANCE.md](docs/PERFORMANCE.md) is the handoff for encoder wall-time
work: where we stand against cjxl v0.12 per effort/size/threads, what landed,
what was tried and rejected (with records), a ranked target list, the A/B
protocol that survived, and ten measurement traps that each produced a confident
wrong number on 2026-09-10. Read its **Traps** section before measuring anything.
`scripts/make_ladder_crops.sh` regenerates the exact benchmark inputs.

## Current Status

The VarDCT encoder implements every algorithmic component libjxl evaluates
through effort 9 (19/27 AC strategies — the remaining 8 are never selected by
libjxl either), full parametric quantization weights, the complete adaptive
quantization pipeline, the butteraugli quantization loop at e8+, and the
modular (lossless) path beats cjxl e7 on CLIC photos. JPEG-in-JXL transcode
sits at +0.115 % vs cjxl e7 with 200/200 byte-exact reconstruction.

Expert knobs measured ALWAYS-WORSE are tabled in
[docs/EXPERT_KNOBS_MEASURED_WORSE.md](docs/EXPERT_KNOBS_MEASURED_WORSE.md)
(same verdicts carried as **MEASURED** warnings on the field rustdocs).

Where we intentionally diverge from libjxl, the row lives in
[docs/LIBJXL_DIVERGENCES.md](docs/LIBJXL_DIVERGENCES.md) (single source of
truth, drift-tested in CI). Measure current RD with `just quality-compare`
(in-process Rust butteraugli + SSIM2, metadata-immune); never trust dated
tables — re-measure. Historical status snapshots (Feb 2026 quality-gap
tables, the libjxl-tiny upgrade roadmap) are archived in
[docs/CODE-HISTORY.md](docs/CODE-HISTORY.md).

The Feb-2026 deep-status snapshots that used to follow here ("Remaining
Gaps vs Full libjxl" strategy/calibration/entropy tables + the "What Works"
checklist) were archived to [docs/CODE-HISTORY.md](docs/CODE-HISTORY.md)
("Archived from CLAUDE.md 2026-07-19" section) — re-measure, don't trust them.

## Resolved Bugs

### 2026-12-02: Unwinding during worker scratch and diagnostic updates

Region release checks its index before updating the bitmap and uses a
saturating count, so either both updates complete or the previous state
survives. Worker scratch is checked out before allocation and computation
and returns to its pool after the worker completes.

The AQBA merge takes ownership of the aggregate and publishes it only when
all counters have been updated. Buffered TSV dumps likewise detach their
writer during a record or batch and recreate both file and header after an
unwind. A failed binary QAC append explicitly invalidates later appends
because a partial record makes the rest of the stream unreadable. The
serializing mutex protects that validity flag.

The diagnostic feature also needs its conversion-and-setup timer in
`encode_lossy`. The live base referenced the conversion timer scoped to
`prepare_lossy_pixels`, so the diagnostic feature did not compile.

Local validation passed the 1,764 enabled library tests and a full retry of
the 533 enabled integration tests. The 75 selected parallel hash-lock,
decoder-oracle and sectioned-tree cases and five strict byte-lock tests
passed their existing assertions. The diagnostic configuration passed all
12 focused library tests, including both unwind regressions.


### RESOLVED 2026-11-25: live native tests retained v0.12 oracle banners

CI run 45544042836 stopped at stale v0.12 banner assertions in three
rate-control checks and five modular reconstruction checks after installing
the v0.13.0 original-profile and CMYK raw-frame oracles. These assertions
run before pixel comparisons. The Rust library tests now derive the exact
native banner from the same release pin as the CLI resolvers.

On i270, the CI selections pass all 19 rate-control and 15 modular and
reconstruction tests. A v0.12 original-profile binary still fails the
version check. The sample checks, tolerances and ignore annotations are
unchanged. The local wrapper completed in 317 seconds at 2.84 GiB peak RSS.

### RESOLVED 2026-11-22: deprecation errors with magetypes 0.9.32

The pinned dependency made the generic SIMD `mul_add` spelling deprecated.
It delegates to `mul_add_relaxed`, which keeps the backend's rounding rule.
The encoder SIMD sites reported by Linux x64 and ARM Clippy now use that
spelling. Scalar `f32::mul_add` is a different operation and keeps its
existing spelling. Strict release workspace Clippy on i270, strict ARM64
cross-Clippy for the SIMD crate, 69 encoder byte locks and five strict
libjxl byte locks pass with the same dependency lock and expectations.
The paired byte-lock and cross-Clippy wrapper used 1.11 GiB peak RSS.

### RESOLVED 2026-11-17: extra-channel metadata bounds and atomic admission

Shared validation now refuses shift 4, CFA 275, oversized names and invalid
spot fields before header writes. Public requests and direct/prepared/
prequantized extras validate before image/coefficient work. Actual before
regressions, unmodified v0.12 field bytes, both-decoder default/minimal/stride
controls, fault replays, unchanged broad baselines, strict lint and explicit
region gaps are recorded in [EXTRA_METADATA_CONTRACT.md](docs/EXTRA_METADATA_CONTRACT.md).
Black/CMYK profile requirements and missing animation Black remain separate.


### RESOLVED 2026-11-04: strict faster-decoding DC quantizer selection

`9a0f6931` extends the existing `dc_encode_libjxl_parity` permission to
Gradient-relative nonlinear DC quantization when faster decoding is selected,
matching libjxl v0.12 `AddVarDCTDC`. Normal policies retain Weighted-relative
quantization. All four still/precomputed/animation/Butteraugli reconstruction
sites share the selection. Six frozen vector families come from the unmodified
reference `QuantizeGradient` object; offset regions and predictor separation
are checked. This is not full encoder/CFL byte parity or a #138 quality fix.

Library, unchanged normal/strict byte locks, divergence, animation, optional
metric/minimal Clippy and tool checks pass. All ten default replay streams are
byte-identical to baseline; all ten explicit parity-loop streams retain the
oracle control hashes. The enclosing command subsequently fails on the
separate subsampled metadata probes above (rc1 overall); do not label that
whole run green. Log: `~/tmp/jxl138-gradient-strict.log` (317 seconds;
build/test peak RSS 2.91 GiB, minimum available 17,094 MiB).
The broader default experiment is preserved on `experiment/issue138-gradient-dc`.


### RESOLVED 2026-11-04: HDR regression assumed HOME on Windows

The new PQ intensity test unwrapped an unset `HOME` in both Windows CI jobs.
It now uses the existing portable output-directory helper with a fresh run
subdirectory. The full 80-case test passes with `HOME` removed, and strict
focused Clippy passes; pixel expectations and the production fix are unchanged.
Log: `~/tmp/jxl-hdr-nohome-check.log` (rc0, 8 seconds; build/test peak RSS
0.77 GiB, minimum available 19,592 MiB). Both Windows x64 and ARM64 CI test jobs pass at `49365f4f` (run
42092183445); the local HOME-removed control remains the direct portability
regression.


### RESOLVED 2026-11-04: explicit PQ display intensity changed source brightness

PQ ingest returns absolute light normalized to 10,000 nits, while XYB input
is normalized to the selected display intensity. Request/metadata overrides
previously changed only the forward XYB scale and header: PQ 0.4 decoded as
0.14059912 with a 255-nit target in the new regression. Shared lossy pixel
preparation now applies `10000 / intensity_target`, matching libjxl v0.12
`TF_PQ::DisplayFromEncoded`. The default 10,000-nit path skips the multiplication;
plain linear floats and lossless samples keep their existing units.

`tests/hdr_intensity.rs` checks 80 RGB8/RGB16/PQ-f32 cases at 32x17 and 259x17,
255/1000/4000/10000 nits, metadata/request precedence, still and two-frame
integer animation. jxl-rs and djxl v0.12 check every sample of the first
displayed frame; 48 still cases also require exact streaming byte equality.
That matrix did not exercise float animation. Current lossy animation accepts
float layouts; the issue-144 typed animation controls verify progressive
coefficient preservation, with alpha precision tracked separately below. This is
separate from #138's ten default-intensity PQ quality failures.
The 34 existing HDR integration checks, 1,664 library tests, unchanged normal/strict
byte locks, divergence checks, metric-domain and animation contracts also pass,
as does focused strict Clippy. The existing ignores and expected bytes remain
unchanged. Combined before/after log: `~/tmp/jxl-pq-intensity-before.log`
(rc0, 205 seconds; build/test peak RSS 2.78 GiB, minimum available 22,494 MiB).


### RESOLVED 2026-10-26: lossy premultiplied alpha stored straight colour under the associated flag

[PROVEN] With `with_premultiplied_alpha(true)` (and the animation flag) the
lossy path divided linear RGB by the 8-bit alpha copy before coding, then
set `alpha_associated=true`. libjxl never unpremultiplies (`enc_frame.cc`
only skips SimplifyInvisible for associated alpha, line 1618; the cited
"pre-pass at enc_frame.cc:1588-1597" does not exist) and decoders return
associated samples as coded, so djxl/jxl-rs returned straight colour
labelled premultiplied: a 16-bit half-transparent pixel (premultiplied
20000/10000/5000) decoded as 27938/14565/7609, a nearly transparent one at
full brightness. Found while fixing the 8-bit-alpha divisor listed open on
2026-10-25. Fix: samples coded as given (one-shot, streaming, animation);
`unpremultiply_alpha_inplace` deleted. Pinned by
`lossy_alpha_precision::premultiplied_alpha_decodes_premultiplied` (Rgba8 and
Rgba16, 64x32 and 300x260, djxl PAM and jxl-rs: mean error 0.002-0.006 vs
0.05 on the old code). `animation::test_animation_lossy_premultiplied_alpha_matches_straight`
asserted the old behaviour (premultiplied decode equal to the straight
encode's); it is now `..._decodes_premultiplied` and holds the premultiplied
decode to the source's premultiplied samples within 1.5x the straight
encode's own error (old code: mean 0.085 vs 0.0043). Docs on
`with_premultiplied_alpha`, `with_premultiplied_alpha_mode`,
`AnimationParams::premultiplied_alpha` and `PremultipliedAlphaMode` said lossy
returned `InvalidInput` or unpremultiplied; corrected.

### RESOLVED 2026-10-26: effort 1-2 spent ~820 bytes of static tables on small images

[MEASURED] Zen strategies at effort 1-2 write with static prefix tables
(`optimize_codes = effort >= 3`), which cost ~820 B and ~0.5 ms of setup per
file: a 1x1 pixel was 875 B (63 B under `EncoderStrategy::Libjxl`, 54 B with
dynamic codes), and below 128x128 the static path was also no faster.
Images at or below `vardct::encoder::DYNAMIC_CODES_MAX_PIXELS` (128x128) now
build dynamic codes: 3-15x smaller at 32x32-64x64, 28-83 % at 128x128, at
most 0.73 ms slower (screenshot crops), faster on photo crops. Above it the
static path stays: at 512x512-2048x2048 photo crops it saves 7-45 % encode
time for 15-27 % more bytes, and a dynamic e1 there costs as much time as e3
while e3 is smaller, so e1/e2 only make sense with static codes at those
sizes. Pinned by `low_effort_static_codes::small_images_at_low_effort_skip_static_tables`
(875 vs 63 B on the old code). No hash lock moved.

### RESOLVED 2026-10-26: LF frame DC coded far coarser than libjxl on small images

[PROVEN] `with_lf_frame` / `with_progressive_dc` single-group DC frames
used the main distance (libjxl: `max(0.05, d) * 0.02`, enc_cache.cc:137),
compensated by tagging the DC channels `hshift = vshift = 3` (shift index
+6, 64x finer quantizers: effectively lossless, 1.8x cjxl's LF bytes at
512x512 once the distance was corrected), and `default_squeeze_params`
skipped libjxl's 4:2:0 chroma squeeze on DC images of 8x8 blocks or less,
leaving chroma one qtable row coarser. Up to 37x cjxl's error on 1x1 crops.
Fix: libjxl's DC distance, no shift hint, `squeeze::lossy_default_squeeze_params`
(libjxl's parameters; steps on a chroma dimension of 1 are left out and their
shift credited to the chroma quantizers, since our channels cannot be
zero-sized; the lossless squeeze option keeps the old function), and the
LF decode-back now reconstructs through `modular::encode::lossy_modular_reconstruction`
(it assumed a lossless stream). Results vs cjxl `--progressive_dc=1`: 512x512
e7 bytes -1 to -5 % at error within 2 %; 225 CID22 crops 1x1-64x48 over
1.25x cjxl + 0.5 levels in 2 cells (85 before). Pinned by
`aux_frames::lf_frame_error_tracks_cjxl_on_small_photos` (88 of 120 cells
over on the old code, 2 now). Above 2048 px the LF frame was coded
losslessly at full precision (1.25-1.71x cjxl's LF bytes on 2479-4000 px
photos) with LZ77 forced off; it now goes through `modular::lossy_multi_group`
(same lossy quantization, sections by the spec rule, one multiplier box per
local channel and stream) with LZ77 by libjxl's DC-tier table: files within
1 % of cjxl on those photos, within 4 % on a mirror-tiled 2400x2100 photo at
e3-e9. Pinned by `aux_frames::lf_frame_above_2048_px_tracks_cjxl` (1.29x on
the old code). One hash lock moved: `lossy_mg_rgb_2049x300_photoish_progressive_dc1_e5`
113,517 -> 109,263 B.

### RESOLVED 2026-10-26: lossless float text screenshots decoded to NaN (patches)

[PROVEN] The one-shot lossless patch gate (`api.rs`, before
`find_and_build_lossless`) admitted float layouts: `is_16bit()` is false for
f16/f32, so detection read each sample's bytes as separate 8-bit channels
(6 for RGB f16, 12 for f32), and `subtract_patches_modular` subtracted the
reference in the integer bit-pattern domain while decoders add patches back
to float samples. A text screenshot as linear f16 came back with NaN and
values up to 5860 in djxl, jxl-rs and zenjxl-decoder (sweep seed 9 cell
4098, reported as "sectioned + optimal LZ77", but those options were inert:
any effort >= 5, where lossless patches turn on, failed). The streaming
path's `bit_depth <= 8` gate already excluded floats. Fix: float layouts
skip patch detection. Pinned by
`lossless_float::float_text_screenshot_round_trips_bit_exactly` (gb82
terminal.png crops 300x279 and 520x600 at origin 333,135, f16 and f32,
bit-exact through jxl-rs and djxl; fails on the old code with 20,997 wrong
samples).

### RESOLVED 2026-10-25: f16 subnormals read 8192x too large

[PROVEN] `f16::f16_bits_to_f32` normalized subnormals with the exponent
counter starting at -1 instead of -14, so every half below 2^-14 came back
2^13 times too large. Lossy `RgbLinearF16`/`RgbaLinearF16`/`Gray*F16` input
with dark linear content encoded as mid-grey (CI sweep seed 2964 cells 931,
10244: near-black 64x48 crops decoded with mean error 0.24 in all three
decoders). Lossless f16 stores bit patterns and was unaffected; 0.3.x has no
f16 layouts. Fix: libjxl's formula, `(1/16384) * (m/1024)`. Pinned by
`f16::subnormal_tests` (all 65,536 patterns vs an arithmetic reference) and
`lossy_f16::lossy_f16_dark_values_decode_close_to_source` (both fail on the
old code). Header F16 fields round-tripped through this function were only
affected if subnormal.

### RESOLVED 2026-10-25: SimplifyInvisible rewrote nearly transparent 16-bit/float pixels

[PROVEN] SimplifyInvisible (libjxl: alpha exactly 0) read the u8 alpha
copy; for 16-bit and float layouts alpha below 1/510 rounds to 0 there, so
visible (if faint) colour was smeared from neighbours (sweep: 1x1 Rgba16
mean error 1.0; test: red under alpha 100/65535 came back blue). Fix:
`ingest::exact_alpha_visibility` builds the mask from the exact samples
(u16, f32, f16 incl. -0). (The related 8-bit-alpha unpremultiply is gone:
see the 2026-10-26 premultiplied-alpha entry.) Pinned by `lossy_alpha_precision::nearly_transparent_16bit_colour_is_kept`
(fails on the old code with mean error 0.666).

### RESOLVED 2026-10-25: low-effort lossy failed on symbols past the static alphabet

[PROVEN] Effort <= 2 (and the W44-87 single-pass gate) writes with the
static DC/AC prefix codes, `ALPHABET_SIZE = 64` symbols under the default
integer coding. Bright PQ content at d0.1 quantizes past that (DC of the
windows.png title bar), and the writer refused the encode ("token symbol 64
exceeds the prefix-code alphabet"). Fix: `static_codes_cover_values` bounds
the largest packed AC (`2*max|c|`) and DC residual (`4*max|dc|+1`) symbol
via `encode::default_symbol_for` and makes such frames unrepresentable for
single pass, so they take two-pass. The scan runs only when single pass is
possible. Pinned by `low_effort_static_codes` (windows.png crops at
(120,120) and (60,120), RgbPqF32 d0.1 e1/e2, decoded by jxl-rs and djxl;
fails on the old code).

### RESOLVED 2026-10-25: learned MA trees exceeded the Level 5 depth limit

[PROVEN] Level 5 allows MA trees at most 64 deep (root = 0; enforced by
jxl-rs 0.8 `frame/modular/tree.rs`, "modular tree depth"). Neither our
learner nor libjxl's `ComputeBestTree` bounds depth; the sweep produced
depth-65 trees on lossless e8 images with an axis past 2048 px (jxl-rs:
`LevelLimitExceeded { val: 65, max: 64 }`; djxl does not check). Fix:
`tree::cap_tree_depth(MAX_TREE_DEPTH = 64)` runs before context assignment
at every learned-tree assembly (`tree_learn.rs` x2, `ma_libjxl.rs`); a split
at depth 64 becomes a leaf with its leftmost descendant leaf's predictor,
offset and multiplier. Trees within the limit are untouched (all locks
byte-identical). Pinned by `tree::depth_cap_tests` (70-deep synthetic tree)
and verified by replaying the three sweep cells (seed 2: 68815, 89101,
90596) through jxl-rs 0.8. Follow-up 2026-10-27: sectioned per-group learns
go through the capped `build_tree_from_prequantized`, and VarDCT learned DC
trees stop at depth 8, so neither needed a cap. Two real defects did: (1)
the multiplier tree (lossy modular, LF frames) peels one quantizer box per
level like libjxl, reaching depth 72/136 on 131072/262144-px-wide multi-group
LF frames, where the cap cut inside the forced splits and merged boxes with
different quantizers; past 64 levels the forced splits are now balanced
(`quantize::forced_split`, LIBJXL_DIVERGENCES row), pinned by
`tree_learn::multiplier_tree_depth_tests`. (2) lossless gathering indexed
past its 32-entry reference-property array with more than 9 same-size
channels (release panic, 70 extra channels); references are now limited to
`tree_learn::MAX_REF_CHANNELS = 8`, pinned by `many_extra_channels`.
`write_tree` and the VarDCT context-tree writers now refuse any tree deeper
than 64 (`tree::check_tree_depth`). The lossy extra-channel split chain is
N-1 deep and exempt: past 64 needs more than 4 extra channels, which makes
the file Level 10 (limit 2048). Trap: jxl-rs 0.8's default decoder profile is
Main5, so it rejects any file with more than 4 extra channels ("extra
channels ... max 4") even when `jxll = 10` is declared; set
`max_profile_level = Main10` to test those.

### RESOLVED 2026-10-25: squeeze overflowed on f32 / wide-integer samples

[PROVEN] `modular/squeeze.rs` forward squeeze computes `average`, `a - b`
and `smooth_tendency` (`4*b - 3*n - a + 6`) in i32; f32 bit patterns
(~1e9 for values near 1.0) wrap in release builds, while decoders invert in
i64 (libjxl `pixel_type_w`, jxl-rs). Lossless float + squeeze therefore came
back wrong in djxl, jxl-rs and zenjxl alike (0.0 -> 9.3e-36). libjxl's
forward squeeze has the same i32 average/difference (enc_squeeze.cc) but its
lossless float path never enables squeeze by default. Fix: `squeeze_fits`
gates `use_squeeze` at both lossless config sites; with all samples within
+/-2^27 every intermediate provably fits i32 (later squeeze steps reuse only
averages). Animation inputs are 8/16-bit and need no gate. Pinned by
`lossless_float::f32_with_squeeze_round_trips_bit_exactly` (64x32 and
300x260, e4/e7, bit-exact via jxl-rs, accepted by djxl; fails on the old
code).

### RESOLVED 2026-10-25: LF frame + resampling wrote undecodable files

[PROVEN] The spec derives an LF frame's size from the image size
(`DivCeil(xsize, 1 << 3*dc_level)`, frame_header.h ToFrameDimensions), which
cannot match the DC grid of a resampled main frame. libjxl refuses DC frames
with resampling ("Resampling not supported with DC frames", enc_frame.cc)
and zeroes `progressive_dc` whenever `resampling > 1`. We emitted the LF
frame anyway: djxl, jxl-rs and zenjxl-decoder all failed (SectionTooShort)
on ~75% of lf_frame/progressive_dc + resampling encodes, and on ~90% of
LF-frame encodes at d >= 10 under `EncoderStrategy::Libjxl` (auto-resampling;
the sweep first looked like a separate Libjxl bug). Fix:
`use_lf_frame = cfg.lf_frame && effective_resampling == 1`. Pinned by
`aux_frames::lf_frame_with_resampling_decodes` (factors 2/4/8 x pdc 0/1/2 x
RGB/RGBA x 64x32/300x260 through jxl-rs and djxl; fails on the old code).

### RESOLVED 2026-10-25: lossy 16-bit alpha quantized to 8 bits

[PROVEN] `encode_lossy` extracted alpha for `Rgba16`/`GrayAlpha16` through
`extract_alpha_u16`, which scales to u8, and coded the extra channel from
that copy (header bit depth 8). Alpha is lossless in lossy mode by default,
so the low 8 bits were lost (all three decoders agree: 65534 -> 65535,
3 -> 0). Now `extract_alpha_u16_raw` keeps the samples and
`ExtraChannel::from_alpha_u16` codes them at the input precision
(`with_bits_per_sample`, default 16) when the frame is not resampled. The u8
copy still feeds SimplifyInvisible and resampling. Float layouts followed
on 2026-10-26: f16 alpha as half-float bit patterns, f32 alpha in [0, 1] as
binary32 (both exact; `ExtraChannelBuf::F32`), 16-bit integers for lossy
alpha or out-of-range f32 (`lossy_alpha_precision::lossy_float_alpha_*`).
Pinned by
`lossy_alpha_precision::lossy_16bit_alpha_keeps_all_bits` (Rgba16 and
GrayAlpha16, 64x32 and 300x260, e3/e7, exact 16-bit alpha in jxl-rs and
djxl; fails on the old code).

### RESOLVED 2026-10-25: lossy effort 1-2 dropped alpha

[PROVEN] `optimize_codes` is off at effort <= 2, and the single-pass static
entropy path it selects writes the file header with no extra channels
(`vardct/encoder.rs`, "doesn't carry any extras"). The W44-87 safety
predicate that guards the *optional* switch to single pass already listed
everything single pass cannot represent; it was simply not applied when
single pass was the default. Every lossy RGBA / gray+alpha encode at e1/e2
lost its alpha (djxl depth 3 for Rgba8). Present in 0.3.x (verified on
0.3.3). Fix: `single_pass_representable` gates both cases; unrepresentable
frames take two-pass. Pinned by `aux_frames::lossy_low_effort_keeps_alpha`
(64x32 and 300x260, e1/e2, exact alpha in jxl-rs and djxl; fails on the old
code). Found by the conformance sweep (`tools/conformance-sweep`).

### RESOLVED 2026-10-25: repetitive ICC profiles over-compressed past the decoders' ratio bound (#128, part)

[PROVEN] libjxl `ICCReader::Process` (icc_codec.cc ~396-403) fails with
"Corrupted stream" when, at a multiple of 65536 decoded symbols `i`, the bits
consumed since the encoded-size field give `i > bytes * 256`. LZ77 shrinks a
profile with a long zero or repeated private-tag payload far past that
(a 1 MB repeat → ~1.7 KB). cjxl v0.12's own output for such profiles fails
djxl the same way. `write_icc` now simulates every checkpoint against the
actual coded bits (`icc_prefixes_within_decoder_ratio`, lower bound = headers
+ tokens ending at or before `i`) and falls back to no LZ77, then to a code
with two phantom symbols per context (≥ 1 bit/symbol, ≤ 8:1). Profiles whose
predicted stream is ≤ 65536 bytes never reach a checkpoint and stay
byte-identical. Pinned by `tests/it/icc_ratio.rs` (zero/repeat payloads,
300 KB and 1 MB, lossless and lossy; jxl-rs and djxl return the ICC byte for
byte; fails at 300 KB with the guard disabled) and two `icc::tests` unit tests
(per-prefix, not total; the one-bit floor). jxl-rs 0.4 has no such check but
caps the encoded ICC at 1 MiB. The ratio case is defensive: no real profile
examined (138, below) comes near 256:1.

### RESOLVED 2026-10-25: `mAB `/`mBA ` curve headers dropped by the ICC predictor (#128, the reported failure)

[PROVEN] `predict_icc` ported libjxl's `PredictICC` loop with `last1`
immutable; libjxl sets `last1 = pos` after skipping the 12-byte `curv`/`vcgt`
header inside an `mAB `/`mBA ` tag, so that header is emitted as an Insert
before the Predict command. Ours dropped it, and the decoder rebuilt a profile
12 bytes short per curve: djxl "Invalid result size" (icc_codec.cc:334),
jxl-rs `InvalidIccStream`. Measured on 138 real profiles (Ubuntu
`icc-profiles` 2.5 + `icc-profiles-free`, plus W3C png-hdr-pq
`ITUR_2100_PQ_FULL.ICC`): 15 broken before, among them the PQ profile,
`Probev1_ICCv4.icc`, `sRGB_ICC_v4_Appearance.icc`, both RIMM-RGB v4 profiles
and every CGATS21/CRPC press profile. After the fix all 138 predicted streams
are byte-identical to libjxl v0.12 `PredictICC`, libjxl `UnpredictICC`
rebuilds every profile exactly, and djxl decodes all 276 lossless/lossy files.
Method worth reusing: a C++ harness linking libjxl's own
`enc_icc_codec.cc.o`/`icc_codec.cc.o`/`icc_codec_common.cc.o` objects (with
`-Wl,--unresolved-symbols=ignore-all` for the unused bit-I/O symbols) gives
a reference `PredictICC`/`UnpredictICC` in a few lines. Pinned by
`tests/it/icc_mab_curves.rs` (synthetic v4 profile with A2B0 `mAB ` and B2A0
`mBA ` curves of 9/256/4096 samples, single- and multi-group, lossless and
lossy; jxl-rs and djxl return the ICC byte for byte; fails with
`InvalidIccStream` on the old code). jxl-rs still stops on RGB images tagged
with a CMYK/Lab/XYZ profile ("eof hdr"); djxl decodes them. That is a probe
artifact (no black channel), not this bug.

### RESOLVED 2026-10-25: lossless `with_source_gamma` was ignored in the header

[PROVEN] The one-shot and streaming lossless paths computed the gamma
`ColorEncoding` but passed it only to `encode_modular_with_patches`, whose
colour-encoding parameter is unused; the file header stayed sRGB. The #17 fix
(`52976f17`) had wired only explicit `with_color_encoding`. Both paths now
write the gamma (explicit `with_color_encoding` still wins). Pinned by
`api_tests::lossless_source_gamma_reaches_header` (RGB/gray, 16² and 300×260,
streaming == one-shot, jxl-oxide header, jxl-rs decode, exact djxl samples;
fails on the old code with `tf: Srgb`). Also present on 0.3.x.

### RESOLVED 2026-10-24: lossless property buckets wrapped at 256 thresholds (e9)

Bucket indices are `u8` over `0..=thresholds.len()`, and the e9 default of
256 property values let `thresholds_from_sorted_unique` / `lloyd_max_thresholds`
keep 256 thresholds, so a sample above every threshold wrapped to bucket 0.
`MAX_BUCKET_THRESHOLDS = 255` now caps both. All 76 hash/byte-lock and drift
checks were byte-identical, so no locked cell reached 256 thresholds; pinned
by `bucket_index_tests::quantize_prop_column_bucket_index_never_wraps`
(fails on the old code: `v=256: bucket 0`). On the 0.3 line the same wrap made
the learner grow invalid nodes to its cap: a 259x133 RGBA e9 encode took 36 s
(0.41 s fixed). The 0.3.x maintenance line lives on `release/0.3.x`; the
probe that found this and the alpha-frame bugs below is described in its
CHANGELOG.

**Also fixed on main the same day (found by the same probe):** LF / patch
reference frames omitted the image's extra channels (now zero placeholders,
libjxl-style), and every `with_lf_frame` encode up to 128x64 was undecodable
because a one-context entropy code wrote a context map decoders never read
(regression from `0784632b`'s single-leaf AC-metadata tree, bisected). Pinned
by `tests/it/aux_frames.rs`. Trap for future tests: crates.io jxl-oxide 0.12
(used by 0.3.x tests) mis-reads some multi-group modular frames that jxl-rs
and djxl accept; use jxl-rs + djxl v0.12 as the oracles.

### RESOLVED 2026-10-22: `with_progressive_dc` wrote an undecodable LF frame above 2048 px

`with_progressive_dc(1|2)` (and `with_lf_frame(true)`) on any image wider
or taller than 2048 px produced a file no decoder reads: jxl-rs
`SectionTooShort`, djxl v0.12 "Failed to decode", jxl-oxide "reference
frame failed to render"; 600x400 and 2048x2048 decoded. Found by a
container-permutation harness. Mechanism [PROVEN]: `encode_lf_frame` tags
its three DC channels `hshift = vshift = 3` as a quantizer-table hint for the
lossy single-group stream. Above 256 blocks on either axis the LF frame
itself spans more than one 256-px group and takes
`encode_lf_frame_multi_group`, whose `extract_region` reads those shifts as
real channel downsampling (`x >> 3`), so each group carried a region 8x too
small on each axis (32x4 for a 256x38 group of the 2049x300 case). The
decoder sees the channels unshifted (nothing in the stream transforms them)
and reads past the section end. Fix: the multi-group branch clears the hint
before splitting; it is lossless and has no quantizer to hint. The
single-group path and every image up to 2048x2048 are untouched (64 of 64
hash-lock cells byte-identical). Pinned by
`progressive_dc_multi_group::progressive_dc_above_one_lf_group_decodes_in_three_decoders`
(mirror-tiled frymire at 2049x300 and 2400x2100, levels 1 and 2, full decode
in jxl-rs, djxl v0.12 and jxl-oxide, mean-abs-error bound against the
no-LF-frame encode; fails on the old code with `SectionTooShort`) and the new
hash-lock cell `lossy_mg_rgb_2049x300_photoish_progressive_dc1_e5`. Measured
mean abs error: progressive 0.01284/0.01054 vs 0.01294/0.01059 without
(2049x300 / 2400x2100). Still open, not changed here: above 2048 px the LF
frame is lossless at full precision while the single-group path is lossy
modular, so the two sizes code DC differently; `with_progressive_dc(2)` still
emits a single LF frame.

### RESOLVED 2026-10-22: Saturation and Absolute rendering intents wrote an undecodable colour header

`ColorEncoding::write` emitted `rendering_intent` as a raw 2-bit field; the
field is an enum and uses the same selector coding as the other enums in
that header (`BitWriter::write_enum_default`, libjxl `visitor->Enum`).
Perceptual (0) and Relative (1) produce identical bits under both codings,
so every shipped default and every hash lock is unchanged. Saturation (2)
and Absolute (3) produced a header jxl-rs rejects (`InvalidEnum(6,
"RenderingIntent")`, measured on the old writer). Found by a
container-permutation harness. It is the only colour-encoding writer in
the crate; the readers in `api/container.rs` already parse it as an enum.
Pinned by `headers::color_encoding::tests::
every_rendering_intent_roundtrips_in_three_decoders`: lossless 64x32 and
multi-group 300x260 frymire crops x all four intents; jxl-rs and jxl-oxide
must report the intent, jxl-rs and djxl v0.12 must reproduce every sample,
jxl-oxide must render. Fails on the old writer at the first Saturation cell.
Note: the lossy VarDCT path still overrides any caller-set intent
(`vardct/bitstream.rs`, `rendering_intent_libjxl_parity`), so only the
lossless/modular path can emit Saturation or Absolute today.

### RESOLVED 2026-10-22: file-format (ISO/IEC 18181-2) audit — the JPEG transcode path hard-coded level 5, and the jbrd writer could emit data no decoder rebuilds

Audit of the container and `jbrd` writers against the Part 2 text (the file
format: boxes, jbrd + Annex A, jhgm, the HEIF annex; Part 1 was not audited).
The private notes live outside this repo (the spec is committee-private;
cite clauses here, never text). Container verdict: signature, ftyp (minor 0),
`jxll` third, `jxlp` 0 then 1|last, box sizes, jxlc-xor-jxlp and the
brob/Exif/xml layouts are all compliant on the pixel paths. Two classes of
defect, both fixed the same day:

1. **`encode_jpeg_transcode` wrote level 5 unconditionally**
   (`jpeg/encode.rs` → `wrap_in_container_jxlp`, no `compute_codestream_level`
   call). A JPEG whose ICC profile exceeds 2^22 bytes (multi-chunk APP2 ICC
   reaches 16 MB), or whose pixel count exceeds 2^28 once a caller lifts
   `Limits::max_pixels`, produced a level-10 codestream labelled level 5. Now
   the level comes from the same header builder the codestream used.
   Pinned by `jbrd_spec_validity::large_icc_profile_declares_level_10`.
2. **jbrd validity (9.12 / Annex A).** `component_q_idx` is a POSITION in the
   quant array, but the writer stored the SOF's DQT identifier (`Tq`) while
   the codestream side looked tables up by identifier — DQT segments out of
   identifier order reconstructed with the wrong tables (libjxl remaps with
   `FixupIndexes`; we now do, in `parse::fixup_quant_indexes`, which also
   refuses an unused first table and a non-trivial unused table, A.6).
   The marker scanner pushed EVERY marker into the array (DNL, SOF3, JPGn…
   have no Annex A instruction; a marker below 0xC0 underflowed the 6-bit
   field) and dropped the bytes between segments (fill bytes, stray data) —
   both are now unrecognized-data segments (0xFF entries), exactly libjxl's
   `FindNextMarker`. Empty DHT segments (`FF C4 00 02`) misaligned the table
   iterator; they are now an all-zero table (A.2). Duplicate Huffman values,
   DC categories > 11, over-allocated code lengths, repeated DRI with a
   different interval, zero quantization factors, duplicate SOF/component ids
   and > 16384 markers are refused with typed errors. ICC chunks are typed
   only when canonically numbered, and an out-of-order or incomplete chunk
   run is refused (libjxl `DetectIccProfile` parity): A.8 regenerates chunk
   numbers 1..n, so nothing else can be exact.
   Every shape is pinned in `tests/it/jbrd_spec_validity.rs`: jxl-rs decodes
   the fixture's pixels and the mutated JPEG is rebuilt byte for byte (the
   control fixture passed before the fix; the mutations did not). **Two of
   the cells need djxl as the oracle because jxl-oxide (imazen fork rev
   08395e6, `jxl-jbr/src/reconstruct.rs`) is wrong there**: it matches DQT
   tables to components by DQT identifier instead of array position (`:638`,
   so a swapped-DQT file rebuilds with the wrong tables) and underflows on an
   all-zero (empty-DHT) table (`:480`). libjxl's `dec_frame.cc` uses the
   position, as the format specifies.

**What the audit found elsewhere (not bugs here):** libjxl v0.12.0 already
writes ED4's ftyp minor-version-1 out-of-order `jxlp` files (`--output_mode
2`), which jxl-rs and jxl-oxide reject (they never read the minor version);
libjxl's `jxli` writer has wrong `T_i`/tick-unit/`F_i` semantics; libjxl's
decoder never parses `jxll`; libjxl refuses a jbrd with four quant tables
(`jpeg_data.cc`) although the field allows 1..4, so a 4-table JPEG transcoded
by us will not reconstruct in djxl (we refuse only non-trivial unused
tables). `GainMapBundle` alternate ICC/flag validation was added on November 4
(9.11), including version-zero enforcement. Caller-constructed profile contents
and nested gain-map image structure still require separate validation; the JPEG
gain-map path sets neither alternate-color field.
`colr`/`hCdR` are not Part 2 boxes (legal as unknown boxes, parsed by no
reader). `with_exif` still documents no payload contract (TIFF-first is
assumed; an "Exif\0\0"-prefixed blob gets a wrong tiff_header_offset).

### RESOLVED 2026-10-18: PR131 fixed-point determinism and saturation

**Status**: [RESOLVED] by `89918522` (fixed-point safety follow-up).

- [PROVEN by source inspection] An unchanged quant field does not imply all
  blocks satisfy the target: Step 8 clamps requests to `qf_higher`.
- [PROVEN by source inspection] `ExternalLoopMetric::compare` is mutable and
  has no determinism contract. Omitting calls can change later output or seeds.
- The follow-up uses a private backend opt-in (CPU Butteraugli only), explicit
  bitwise equality, and a cancellation check at the early exit. The exact late
  adjustment is shared with saturation/minimum-step unit tests. Integration
  tests compare the remaining schedule and delayed/saturated external callbacks.
- [Transition proof and trace semantics](docs/PERCEPTUAL_LOOP_FIXED_POINT.md).
  No public API is added.

Validation: the exact committed 16-sibling source closure and unchanged
`Cargo.lock` pass the full library baseline (including libjxl v0.12 decoder
controls), fixed-point/stateful-callback/cancellation/capture checks, original
hash and Libjxl locks, divergence drift, the external-only minimal feature
closure, and workspace/focused all-target Clippy with `-D warnings`. Existing
ignore annotations and expected bytes are unchanged. On macOS the baseline
requires explicit verified `CJXL_PATH`/`DJXL_PATH`; resolving against live
siblings or inheriting ancestor Cargo patches does not verify the pinned graph.


### RESOLVED 2026-10-18: animation metadata lost native orientation

The new metadata orientation reached still headers but animation headers
retained Identity. The public regression reproduced requested tag 2 returning
tag 1. Both animation writers now receive the same tag without changing their
resource limits or stored pixels (`0ea6ed00`). `just native-orientation-check`
checks all eight tags for still and single-frame animation inputs in both modes.

### RESOLVED 2026-09-24: explicit CLI strategy conflicted with lossless test contract

Historical rejection is superseded by the approved lossless strategy wiring
below: explicit strategy is now consumed, rather than ignored.

`0784632b` removed the clap conflict and documented `--strategy` as ignored
with `--lossless`, while the existing CLI regression required rejection.
The owner chose rejection on September 24. Explicit combinations now fail
before encoding with clap exit code 2; the implicit default still permits
ordinary `--lossless`. The strengthened existing test covers all six strategy
spellings in both argument orders and preserves a pre-existing output file.
All four strategy tests pass. The full locked workspace all-target test run,
workspace all-target Clippy and scoped format check also pass against the
CI-pinned sibling closure. No library encoding policy changed. Before/after
logs: `~/tmp/jxl-backlog/encoder-ci-pins-workspace.log` and
`~/tmp/jxl-backlog/cli-lossless-strategy-fix.log`.

### RESOLVED 2026-09-24: JPEG CfL chose the first tied maximum

[PROVEN] `jpeg_cfl_search` chose the first maximal histogram bucket;
libjxl v0.12 `enc_frame.cc::FindAvgIndexOfSumMaximum` instead rounds the
midpoint of the first and last maximal buckets upward, including disjoint
peaks. This changes the signaled correlation and normal rendered pixels,
although JPEG reconstruction can still be exact because it restores rounded
integer coefficients. The correction retains the original improvement gate.

`jpeg_cfl_reference_pixels_match_at_color_tile_boundaries` fails before the
change on the 259x133 frymire crop, e3, sample 49753 (row 64): 1.0015571 versus
1.0013798. Afterward all four cells (64x32/259x133, e3/e7) match the reference
bitwise through jxl-rs and exactly in djxl PNG output. Both decoders reconstruct
the original JPEG byte-for-byte. `jpeg_cfl_maximum_ties_match_libjxl_midpoint`
covers signed, flat, disjoint and later-higher peaks and the unchanged gate.
This is JPEG-only; there is no new strategy or gate. Reproduce with
`just jpeg-cfl-check <label>`; logs live under `~/tmp/jxl-backlog/jpeg-cfl-*`.

Validation: all 75 normal/strict/drift checks and 1,618 default library tests
pass unchanged (29 existing library ignores). The broad `jpeg_` integration
filter reports 17 passes, one existing ignore and 27 missing-input failures:
legacy tests require `CODEC_CORPUS_DIR` and pre-generated
`~/tmp/jpeg-reencoding/test*.jpg` files that are absent on this Mac. No test
is skipped or relaxed to hide this configuration gap.
The self-contained 53-fixture conformance gate passes (47 exact reconstructions,
six expected clean rejections), as do both real-image RD regressions. Strict
workspace Clippy retains the 40 baseline encoder errors and reports two
pre-existing `chunks_exact_to_as_chunks` SIMD-test errors. The JPEG library/test
lint pass without `-D warnings` reports no diagnostics in the changed CfL code
or new reference test; no lint allowance was added.


### RESOLVED 2026-09-24: JPEG terminal restart markers (#120)

[PROVEN] The encoder scanner discarded terminal RSTn markers after the final
MCU. `entropy_scan_preserves_terminal_restart_markers` fails before `1a40b8f3`
(position 8 instead of 6). A pending restart suffix now remains available to
`marker_order`; actual entropy bytes, including stuffed `FF 00`, discard the
pending suffix so interior restarts remain in the scan.

The matching zenjxl-decoder writer fix `b0fb20db` emits standalone RST0–RST7
from JBRD in their original order, matching libjxl v0.12. Its all-eight-marker
unit regression fails before the fix. The encoder's 32-case regression covers
all eight terminal values on baseline/progressive fixtures with interior
restarts and real 64×32/259×133 crops. Rust and libjxl reconstruct every JPEG
byte; jxl-rs renders unchanged pixels and djxl fully renders every case.

All 21 camera originals named by #120 now reconstruct byte-exact in both
Rust and libjxl, with JXL hashes unchanged from the pre-decoder-fix run. The
74-file gate reports 68 exact reconstructions and six clean unsupported-input
refusals. Input/encoded/reconstruction hashes and retained artifact locations:
`benchmarks/jpeg_restart_{before,after}_2026-09-24.{tsv,meta}`. Fetch the pinned
originals using `scripts/hunt/fetch_imazen26_gate_files.sh` with
`jxl-encoder/tests/fixtures/jpeg_restart_corpus.tsv`; run
`just jpeg-restart-corpus-check <label> <corpus-directory>`.

Dependency trap: the original gate uses published zenjxl-decoder **0.3.10**,
not the local 0.4 sibling: its `0.3.8` requirement excludes that path patch.
The earlier baseline metadata incorrectly named the local revision. The JBRD
oracles now use the existing `zensim-decoder` 0.4 path alias with `jpeg` enabled;
0.3 compatibility tests and the optional rate-control dependency stay unchanged.
CI's sibling pin is `b6948915`. No decoder release is required for validation.
All 63 normal hash locks, five strict byte-lock tests, seven drift checks and
1,618 default library tests pass unchanged. JPEG-library Clippy retains its
40 baseline diagnostics; no lint allowance or expectation changed.


### RESOLVED 2026-09-24: strict AC metadata EPF context order (W45-RECON part 23.1)

[PROVEN] `collect_ac_metadata_tokens_region` numbered the `kACMeta` EPF
classes as `11 + 2*(north>3) + (west>3)`, opposite the serialized tree's
leaf order (both high = 11, neither high = 14). A 259×133 frymire RGB crop
at Libjxl efforts 6 and 7 fails full decoding; jxl-rs, jxl-oxide and djxl
v0.12 reject the e7 stream. The same failure with sparse alpha reproduces
on parent `a07cf1ae`, independently of the pending palette-cost change.
The correction uses `14 - 2*(north>3) - (west>3)` within the existing gate.
`ac_meta_epf_token_contexts_match_serialized_tree` independently walks the
emitted tree table across 256 sharpness patterns, including all four leaves
and row/column edges; it fails on the old mapping at the first zero pixel.
Validation: `just libjxl-acmeta-check fixed` passes the tree test and 28
real-image cells (64×32/259×133, efforts 3–9, Libjxl/Zenjxl), fully rendered
by jxl-rs, djxl v0.12 and jxl-oxide. All 75 byte-lock/drift checks and 1,616
library tests and both real-image RD regressions pass; existing byte
expectations are unchanged. Workspace Clippy remains blocked by 26 existing
library diagnostics plus three existing test diagnostics in
`pixel_loss.rs` and `encode_ans.rs`; none are in the changed code.



See [docs/CODE-HISTORY.md](docs/CODE-HISTORY.md) for full chronological bug narrative.

### RESOLVED 2026-09-24: JPEG transcoding discarded display orientation (#119)

The JPEG path now reads the first classified EXIF APP1's TIFF IFD0 orientation
into the JXL image metadata. Both TIFF byte orders and all eight orientations
are supported; malformed or absent tags retain Identity. The original EXIF
payload remains unchanged for byte-exact JPEG reconstruction. The regression
failed before the fix on orientation 2 (unflipped pixels).
`jpeg_exif_orientation_preserves_display_and_reconstruction` verifies 32
real-image cases (64x32 and multi-group 259x133, both TIFF byte orders, all
eight orientations): full jxl-rs and djxl v0.12 rendering matches an independent
pixel permutation exactly, and zenjxl-decoder reconstructs every original JPEG
byte-for-byte. djxl's 8-bit output dithers at display coordinates; use its
16-bit output for exact orientation permutation checks. Malformed IFD entries
and truncated metadata have a separate unit test. No public API changed.
Validation: 1,646 JPEG-enabled library tests, 75 lock/drift tests and 1,615
ordinary library tests pass. The 53-fixture reconstruction gate still reports
47 exact rebuilds and six clean unsupported refusals. The pre-existing 4:2:0
unit test now reads the committed `base_a_420.jpg` fixture instead of requiring
an absent generated output; all assertions remain. JPEG-feature library Clippy
reports 40 existing diagnostics outside the changed code; its full log is
`~/tmp/jxl-backlog/jpeg-orientation-clippy.log`.

### RESOLVED 2026-09-10: forward XYB emitted DIFFERENT BYTES on a host that cannot summon a vector token

[PROVEN] `jxl-encoder-simd`'s `forward_xyb_impl` was generated from one body for
every tier including `scalar`, and magetypes' scalar backend implements
`mul_add` as `a * b + c` (`simd/impls/scalar.rs`) — **not fused**, while the
AVX2 / AVX-512 / NEON / WASM backends and the hand-written `forward_xyb_scalar`
all use a genuinely fused multiply-add, as libjxl does through Highway. The
generated `_scalar` tier therefore disagreed with every other tier. The opsin
matrix multiply alone was enough; it reproduced on all three `XybCubeRoot`
variants, so the cube root was never involved.

Consequence: `incant!` falls through to `_scalar` when no token can be summoned
— pre-AVX2 x86_64, i686, any architecture magetypes has no backend for — so the
encoder produced different bytes there. `hash_lock_expected.txt` is a SINGLE
committed sidecar, so it could only ever have been correct on the vector hosts.
CI never saw it: every CI runner summons AVX2 or NEON, and the one job that does
reach the scalar tier — `Cross (i686-unknown-linux-gnu)` — runs `--lib` tests
ONLY (`ci.yml`, step "Test lib (cross/QEMU)"), while the hash locks live in
`tests/it`. The new bitwise test is a `--lib` test in `jxl-encoder-simd`, so that
job is now the gate that would have caught it — and it PASSES there with the
fix, verified on CI run 34502381016, which is direct confirmation on the 32-bit
target where the scalar tier is what actually dispatches.

**Why it hid for so long**: the pre-existing parity test
(`linear_rgb_to_xyb_scalar_vs_dispatch_sizes`) allows **16 ULP** — a tolerance
inherited from kernels that genuinely cannot be bit-exact — and the divergence
is ~1 ULP per FMA. A tolerance that is right for one kernel is a blindfold on
another. The new `forward_xyb_dispatch_is_bit_identical_to_scalar` compares
BITWISE across all 25 archmage token permutations and fails on exactly the
all-disabled one. Verified pre-existing: dropped into the parent commit's
`xyb.rs` it fails identically (14 sizes x 3 cube roots).

**Fix**: `-scalar` in the `#[magetypes(...)]` tier list and
`forward_xyb_impl_scalar` hand-written as a delegation to `forward_xyb_scalar`.
There is now exactly one scalar implementation instead of two that happened to
be close. No shipping bytes moved — 63/63 hash locks and 5/5 Libjxl byte locks
byte-identical, because no measured platform ever reached that tier.

**The same test then found a SECOND divergent tier, which is NOT fixable**:
`wasm128`. WASM SIMD has no FMA instruction, so magetypes' wasm128 backend also
implements `mul_add` as multiply-then-add and says so in its own source. Closing
that would mean giving up SIMD on wasm, or making x86/ARM stop fusing and
diverge from libjxl. Recorded as `xyb-001` in
`docs/SIMD_PARITY_KNOWN_DIVERGENCES.md`; the test is `#[ignore]`d on wasm32
only and still gates x86_64 and aarch64, which are the architectures the hash
locks pin. A wasm32 build very likely emits different bytes than a native one —
*likely*, not known, because the WASM CI job also runs `--lib` only.

**THE AUDIT WAS THEN DONE, and it is not one kernel — it is four of five.**
(All four are now fixed.)
Method: drop each kernel's existing parity tolerance to 0 ULP / 0.0 abs and see
which of the 25 archmage token permutations fail. Every failure was the
all-disabled permutation, i.e. the `_scalar` tier, on aarch64:

| kernel | scalar tier vs the others | fixed | how |
|---|---|---|---|
| `forward_xyb_impl` | diverges | yes | `-scalar`, delegate to `forward_xyb_scalar` |
| `inverse_xyb_planar_impl` | diverges, 4 ULP | yes | `-scalar`, delegate to `inverse_xyb_planar_scalar` |
| `gaborish_5x5_impl` | diverges, **49 ULP** | yes | `-scalar`, hand-written (delegation would be WRONG — see below) |
| `entropy_coeffs_impl` | diverges, 1 of 18 cases | yes | `-scalar`, hand-written 8-lane body (see below) |
| `pixel_domain_loss_impl` | clean | n/a | uses no `mul_add` |

`gaborish_5x5_impl_scalar` could not simply delegate to `gaborish_5x5_scalar`,
and the reason generalises: that function accumulates left to right while the
vector body's INTERIOR uses a nested FMA chain, and the two differ by up to
40 ULP. The vector body itself uses the left-to-right form for BORDER pixels, so
a correct scalar tier has to reproduce the vector body's structure — borders
left-to-right, interior nested — and differ only in walking one pixel at a time.
**Before reaching for the delegate pattern on a new kernel, check that the
hand-written scalar reference actually matches the vector body**; for the two
XYB kernels it did, for gaborish it did not.

`entropy_coeffs_impl` was the last one. It accumulates into five `f32x8`
accumulators and `reduce_add()`s at the end, so its scalar tier already had the
right REDUCTION order and differed only by the unfused `mul_add` — which is why
only 1 of 18 cases moved (`ramp(n=64)`, pd=true, 381.90704 vs 381.907). It could
not delegate either: `entropy_coeffs_scalar` accumulates into ONE f32 and is
therefore ~1e-2 from every vector tier by design (its existing test tolerates
exactly that). The hand-written tier instead keeps magetypes' own
`f32x8<ScalarToken>` for everything whose behaviour already agreed — `round`,
`abs`, `sqrt`, `blend`, `simd_ne`, `reduce_add` — and replaces ONLY the two
`mul_add` call sites with a lane-wise fused one. **That is the cheapest correct
shape when the generated tier is right about structure and wrong only about
fusion**, and it is the third distinct shape this fix has taken across four
kernels: delegate (XYB x2), re-derive the vector structure in scalar
(gaborish), keep the vector structure and swap one operation (entropy).
Recorded as `entropy-002` in `docs/SIMD_PARITY_KNOWN_DIVERGENCES.md` — 002
because 001 there is an older, unrelated entropy divergence.

**The general fix is upstream, not here.** All of this is one property of
magetypes' scalar backend — `fn mul_add(a, b, c) { a * b + c }` — and `f32` has
a genuinely fused `mul_add` in both `std` and `libm`. Changing it there would
fix every kernel in this crate at once and any other consumer besides. magetypes
is a sibling repo and is not touched from here; it is the user's call.
All five kernels in this crate are bit-identical across tiers on x86_64 and
aarch64 regardless, each pinned by its own `*_is_bit_identical_*` test.

Full record: `benchmarks/xyb_neon_handwritten_2026-09-10.meta`.

### RESOLVED 2026-08-01: 108 MP encodes kernel-OOM-killed 32 GiB boxes — QUADRATIC per-tile AC-strategy peak + dishonest flat pre-flight

zensysbench fleet (2026-07-31): 108 MP lossy e5/e7 encodes OOM-killed 32 GiB
boxes at ~29.9 GiB RSS **even at threads=1** (and a 40 GiB cgroup at 24
threads in 18 s). Measured root cause (grid
`benchmarks/jxl_encode_mem_threads_2026-08-01.{tsv,meta}` + heaptrack):
`compute_ac_strategy_for_tiles` allocated a FULL-IMAGE `AcStrategyMap`
(n_blocks bytes) per 64×64 tile and `parallel_map` collected all of them
alive until the merge → **n_tiles × n_blocks = px²/262144 bytes** of
transient peak (3.81e-6 B/px², matched the measured size curve to 1 %):
~8.8 of 9.6 GiB at 48 MP, ~44.5 GiB at 108 MP — the true t=1 peak exceeded
44 GiB (cgroup-censored); the fleet kills were box-size censoring, and the
"parallel blowup" was the same peak reached faster, NOT a per-thread term
(RSS is thread-flat at 12–108 MP; the only measured slope is lossy e7's
2.5 MB/thread). Two fixes (byte-identical, hash-locks 53/53 + Libjxl
byte-lock 5/5 + rd-regression green):
1. `AcStrategyMap` backing-store **window** (`new_dct8_tile`): per-tile
   scratch maps are tile-rect-sized (≤ 64 B). Safe because every
   `process_tile` access is tile-bounded and the merge reads only the tile
   rect; `idx()` debug-asserts the window. 108 MP e5 t=1: ≥ 44 GiB → 5.65
   GiB; 48 MP: 9.93 → 2.49 GiB. Do NOT revert to full-image scratch maps.
2. The flat `w×h×40` pre-flight (six copies, effort/path/thread-blind — it
   ADMITTED those encodes) → ONE `encode_preflight` (api.rs) at all five
   entry points: calibrated `heuristics::estimate_encode_threaded`
   admission, budget-driven thread walk-down (fits cap AND MemAvailable
   ×0.8; availability only reduces threads), rejection only when the t=1
   estimate exceeds the cap, decision recorded in `EncodeStats`
   (`budget_peak_bytes` / `threads_used` / `estimated_peak_bytes`).
   Recalibrated on the 12–108 MP corpus post-fix
   (`…_postfix_2026-08-01.tsv`): lossy e≥7 band 135 B/px (q30 regime was
   never swept; measured up to 122), lossless base 92 / tree 540, lossy
   γ=2.5 MB/thread UNCLAMPED past max_useful_threads. At default caps this
   now cleanly rejects ≳50 MP lossy-e≤6 / ≳30 MP lossy-e7 / ≳15.7 MP
   lossless-e7 (they estimate past 4/8 GiB) — callers with real budgets set
   `Limits::with_max_memory_bytes`.
Remaining unguarded mass (post-fix heaptrack, 48 MP e5): per-group AC token
vectors from `tokenize_ac_group` (~1.15 GB ≈ 24 B/px, linear, all groups'
tokens alive before ANS build) — covered by the pre-flight envelope, not
individually budget-reserved. Budget guards track ~61 % of the 108 MP peak.
Tests: `tests/it/alloc_budget.rs` (honest tight-cap + default-cap
rejections, 16→3 thread-walk-down success), `api_tests::
encode_preflight_walkdown`, `heuristics::estimate_covers_measured_large_sizes_2026_08`.

### RESOLVED 2026-06-23: #93 butteraugli buttloop OOMs sweeps — precompute evaded the budget (NOT a pool leak)

`zenmetrics sweep --codec zenjxl --plan modes_full` OOM-killed Hetzner
cpx51 boxes (31+ GB RSS) encoding many varied-size renditions. The issue
blamed `butteraugli::image::BufferPool` "growing unbounded across
encodes." **Measurement overturned that diagnosis** — there is NO leak:
- `examples/pool_growth_probe.rs` (sequential multi-encode, VmRSS per
  encode): at constant 512² e8 threads=8 over 300 encodes the RSS *floor*
  is flat (44→45.7 MB, oscillating 33–60), peak ~85–99 MB. The earlier
  "growth" was pure current-image-size tracking. Provenance:
  `benchmarks/issue93_pool_*_2026-06-23.{tsv,meta}`.
- Each jxl-encoder encode builds a **fresh** `ButteraugliReference` with a
  **fresh** `BufferPool` (`precompute.rs:361`, `BufferPool::new()`),
  count-capped at `MAX_POOL_BUFFERS = 8`, **dropped at encode end**. The
  pool does not persist across encodes; heaptrack only attributed bytes to
  `BufferPool::take` because that is the malloc *site*. The 32 GB is
  concurrency × per-encode butteraugli precompute, not accumulation.

**Real root cause**: the buttloop runs under the default 4 GiB lossy
`MemoryBudget` cap, but the `ButteraugliReference`'s multi-resolution
psycho pyramid + masks (the buttloop's dominant allocation — heaptrack:
6.35 GB) is allocated *inside* butteraugli, so it was invisible to the
budget. `perceptual_loop.rs` reserved only the `4*3*n` planar ref planes,
NOT the precompute → the cap could not catch the largest allocation →
OOM-kill instead of a graceful `EncodeError`. Same shape as the 2026-06-13
12 MP HDR fix, inverted (that over-counted; this under-counted).

**Fix — LANDED** (butteraugli + jxl, authorized cross-repo; verified
in-tree 2026-07-19: `ButteraugliReference::estimated_reference_bytes` defined at
butteraugli `src/precompute.rs:789` — pinned by
`estimated_reference_bytes_matches_precompute` — consumed at
`jxl-encoder/src/vardct/perceptual_loop.rs:1066`, tests in
`jxl-encoder/tests/it/alloc_budget.rs`):
1. butteraugli (additive, no behavior change): `ButteraugliReference::`
   `estimated_reference_bytes(w,h,&params)` (a-priori precompute cost) +
   `precompute_bytes`/`memory_bytes` introspection, pinned exactly to the
   real allocation by `estimated_reference_bytes_matches_precompute`.
2. jxl guard (`perceptual_loop.rs`): reserve `estimated_reference_bytes`
   on the budget before `set_reference`, scoped to the CpuButteraugli path,
   held for the backend lifetime. The 4 GiB cap now bounds the buttloop.
   Pure accounting — hash-locks 48/48 + Libjxl byte-lock 10/10 unchanged.
3. fallible alloc: the buttloop ref planes honor the runtime
   `Limits::fallible_alloc()` toggle (`budget::vec_f32_zeroed_fallible`).
Tests: `tests/it/alloc_budget.rs` `issue_93_buttloop_precompute_charged_
against_budget` (multi-group 768² e8) + `butteraugli_precompute_estimate_
is_exposed_and_scales`. Does NOT bound the *concurrent sum* across a
sweep's parallel encodes — that is a sweep-harness (zenmetrics) concern;
the jxl fix bounds per-encode so a single oversized rendition fails
gracefully instead of killing the box.


Key patterns to watch for when working on this codebase:
- **Transpose/layout bugs**: DCT output is transposed for square blocks, not for ROWS<COLS. Always verify against C++ `ComputeScaledDCT`.
- **Bit alignment cascades**: One wrong-width field shifts all subsequent reads. Decoder errors appear far from the actual bug.
- **Quantization direction inversions**: Using `1/weight` vs `weight`, or forward vs inverse scale. Values end up squared-off from correct.
- **Block context map**: Decoder uses `order_id` (0-12), not `strategy_code` (0-26). Account for X↔Y channel swap.
- **Edge handling**: Encoder and decoder must agree on boundary pixel fallbacks (0 vs clamped neighbors).

## MANDATORY: Maintain `docs/LIBJXL_DIVERGENCES.md` with every change

**Every commit that touches a gate, tolerance, constant, or algorithm choice that differs from libjxl MUST update `docs/LIBJXL_DIVERGENCES.md`.** No exceptions.

This is the SINGLE SOURCE OF TRUTH for where our encoder diverges from libjxl reference. It prevents:
- Re-investigating already-ruled-out divergences (W44-93 try_dct64, W44-102 cfl_two_pass)
- Losing track of intentional content-aware lifts (the W44-91/96/98/99 zenanalyze stack)
- Re-introducing fixed bugs (W44-3 EPF Pass-1, W44-8 patches DC quant, etc.)
- False-completion claims about parity that don't account for active KNOWN-BUG clusters

**When to update**:
- Adding/changing/removing any gate condition (`effort >= N`, distance threshold, content discriminator)
- Adding/changing/removing any numeric constant (entropy_mul, kFavor, threshold, multiplier)
- Adding/changing/removing any algorithm choice (which TreeKind, which clustering strategy, which search policy)
- Moving a divergence from ACTIVE/KNOWN-BUG → RESOLVED (do NOT delete the row; move to Section G)

**How to update**:
1. Find the relevant section (A: effort gates, B: content-aware discriminators, C: cost-model constants, D: algorithm choices, E: opt-in APIs, F: known-bug clusters, G: resolved)
2. Add/edit the row with: site, ours-value, libjxl-value, status, commit SHA
3. If discriminator-shape: include the EXACT predicate (e.g. `m_colourfulness >= 80 AND fcbr < 0.01`)
4. Commit the doc update in the SAME commit as the code change (or as an immediate follow-up if scope is too tight)

**W44-193 (2026-05-22)**: the 24 production gates that used to live as hand-written `EncoderImprovementsCustom` / `ResolvedImprovements` / 5 ctors / `apply_env_var_fallbacks` in `api.rs` are now generated by a single `strategy_def!{}` invocation in [`jxl-encoder/src/gate_registry.rs`](jxl-encoder/src/gate_registry.rs). **Every gate carries `divergence_section` + `divergence_row_ref` metadata inline** (emitted as `__CUSTOM_DIVERGENCE_<GATE>: &str` compile-time consts). When adding or changing a gate, update both:

1. The `strategy_def!{}` metadata in `gate_registry.rs` (per-gate `divergence_section` + `divergence_row_ref`, plus the per-strategy value blocks).
2. The matching `ALL_DIVERGENCE_ENTRIES` row immediately below in `gate_registry.rs` (carries the gate-name → (section, row_ref, raw) tuple harvested by the W44-194 drift test).
3. The matching row in `docs/LIBJXL_DIVERGENCES.md` (the W44-194 drift test enforces FINDABILITY: the chunk's W-code referenced by the macro must appear in the table; full auto-generation is deferred per W44-190 RFC §G5).
4. Bump `EXPECTED_DIVERGENCE_GATE_COUNT` in [`jxl-encoder/tests/it/divergence_table_drift.rs`](jxl-encoder/tests/it/divergence_table_drift.rs) when adding/removing a gate.

**W44-194 (2026-05-22)**: two new CI gates enforce the maintenance rule end-to-end:

- [`jxl-encoder/tests/it/divergence_table_drift.rs`](jxl-encoder/tests/it/divergence_table_drift.rs) — anchor-based drift test on the macro-emitted metadata vs the table. Run via `cargo test -p jxl-encoder --features "__expert __internals" --test it divergence_table_drift`. Catches gate add/remove/rename without table sync.
- [`jxl-encoder/tests/it/strategy_libjxl_byte_lock.rs`](jxl-encoder/tests/it/strategy_libjxl_byte_lock.rs) — per-cell SHA256 byte lock for 10 fixtures encoded with `EncoderStrategy::Libjxl`. Run via `cargo test -p jxl-encoder --features __expert --test it strategy_libjxl_byte_lock`. Catches Libjxl-strategy byte drift on any gate-value flip with a per-cell diff message. Regen via `UPDATE_LIBJXL_BYTE_LOCK=1 cargo test --features __expert --test it strategy_libjxl_byte_lock`.

**Sub-agent prompt requirement**: When spawning a sub-agent for any code-change chunk, the prompt MUST include reading `docs/LIBJXL_DIVERGENCES.md` AND `jxl-encoder/src/gate_registry.rs` in "inputs to read FIRST" AND a requirement to update the relevant row(s) + macro metadata before commit. Sub-agents that ship without updating both are failing the chunk's acceptance. The W44-194 drift test will catch most omissions on the next CI run, but pre-commit awareness is still the right discipline.

**Verification**: `git log --oneline -- docs/LIBJXL_DIVERGENCES.md jxl-encoder/src/gate_registry.rs` should show updates roughly synchronized with commits touching `effort.rs`, `vardct/encoder.rs`, `vardct/perceptual_loop.rs` (formerly `butteraugli_loop.rs`), `vardct/ac_strategy_search.rs`, `vardct/dc_tree_learn.rs`, `modular/tree_learn.rs`, or any cost-model constant table.

## Research methodology (binding for tuning chunks)

Empirical encoder-tuning chunks (W44-216 onward) follow nine rules distilled from the W44-218→W44-221 retrospective. Canonical doc: `~/.claude/projects/-home-lilith-work-zen-jxl-encoder/memory/research_methodology_9_rules_2026-05-22.md`. Highlights:

1. **Ablation-first** — kitchen-sink GBR with ALL axes (params + features + effort + distance) before pre-imposing structure. The W44-218 R²=0.08 honest-stop was caused by dropped confounder axes, not corpus density.
2. **Pre-registered pipeline** — every new sweep gets `scripts/zenjxl-tuning-sweep/run_all_analyses.py <merged.parquet> <out>` run once, producing kitchen-sink GBR + per-pair baseline + ANOVA + PDPs + SVD basis + Pareto coverage in one job. Add new stages to the pipeline rather than writing one-offs.
3. **Parallel hypothesis chunks** — data-only chunks that don't consume each other's source changes spawn concurrently in one message.
4. **Bigger sweeps, fewer of them** — target 30-50K cells per sweep, ≤$30, all 6 params × all axes upfront.
5. **Persistent ML scratchpad** per sweep at `benchmarks/sweeps/<id>/analysis/notebook/` with `_arrays/` cache.
6. **Hypothesis ledger** at `docs/HYPOTHESIS_LEDGER.md` — every chunk's acceptance memo updates ≥1 entry or notes "no belief change."
7. **Kill heartbeat noise** — silent ScheduleWakeup re-arm on stale `/loop` ticks; no preamble text.
8. **Skip speculative algebraic forms** — for empirical surfaces, use non-parametric fit + SVD basis discovery + post-hoc semantic naming, not pre-imposed "additive/multiplicative/gated" templates.
9. **Use vast.ai interruptible** — `--bid_price` is ~50-70% cheaper than on-demand; fleet already takes eviction hits handled by chunk-rescue. Reference: `scripts/zenjxl-tuning-sweep/launch_w44_216_fleet.sh` (env-toggleable via `INTERRUPTIBLE=0` for smoke pods).

When spawning a sub-agent for a tuning chunk, the prompt MUST include reading the methodology memo + `docs/HYPOTHESIS_LEDGER.md` in "inputs to read FIRST" and acceptance criteria MUST include updating the ledger.

## Native orientation review (PR 133, 2026-11-04)

`ImageMetadata::with_orientation` accepts the existing
`zenpixels_convert::Orientation`, re-exported as `jxl_encoder::Orientation`.
It changes display interpretation without rearranging samples. The native
JXL tag is authoritative; EXIF and XMP bytes remain unchanged and their
orientation tags do not compose with it. Unset native orientation is Identity.
JPEG transcodes retain the separate first-EXIF import behavior and reconstruct
the original JPEG bytes, including conflicting XMP.

[Contract, exact coverage and reference controls](docs/ORIENTATION_METADATA.md).
`just native-orientation-check <pinned-manifest>` runs against the same locked
sibling closure as CI. The original-ICC control is caller-selected through
`just native-orientation-icc-check <pinned-manifest> <oracle>` and is also an
explicit Linux ARM CI step. Both animation writers use the current request
pipeline, preserving limits, cancellation and metadata precedence.

The LCMS2 libjxl v0.12 CLI cannot coalesce a cropped XYB animation with the
bundled Display P3 ICC in its default output color space. Its public decoder
API accepts every frame when the original ICC is explicitly requested; do not
misclassify that CLI limitation as an invalid stream or strip the ICC to hide it.

## Issue 144 JPEG DHT reconstruction

The empty DHT and unused zero-symbol table forms previously produced the same
parsed model and rebuilt different original bytes. The private distinction and
selected API/CLI/gain-map controls are documented in
[the reconstruction contract](docs/JPEG_RECONSTRUCTION_CONTRACT.md).
RGB-sampled JPEG admission and rare populated scan-signal controls remain
separate queue items. Broad/coverage/remote verdicts must be read independently.

## Known Bugs (ACTIVE)

### RESOLVED 2026-11-25: JPEG render oracle selected upstream LF smoothing

libjxl v0.13 enables LF smoothing by default for 4:4:4 JPEG transcodes.
That changed the reference float pixels in the progressive roof-photo
fixture. Pass `--jpeg_reconstruction_lfs=0` in the CfL and DHT render matrices to
match the encoder's unsmoothed JPEG render contract. For the failing cell,
the explicit v0.13 mode matches the v0.12 stream hash and the Rust float
readback in each decoder. All four controls reconstruct the original JPEG
bytes. The original exact render and reconstruction assertions pass.
[Reference policy and controls](docs/LIBJXL_DIVERGENCES.md#v0130-transition-baseline).


### RESOLVED 2026-11-22: Zensim Profile B attribution and signed steering

The pinned [Zensim repair](https://github.com/imazen/zensimx/commit/ef588fcc30b0bde3c4469aa0f2a298b38070cce5)
preserves the profile's reference color revision and scores the full folded
feature plan while producing the basic attribution map. Earlier x64 and
aarch64 CI failed at the reference-cache check.
[First replay](https://github.com/imazen/jxl-encoder/actions/runs/45006878049),
[earlier CI](https://github.com/imazen/jxl-encoder/actions/runs/45021818787),
[later CI](https://github.com/imazen/jxl-encoder/actions/runs/45023897947),
and [same pinned-base failure](https://github.com/imazen/jxl-encoder/actions/runs/45038622085).

The pin alone restores the fused attribution smoke test. The H-arm test then
finds that the encoder truncates a full feature row to 372 columns before
differentiating the current dense Profile B model. Its out-of-range feature
IDs produce a forward error, which the gradient fallback converts to a
constant zero map. The encoder passes the full named-profile row to the
finite-difference gradient. Both unchanged smoke tests pass on i270,
including nonconstant signed fields and the candidate reconstruction check.

### RESOLVED 2026-11-19: extra-channel count admission and header guard

A 1x1 request with 4097 Depth channels panics in the header count assertion
through both lossless/lossy byte-return and writer routes. Pinned v0.12
metadata writing accepts 4096/refuses 4097; its Level 10 public API accepts 256/
refuses 257. The shared 256-channel request/raw admission and independent 4096 grammar
guard pass with implicit alpha/Black, canonicalized alpha reduction and exact
native boundary planes in both feature builds.
[Before identity and current scope](docs/EXTRA_METADATA_CONTRACT.md).


### RESOLVED 2026-11-19: lossy animation alpha settings omitted

The animation builder now forwards alpha distance/squeeze and chooses the
common integer float-alpha representation for positive distance. Pinned v0.12
before controls expose alpha 0 versus 27 for RGBA8 and 0 versus signed -2533 for
linear-f32 at 32x17. The new complete-plane comparisons cover all offered audit
policies, alpha layouts, progressive brackets and selected group boundaries,
plus crop/delta/reference/metadata/limits/association callers in default and
minimal builds. Existing precision and zero-distance contracts remain.
[Exact identities, caller scope and remaining evidence](docs/ANIMATION_ALPHA_OPTIONS.md)
separate this repair from the shared prefix-alphabet fix below. Counts do not
establish input-space or whole-encoder coverage.


### RESOLVED 2026-11-19: high-precision alpha tree prefix alphabet overflow

A32x17 RGBA16 squeeze/alpha-distance10 still emits a40527-symbol raw
prefix alphabet; both primary Rust and native v0.12 reject it. The specialized
lossy-tree histogram/token pairs now use existing HybridUint(4,2,0) when
max_raw>=32767, retaining raw(15,0,0) below. Quantizers and quantized alpha
values are unchanged. Selected default/minimal native pixel, policy,
progressive, source/caller, full-library, unchanged-lock and strict lint
checks pass. Exact region/error gaps and before identities are recorded in
docs/ALPHA_TREE_CODING.md. Animation alpha-setting forwarding has its own
caller repair; this shared fix is qualified independently of it.


### RESOLVED 2026-11-19: primary decoder squeezed-alpha border view

The primary0.8 oracle dropped the perpendicular output-tile offset when its
inverse-squeeze output grid was finer than the input grid. Native v0.12
returns154 at(2044,2040) from both our2049x2048 stream and an independently
encoded reference; old primary returns155. Isolated core50c65e45 fixes the
border view, with native transposed fixtures and restored-fault controls.
Library and CLI aliases pinf9d86075 together; the optional production
controller decoder remains unchanged. Required decoder platform CI44591633712
passes; encoder integration and fresh platform verdicts remain separately
recorded in docs/ALPHA_SQUEEZE_CONTRACT.md. No tolerance is relaxed.


### 2026-11-19: primary alpha decoder agreement at an LF-group edge

PR146 run44577850969's expert alpha matrix reports primary code155 where the
unchanged pinned-v0.12 reference expects154, at2049x2048, alpha distance25,
coordinate(2044,2040). The artifact's native decode of our stream also returns154;
its independent native reference agrees. This localizes the observed split to
the primary decoding/check path, without establishing an inverse-transform root
cause yet. The five buffering selections and three progressive modes reproduce
the same first mismatch. The assertion remains unchanged. Exact source streams,
full alpha planes and per-member CRC/SHA evidence are retained under
`pr146-alpha-ci-failure-v1` and `pr146-alpha-ci-own-native-v1`. The isolated
primary decoder's scalar/SIMD replay is pending; this is not a passing CI result.

The same run's Windows ARM reference setup fails in `djxl --version` with
exit-2147483644 after `cjxl v0.12.0` verification. It supplies no encoder or pixel
verdict. A fresh PR head has its own platform run.


### RESOLVED 2026-11-19: optional rate-control quantizer feedback

The old controller coarsens unmet tiles by dividing the integer AC quantizer,
and its integer fallback subtracts one. Selected native p95 rises 1.1234435 to
2.231186 at distance 1. Multiplication plus finer minimum progress after damping
repairs the selected strict-first controls; primary/native complete pixels and
all seventeen audit bindings pass. Proportional and rounding fault controls
remain independent. [Contract and qualification limits](docs/RATE_CONTROL_CONTRACT.md).
Broad rate-control library, unchanged byte/drift locks and strict default/minimal
lint/format pass. Exact update regions 33/33 are observed; surrounding controller
gaps remain documented. No universal convergence claim.


### RESOLVED 2026-11-19: rate-control metric peak and retained reservations

The planar metric helper reserves the pinned comparator peak plus external
planes and output maps before allocation. Returned diffmap and tile-map guards
release with their buffers. Independent before controls reproduce missing peak
admission and reservations retained after drop. Exact finite-map parity,
default/minimal rendering, lifetime/shape/budget controls and three restored
faults pass; the combined library, unchanged locks, animation and strict lint
baseline also passes. Unexecuted allocator/comparator fallback paths and the
whole-controller memory gap remain explicit in
[RATE_CONTROL_CONTRACT.md](docs/RATE_CONTROL_CONTRACT.md). No process RSS ceiling,
new public API or strategy gate is claimed.


### RESOLVED 2026-11-19: prepared payloads and raw LF admission

Prepared VarDCT emission forwards unquantized LF DC and attached patch
dictionaries; prequantized LF without DC is refused, and actual supplied DC
widens the modular-buffer promise before writing. Raw LF with spatial
upsampling and unsupported animation LF now fail before frame work. Positive
primary/native pixels, exact alpha, winning legacy/attached references,
default/minimal callers, restored faults, current HDR library, unchanged locks,
and strict lint/format pass. Exact affected windows and uncovered contexts are
listed in [PREPARED_FRAME_CONTRACT.md](docs/PREPARED_FRAME_CONTRACT.md).
No public signatures or strategy defaults change. The separate request/CLI
prototype and its HLG decoder gap remain open.


### RESOLVED 2026-11-19: SDR/HDR gain-map gamut, alpha and light units

The pair producer converts both inputs to the HDR alternate gamut and the
actual base-white light unit, tags that alternate encoding, and requires exact
matching alpha. PQ/HLG absolute light is normalized; plain linear HDR remains
relative. The approved opaque-alpha smoke migration preserves RGB and container
assertions. Component/native numerical controls, complete primary/native base
and gain rendering, restored faults, selected policy/layout/transfer matrices,
full HDR library/doctests and strict default/minimal lint pass. Exact region
fractions and allocator/compound-renderer gaps remain explicit in
[GAIN_MAP_COLOR_CONTRACT.md](docs/GAIN_MAP_COLOR_CONTRACT.md). Modeled HDR
reconstruction is not compound-player output; no public signature changes.


### RESOLVED 2026-11-19: inherited lossless limits and animation admission

Lossless request construction dropped configured limits; its legacy animation
adapter also replaced inherited limits with an absent explicit argument. Both
animation writers omitted the shared dimension/iteration validator. Pure-main
controls reproduce ignored pixel, width/height and explicit loop caps. The
shared repair preserves explicit overrides and rejects before frame/loop work.
Valid limited/unlimited animation controls retain exact bytes. These are
admission findings, not observed memory overruns or pixel corruption.

Default/minimal runtime, existing library and unchanged lock checks, strict
lint/format and restored-fault controls pass against pinned sources. The
supplemental loop check requires an empty trace on rejection and execution at
the admitted boundary. Exact source-region evidence, remaining exceptions and
caller inventory: [REQUEST_LIMITS_CONTRACT.md](docs/REQUEST_LIMITS_CONTRACT.md).
Remote CI remains a separate verdict. No public signature or policy gate changes.


### RESOLVED issue144 minimal rate-control feature, November19

Minimal `std,rate-control,__expert` compilation failed because the intensity
resolver was referenced through the disabled optional buttloop module. The
unchanged pure helper/default now live in always-compiled perceptual tuning.
Default/minimal real-image controls fully render through primary Rust and pinned
djxl v0.12. Existing intensity/raw integration checks, the full default library,
unchanged normal/strict/drift locks, strict lint and formatting pass. Mechanical
test/example imports use existing exports. CLI/prepared LF, metric accounting
and private request integration retain their separate active findings.
[Scope, retained failure and accepted continuation](docs/RATE_CONTROL_CONTRACT.md).

The first new ARM lint job failed the strict v0.12 resolver because that job
had no reference tools. Runtime checks now belong to native jobs with the
existing pinned installation; lint jobs retain compile-only caller checks.
No assertion or version requirement changes. Remote confirmation is pending.

### 2026-11-19: CLI rate-control LF and input-layout failures

The retained main-only CLI accepts LF on a 32x17 RGB8 input, but both the
primary Rust decoder and pinned djxl v0.12 fail complete rendering; LF-off
fully renders. Gray8/Gray16/RGB16 inputs at 32x17 and 259x17 panic before
encoding completes, while RGB8 controls render. There is no decoded-pixel
error measurement for failed encodes. The source-isolated follow-up exits 1
in 24 seconds, peak RSS 1.02 GiB, minimum available 18,324 MiB.
[Actual caller evidence](docs/FRAME_LEVEL_CONTRACT.md#november-19-lf-and-additional-cli-input-layouts).


### 2026-11-19: CLI rate control bypasses container and source metadata

Source-isolated main `aac8dcce` emits a 262145x1 RGB8 rate-control output as
bare implicit Level 5 with the 16-bit modular promise true; its dimension
requires Level 10. Container-on is ignored, and container-off accepts that
case and overwrites an existing destination. A supplied CMYK ICC is dropped
without Black; a gamma50000 PNG is tagged sRGB while the ordinary request
retains Gamma. Every emitted stream fully renders through primary Rust and
pinned native v0.12, so acceptance does not settle these metadata errors.

[Actual-file evidence and caller scope](docs/FRAME_LEVEL_CONTRACT.md#november-19-observed-cli-rate-control-bypasses).
The prepared/rate-control return path discards the private frame-level result.
A private request adapter is being qualified; no new public API or CLI repair
is claimed. Large lossless-patch/LF all-policy qualification remains separate.


### RESOLVED 2026-11-19: floating palette target and caller qualification

The existing Gradient declaration repair now has actual F16/F32 witnesses,
complete independent native/primary quantized-target checks and exact alpha,
including associated metadata and independently typed public u16 depth.
Selected default/minimal policy/group/entry matrices pass. This changes test
qualification only; negative/extreme float palette quality and allocation-fault
injection are not established. The shared PFM parser is unchanged.

Final base-plus-selected-source library, unchanged locks/drift, default strict
library/test lint, minimal library lint and formatting pass. Earlier duplicate
reader and unsupported minimal-integration lint failures remain separate nonzero
records. Named declaration/caller regions and supplemental source-binding timing
are explicit in [the owning contract](docs/CONDITIONAL_MODULAR_CONTRACT.md).
No established expectation or ignore changes.


### 2026-11-19: C5 physical units and current auxiliary-source gate

C5's owner-selected alternate-gamut candidate passes the retained matched gamut,
colored HLG and typed float-base controls, but is not landed. Its selected-source
library run retains the established unequal-alpha smoke failure. A new absolute
PQ control still reconstructs a modeled 12.748323529958725 nits from fully decoded
base/gain planes for native 94.0746255219-nit input and an actual 255-nit base white.
The alpha-fixture and absolute/relative-unit contracts await owner decisions;
no established expectation has changed. These modeled values are not output
from a compound HDR player. [Evidence and remaining gates](docs/GAIN_MAP_COLOR_CONTRACT.md).

The frozen H14 all-policy upsampled replay passes, but its enclosing sources
predate later landed corrections. Exact shared classifier/two-pass bodies match;
whole-current-source qualification requires a refreshed candidate and all large
auxiliary families. [Source gate](docs/FRAME_LEVEL_CONTRACT.md).


### RESOLVED 2026-11-19: manual spline input and unsupported payload routes

Manual spline admission checks finite rounded geometry and serialized ranges,
checks coefficient quantization, and refuses unsupported animation/prepared/
optional-subsampling payloads before writing. An empty outer list remains a
legal disable. All offered policy bindings, selected precision/group/API paths,
exact alpha and explicit effort-8 loop controls pass in primary/native decoders.
Unmodified v0.12 quantized-word controls and retained legal strict hashes pass.
Nine restored faults are detected; selected code regions and the unreachable
constructor continuation are documented. Library, unchanged locks, minimal,
no-std/docs and strict workspace/optional lib/test lint pass across the retained
commands. Earlier recipe/fixture/lint failures remain recorded; their encompassing
wrappers are not labeled green. [Contract and limits](docs/SPLINE_ADMISSION_CONTRACT.md).



### RESOLVED 2026-11-19: strict optional CMS overflow-test lint

The existing CMS overflow regression now destructures its error directly.
This preserves every assertion and avoids `err().expect()` without requiring
Debug on its successful pixel-storage type. The focused runtime control,
workspace/all-target and full optional-feature lib/test Clippy, and scoped
formatting pass. No production conversion or acceptance behavior changes.
The enclosing spline/CMS wrapper passes rc0/50s, peak RSS2.02GiB and minimum
available17848MiB (`spline-and-cms-final-lint.log`).


### 2026-11-18: common absolute JPEG sampling frame grid

A 16x8 grayscale 2x2 source has the native-matching header but the encoder
uses relative shifts to derive frame padding. All relative shifts are zero,
so it emits 2x1 blocks instead of 2x2: primary AnsChecksumMismatch and native
decode refusal. Equal-factor YCbCr and partial MCU axes reproduce the same
root cause. A shared raw-shift correction and paired scan metadata dependency
pins pass controlled rendering/reconstruction, broad library/unchanged locks
and corrected focused normal lint. Fresh API and actual CLI-child regions
cover all eight grid regions; defensive import/writer error gaps remain.
Progressive common-factor input is a follow-up control, so C6 stays open.
[Owning contract](docs/JPEG_RECONSTRUCTION_CONTRACT.md).


### RESOLVED 2026-11-18: optional subsampling changed explicit source color under ICC

The RGB8 coefficient route coded source samples directly under the output ICC.
P3/DCI linear input's native maximum error was 0.28845716; the shared optional
entry now converts explicit source encoding/gamma through the pinned CMS.
Raw ICC selectors/storage stay permissive. Extended intermediate gamut values
remain available to the target profile, and unavailable/non-finite conversions
fail before changing a writer's destination. The existing feature pair enables
the converter; no public API or strategy policy is added.

Independent LCMS/RGB8/JPEG controls distinguish sample quantization from the
original error. All offered policies and three samplings exercise request,
strided and writer entries with primary/native full rendering and sample checks.
Streaming/animation retain their explicit unsupported-combination errors.
Six restored faults fail at runtime; code-region fractions and uncovered
CMS/allocator/existing metadata paths are recorded in
[the source-color contract](docs/SOURCE_COLOR_CONVERSION.md).
No established byte expectation, threshold or ignore changes. CMYK/Black
conversion and the remaining issue144 queue retain separate gates.


### 2026-11-18: serialized modular-width level propagation

The still VarDCT output now derives its width report from the same metadata
predicate as the serialized header. A retained 32x17 RGBA16 regression declared
Level 5 despite a false modular-16-bit promise. Source floats and deep extra
channels now receive the required Level 10 container. Three owner-approved
float fingerprint migrations add 49 bytes each; every unwrapped codestream
and complete decoded float bit remains identical through both decoders.

Selected request/streaming/CLI/raw/precomputed controls, exact-body region union,
independent restored faults, minimal/CI-feature builds and receipted workspace
functional checks pass. Doctests and strict workspace library/test/binary lint
pass; full expert-example lint retains diagnostics in three unchanged research
examples. Remote CI has its own verdict. [Exact evidence and limits](docs/MODULAR_WIDTH_LEVEL_CONTRACT.md).

The latest Linux CI then exposes the corpus-enabled original-ICC orientation
helper's default Level 5 cap on a declared Level 10 32-bit stream. Local before
replay reproduces the refusal. All three orientation decoder helpers now use
the same declaration-derived cap; resource limits and sample/orientation
assertions remain unchanged. The focused caller, strict lint and formatting
pass (26 seconds, peak RSS 0.62 GiB). Remote confirmation remains separate.

### 2026-11-18: frame-dependent level declarations, animation repair

`f00ee41d` classifies the actual emitted animation sequence, including selected
trial records. Both writers now require Level 10 above the consecutive
zero-duration area bound or below the positive rational-duration bound. Pinned
native v0.12 shares the original omissions; Annex M supplies the requirement.
Every offered policy passes selected area/duration controls with full primary
Rust/native rendering. Unchanged library/locks, focused lint and independent
fault/production-region checks pass. Missing error-return regions and the
unlanded still/streaming auxiliary transport remain explicit in the
[caller and evidence record](docs/FRAME_LEVEL_CONTRACT.md). H14 stays open
for the real LF caller and still-image finalization.

### RESOLVED 2026-11-18: selected full-frame deltas read the wrong saved source

A real regional +1 RGB8 change makes the full-frame delta win, but its default
Add source was zero after subtracting the known slot-one canvas. Both primary
Rust and pinned native v0.12 return wrong source codes. Explicit source-one
controls are exact. The shared repair pins that candidate to slot one. Isolated default/minimal
policy/layout/profile checks, source-field fault, unchanged library/locks and
strict focused lint pass. [Evidence and remaining gates](docs/ANIMATION_DELTA_CONTRACT.md).

### RESOLVED 2026-11-17: descending and equal animation clocks

Both animation writers now share Part 1 F.2 clock-order admission. Nonzero
clocks must exceed earlier positive-duration clocks; unset zero does not reset
history, hidden normal frames compare without advancing it, and ReferenceOnly
fields are ignored. Actual before streams contain 2→1 and 2→2, confirmed by
an independent complete envelope/TOC walk. Native v0.12 also accepts those
orders, so the normative guard intentionally goes beyond that reference.

[Clock contract and exact evidence](docs/ANIMATION_CLOCK_CONTRACT.md). The
isolated clock-only source passes its unit/public controls, with both decoders
fully rendering legal frames. Default/minimal controls and both writer faults
pass; the scoped order window observes 13/13 regions. Valid bytes and existing
expectations remain unchanged. Crop references and cumulative area are separate.

### RESOLVED 2026-11-17: envelope parser conditional reference bit and timecodes

The diagnostic parser read `save_before_ct` after an unsaved positive-duration
frame and omitted serialized animation timecodes. Both errors shifted the TOC
on actual decoder-verified streams. Two frozen full-stream regressions fail
before repair and pass afterward with the existing parser expectations intact.
Part 1 F.2 now drives reference eligibility and timecode presence. This changes
only diagnostics; native/Rust rendering and encoder bytes are unchanged.
`animation-parser-before.log` retains both failures; `animation-parser-after.log`
passes the full parser suite. No encoder policy or strategy registry changes.

### RESOLVED 2026-11-17: automatic animation crop reads a different saved slot

A 64×32 white frame saved in slot two left the next white frame reading slot
one: primary Rust and pinned djxl returned one white pixel. Both writers now
retain a source-byte crop base only while it represents a replacement canvas
saved in slot one; overwrite/composition/unsaved cases invalidate it, and an
explicit different source uses a full replacement. No strategy gate changed.

Selected default/minimal policy, writer, layout and entry controls fully render;
source/history faults trigger independently. The existing H1/H11 run passes
all other checks but fails an earlier lane-authored partial-crop expectation
for nondefault sources (592 s, peak RSS 1.05 GiB). The corrected continuation
preserves pixel/storage/dictionary checks and adds a real known-slot-one crop
with a winning dictionary; it passes, as do focused strict lint and formatting
(155 s, peak RSS 1.04 GiB). Earlier library and unchanged lock/drift baselines
pass. [Actual evidence, selected regions and limits](docs/ANIMATION_STATE_CONTRACT.md).


### RESOLVED 2026-11-17: already-downsampled display level and extent validation

The actual 32769×1/factor-eight header advertises 262152×8, but its wrapper
previously declared Level 5 under every offered policy. The request now shares
checked display dimensions between the header and level classifier. Both axes,
adjacent Level-5 controls, request/legacy/writer/stride/streaming and canonicalized
input render fully through primary Rust and djxl v0.12. All retained compressed
payloads remain byte-identical. Invalid extents fail before missing-row work;
raw file-header guards preserve existing output bits. The optional subsampled
RGB8 coefficient path now refuses spatial resampling, which it previously
ignored. Factor-one controls retain full rendering.

[Contract, exact evidence and gaps](docs/DISPLAY_EXTENT_CONTRACT.md). Existing
library/byte-lock/drift expectations remain unchanged. Animation now refuses effective spatial factors above one, with explicit,
automatic and registered Custom permission controls; factor-one inputs retain
rendering. Clock order is repaired separately; cumulative zero-duration area remains open. No full-input/platform coverage
claim follows from these selected geometry checks.


### 2026-11-17: ICC output did not validate consumed source parameters

A source gamma of zero is accepted with attached ICC output, and invalid
source settings reach streaming row storage. NaN gamma is refused later by
pixel preparation, without observed wrong output pixels. The candidate
separates consumed-source checks from omitted wire fields; unused float or
lossless gamma and explicit overrides preserve bytes, streaming identity
and exact ICC under every offered policy. Fresh full/minimal/CLI, unchanged
library/byte-lock, strict lint and selected-region controls pass; documented
serialization/constant-guard error regions remain un-injected.
[Controls and actual before identity](docs/COLOR_METADATA_CONTRACT.md#consumed-source-parameters-with-icc-output).



### RESOLVED 2026-11-17: diagnostic parser custom-coordinate selectors

The independent envelope reader used 19 bits for every custom-xy selector and
left signed coordinates packed. A native v0.12 198-bit Bundle control fails
with EOF before the repair and matches all four selector widths and both
signs afterward. Existing parser regressions and retained source-color
animation header comparisons pass. Encoder bytes are unchanged.
[Controls](docs/COLOR_GAMMA_CONTROLS.md).


### 2026-11-17: parametric color admission and valid XYZ-basis samples

H4 runtime controls at `4572d184` accept invalid white/primary/gamma headers;
singular lossy primaries and gamma2.0 panic. Legal XYZ-basis primaries panic
under D65. Under D50 they produce observed maximum errors0.50379306 in Rust
source samples and1.1509478 against native linear-sRGB CMS output. Native
setter success and final-encoding success differ for invalid inputs; raw CMS
matrices support zero-coordinate primaries refused by its public setter.
[Before evidence and controls](docs/COLOR_METADATA_CONTRACT.md#h4-before-evidence-and-native-controls).
The direct-gamma before regression decodes white as 0.989475 while the
independent native v0.12 lossy control has maximum error
0.00011861324310302734. The candidate now uses ordinary power over the full
explicit-gamma range. Separate streaming admission and animation buffer-width
promise regressions also pass after repair. The earlier frame-contract ICC-admission assumption has a passing strengthened
replay. Full library/unchanged locks, full/minimal callers, CLI and strict lint
pass; isolated numeric core is on main at `4e1f7c1d`. The remaining gamma/
streaming/animation follow-ups are verified, with explicit uncovered error
regions in the owning record. Optional ICC source conversion remains a separate
reopened H5 caller; CMYK/Black and H12-H14 remain open.

### RESOLVED 2026-11-17: explicit blend cropping and pre-transform color references

Strict before controls leave most explicit Add pixels at 64 instead of 128 and
native v0.12 rejects a pre-transform ReferenceOnly color source. Explicit modes
now retain full-canvas buffers. A budgeted reverse slot plan selects hidden
post-transform storage and reserves live color slot three across intervening
patch dictionaries. Both the immediate dictionary collision and the intervening
Replace-frame collision have actual failing streams in both decoders; all 17
policy replays pass with the lifetime repair. Full/default/minimal, typed source-alpha and raw-ICC controls pass; nine fault
replays detect their restored faults. Named regions are 47/47 for the plan, 16/16
for slot reservation, 7/7 for each crop guard, 1/1 for each option assignment and
4/4 for patch selection. Each selected writer block is 8/9: its defensive
absent-option/zero-resolved-slot fallback is unreachable from public slot setup.
These scopes do not establish full writer/encoder coverage. Exact records are in
[the contract](docs/FRAME_HEADER_CONTRACT.md); earlier pre-dictionary coverage
must not be reported as final lifetime coverage. No existing threshold, ignore
or byte expectation changes. The current 0.8 Rust decoder handles a one-pixel
Multiply cell that 0.4.3 returns as zero; the secondary decoder's one-pixel Add
inspection also has a retained limitation. CMYK and alpha-setting forwarding
remain separate gaps.


### 2026-11-17: non-D65 source conversion and CMYK animation observations

H5 now has actual strict-mode before pixels. For linear P3/DCI source
[0.5,0.2,0.1], primary Rust returns [0.5173168,0.20012106,0.09971436];
pinned djxl requested linear sRGB differs from the unmodified native matrix
control by 0.020037472 maximum. P3/D65 controls pass. The adaptation repair passes selected public/animation/prepared/metric paths,
minimal features and unchanged library/lock/drift checks. Caller tracing also
finds rate control comparing nonlinear/source-primary output with a linear
reference; explicit linear transfer plus shared gamut conversion passes native
sRGB/P3/grayscale/ICC controls. Final focused regions, five fault replays and strict workspace/focused lint
pass; unexecuted error/admission branches remain explicit. [Exact scopes and failures](docs/SOURCE_COLOR_CONVERSION.md).
H4 invalid-descriptor admission and nonneutral HDR qualification remain separate.

A separate caller-selected CMYK ICC probe renders its still controls but
animation emits zero extra channels. The primary renders without the required
Black plane; pinned djxl fails the selected animations in all offered policies,
both CMYK precisions and all three pass modes. The independent envelope parser
observes num_extra_channels=0 with want_icc=1. H10 repair remains pending. The
profile bytes and actual source/object/streams are retained under
`cmyk-animation-before`; no physical CMYK fidelity is qualified by these probes.


### RESOLVED 2026-11-17: animation alpha precision and exact visibility

Animation now codes floating alpha using one common representation selected
from all input frames, sharing the still-image precision policy. Small nonzero
integer/float alpha also uses exact visibility for SimplifyInvisible. The
separate before regressions fail in both primary Rust and pinned djxl; unmodified
v0.12 public encoder controls preserve the original float samples and nonzero
visibility. Existing byte locks, tolerances and ignores remain unchanged.

[Evidence and exact scope](docs/ANIMATION_ALPHA.md): accepted alpha layouts,
all offered policies, both animation entries/association settings, selected
aligned/odd/progressive/reference/crop cases and opt-in identical zero-delta
alpha pass, along with minimal, established still precision and full library/
lock/drift/strict lint controls. Selected source regions are 41/41, 25/25,
34/35, 44/44, 36/36 and 36/36; the reader's defensive non-floating return is
unreachable from its guarded animation callers. This is not full encoder or
physical-color qualification. Animation alpha-setting forwarding and CMYK
remain separate gaps.


### RESOLVED 2026-11-17: optional rate-control CLI private encoder import

`cargo check -p jxl-encoder-cli --features rate-control` fails E0603 at the
private `vardct::VarDctEncoder` import, before runtime. The before log is
`rate-control-cli-before.log` (rc101, 4 seconds; peak RSS 0.64 GiB, minimum
available 21,213 MiB). The candidate consumes the existing prepared-encoder
export and enables that existing feature in the CLI feature closure. No new
public API or runtime policy is added. The direct engine and CLI progressive
controls pass, including observed whole-image/per-region preparation and a
ten-DC-group input. `progressive-ac-rate-callers.log`: rc0, 54 seconds, peak RSS
1.08 GiB, minimum available 20,312 MiB. Strict feature/all-target CLI lint and
workspace lint also pass in `progressive-reference-final-baseline.log`.
The CLI's historical direct-engine policy is preserved; this does not add
named-strategy dispatch to that optional branch.


### RESOLVED 2026-11-17: progressive ReferenceOnly animation payloads

The new real-image animation sequence places reference-only frames before and
between displayed frames and requires a final cropped frame. Progressive
requests fail in both primary Rust (`NonZeroPadding`) and pinned djxl before
repair; Single controls render. Retained before PID 2069907, ELF SHA256
`cb8c7328ddd3a583eec299e7782de4e8f7626afe14630a7a65ea31a45d3de29e`,
exit 101. Unmodified v0.12 header controls confirm that ReferenceOnly header
bytes ignore requested counts 1/2/3; the implicit count is one. The candidate
selects Single before each reference frame and restores the request for each
displayed frame, including modular stream-count planning. Full selected policy,
layout, size, entry and associated-alpha controls pass, as do minimal controls,
both fault replays, the library baseline, unchanged locks and strict expanded
feature/workspace lint. All 204 observed Single control streams retain their
before hashes. The changed schedule window covers 3/3 LLVM regions.
`progressive-reference-final-baseline.log`: rc0, 543 seconds, peak RSS 1.68 GiB,
minimum available 20,024 MiB. Float-animation inventory remains under checking;
no all-layout or whole-encoder coverage claim is made.


### RESOLVED 2026-11-17: static entropy discarded explicit progressive schedules

The low-effort dispatch regression renders every selected stream, then checks
its actual frame pass count. The original Zen static producer emits one pass
for both two/three-pass requests above the small-image cutoff; strict and
small-image controls retain the requested counts. The retained before object
is SHA256 `abbbda5cced07ff432062df51b5541fd552353a4c7c4f3c5943c73b80878e876`,
actual PID 2032323, test exit 101. Static coding now requires
`ProgressiveMode::Single`. Both progressive modes advertise their requested
pass counts across the offered policies and five selected public entries;
each decoder's final pixels equal its own Single control. All 340 observed
Single controls retain exact before SHA256s. The library baseline, unchanged
normal/strict/drift locks, focused and workspace all-target strict lint pass
(`progressive-dispatch-baseline-lint.log`, rc0, 510 seconds; peak RSS 1.70 GiB,
minimum available 19,755 MiB). The wider V1 caller audit remains separate.


### RESOLVED 2026-11-19: progressive AC flat-prefix nonzero count (issue 144 V1)

Retained sparse production tokens lose native DCT16x16 position 2 value +2
(recovered zero) and miscount nonzero LLF positions. The independent native
order has LLF positions 0,1,16,17, so position 2 is AC. Real frymire controls at
64x64 and 259x133 differ from single-pass final pixels in both Rust and djxl
for raw types 3,4,10,11,16,17,18; twelve other offered types remain unchanged.
Both actual before tests fail with exact objects/profiles/source and streams
retained under `progressive-ac-unit-before`, `progressive-ac-real-before` and
`live-tests/progressive-ac-contract/run-0` at the issue artifact root.
Repair `f273358e` reuses the original quantizer's rectangular LLF count through a
shared private helper. Sparse and real-image controls now pass, as do selected
policy/public/layout/animation/prepared-engine/CLI callers and the unchanged
library/byte-lock baseline, minimal feature controls and strict lint. Selected
region evidence and original-count mutation are retained. Renewed CMYK, separate
Black/alpha and prepared/prequantized controls pass default/minimal runtimes;
already-linear prepared output also passes with the std Cargo feature disabled.
Its extra strict-lint probe exposes nineteen baseline diagnostics, retained as
a separate gap. Exact-body counter/delegate/tokenizer/splitter regions are all
observed. [Caller scopes, actual failures and remaining supporting-code limits](docs/PROGRESSIVE_AC_CONTRACT.md)
remain explicit. Existing nearest precision rounding and preset schedules are unchanged.


### 2026-11-17: expert wire-control command required an absent tool

Expert job 133923235773 in run 44049340538 passes the issue-144 production
contracts, then the new wire-control step exits 127 because `just` is absent.
The workflow now invokes its Python checker directly. The exact folded YAML
command passes locally against the retained nine-cell controls and complete
section accounting, preserving every field expectation. A new remote verdict
is required. The separate Windows ARM setup step passes in job 133923235733;
the earlier setup exception's cause remains unestablished.


### 2026-11-17: Windows ARM reference setup lacks a test verdict

[Run 44044868568](https://github.com/imazen/jxl-encoder/actions/runs/44044868568)
job 133908156355 exits with -2147483644 during cached reference-tool version
verification, before Rust installation or encoder tests. The log has no
captured version output; it does not identify which command failed or prove
an encoder failure. The version loop now prints the selected tool path before
execution and prints captured output plus exit status on a failed tool.
Success, wrong-version rejection and an exit-23 stderr fixture pass locally.
The original failed check remains failed; remote diagnosis is pending.
[Reference setup evidence](docs/CI_REFERENCE_TOOLS.md).


### RESOLVED 2026-11-17: elongated squeezed-alpha group extent (issue 144 E3/V3 follow-up)

At 131585x17 and its transpose, the alpha-only default creates a grouped
257x5 band with shifts 9/2 (and transpose). Its 256-pixel HF grid has zero
extent on one axis. Actual encoder streams fail djxl v0.12; registry Rust
returns 1,184,265 wrong alpha samples, first 210 becoming zero. Native v0.12
production controls recover every selected source alpha code. The retained
before binary/profile/source and streams are in `alpha-squeeze-elongated-before`
and `live-tests/alpha-squeeze-progressive/run-10` under the issue artifact root.
At 131073x17/transposed the grid is valid and djxl recovers exact alpha;
registry jxl 0.8 separately panics on global-band row bounds. The shared group
admission adapter now bounds this alpha caller too. Full/minimal layout, policy,
public/engine, source-code and actual two-worker controls pass, as do the library,
unchanged normal/strict/drift locks and strict lint. The old-plan fault replay is
detected and restored. Passing-only selected regions are 71/75 builder and
91/95 admission; error returns and caller-inapplicable branches remain documented
in [the contract](docs/ALPHA_SQUEEZE_CONTRACT.md). The registry decoder gap remains
separate; no magnitude claim is made for untested layouts or modes.


### RESOLVED 2026-11-17: thin squeezed-alpha global prefix (issue 144 V3 follow-up)

The extended 1025x17/17x1025 controls fail complete rendering even in Single
mode. Actual native forward-squeeze metadata places a 256x9 band after a
257x4 band (and transposed equivalents). DecodeGlobal ends its global prefix
at the first larger band; the alpha partition instead moved the later small
band back into LfGlobal. A retained direct regression observes global indices
0..6 plus 8 where the ordered prefix is only 0..6. Native production reference
alpha renders successfully. Original executable/profile/source, failing streams
and native metadata are retained. The prefix repair passes full/minimal runtime,
source-native alpha, effort/LF, unchanged-byte and strict lint controls. Selected
partition coverage is 36/37 regions; the defensive zero-sized-band continuation
is unobserved. See [the contract](docs/ALPHA_SQUEEZE_CONTRACT.md).

### RESOLVED 2026-11-17: progressive squeezed-alpha pass placement (issue 144 V2)

With DCT8 isolating color coefficients, 1024-square and 1025x1024 two-pass
alpha streams fail complete rendering in Rust and djxl v0.12; the odd-edge
three-pass case also fails. Single-pass and single-group controls preserve
every selected alpha code. Native responsive controls recover the source
0/210 codes exactly. The retained original object/profile/source and streams
are under `~/tmp/jxl144/archive-mount/alpha-squeeze-progressive-before` and
the corresponding `live-tests/alpha-squeeze-progressive/run-0` directory.

HF bands now follow the header's actual modular shift brackets, checked with
unmodified native `GetDownsamplingBracket` controls for every offered preset.
Original behavior emitted all HF bands in the last pass. Full/minimal caller,
layout, policy, precision 1–16, effort/LF and actual-worker controls pass in both
decoders. Existing byte expectations and ignores are unchanged. Selected routing
regions and un-injected error/cancellation paths are recorded in
[the contract](docs/ALPHA_SQUEEZE_CONTRACT.md). V1's color coefficients and
animation alpha-configuration forwarding remain separate.

### RESOLVED 2026-11-17: alpha squeeze local indices and entropy context maps (issue 144 V3)

The original 1025x1024/1026x1024 alpha-band streams return edge codes 56/154
for source 0/210 through both Rust and djxl; unmodified v0.12 responsive
controls preserve every selected source code. The local candidate compacts
cropped survivors and their multipliers before building the tree. Both edge
regressions and the aligned control pass afterward. A direct empty-crop check
also finds 56 unused bits emitted where DecodeGroup reads no substream;
the 257-square image already rendered before repair, so this is not an
invalid-stream claim.

The expanded precision matrix independently exposes missing entropy context
maps in the non-LZ77 multi-leaf path: the shared single-context histogram
writer omits the map, and both decoders reject retained 257-square and float
streams. A private context-count-aware adapter now emits the required map.
Public, precomputed and prequantized callers, all alpha layouts and offered
policies, LF/HF groups, one/two workers and minimal features pass against native
quantized alpha samples. The full library and unchanged byte/drift locks pass;
strict Rust 1.100 workspace and focused Clippy pass. Original faults are
mutation-detected. The selected shared section covers 352/382 regions and its
histogram adapter 33/40; un-injected serializer errors and unreachable branches
are itemized in [the owning contract](docs/ALPHA_SQUEEZE_CONTRACT.md). These
fractions do not prove full encoder coverage. Progressive placement remains V2.

The later [animation caller repair](docs/ANIMATION_ALPHA_OPTIONS.md) forwards
both settings, with independent failing-before and native-plane caller evidence.
Its newer coverage is separate from the original squeeze-writer fractions.


### RESOLVED dependency: global squeeze intermediates — 2026-11-17

The owner-authorized isolated decoder repair preserves global intermediates
until a coded residual introduces a grid. Its tall/transposed Gray8 regressions
recover every source code; original-source fault replay reproduces both row
panics. Native full-feature/scalar/parallel workspace controls pass. The pin
includes the separate Rust 1.100 strict-lint cleanup, with unchanged arithmetic.
The adopted decoder revision is `4d2eaf98534c846ada3447b6bc4eed6ce618d654`.

Encoder main `95b0bd75`, isolated from the pending E2/E3 production changes,
passes the full library and unchanged normal/strict/divergence locks with this
pin. The wrapper reports rc0, 450 seconds, peak RSS 1.68 GiB, minimum available
20,267 MiB. The source closure's minimal lock change adds pastey 0.2.3 and the
native decoder's existing archmage/magetypes edges. Current candidate layout
checks additionally recover exact grayscale binary16 samples through the
repaired native decoder and pinned djxl. External jxl 0.8 retains its explicit
row-bound diagnostic. CI and remaining E2/E3 gates have separate verdicts.
[Localization and limits](docs/DECODER_FINDINGS.md#tall-grayscale-global-squeeze-bands-2026-11-17).

### RESOLVED 2026-11-17: binary32 squeeze widened through an unbudgeted RCT

The simple/learned single-group and learned multi-group squeeze writers now
apply the existing RCT bit budget. The finite-float regression panics before
repair with checked arithmetic and produces four wrong samples in the retained
unchecked control. After repair, every selected color/alpha bit is exact in
jxl-rs and pinned djxl through packed/strided requests, legacy and streaming
entries. The isolated main-only library and unchanged normal/strict/drift
checks pass. The unchecked replay also passes, with an executing arithmetic
marker verifying disabled overflow checks. No expectation or ignore changes.
[Admission contract, route scope and evidence](docs/SQUEEZE_RCT_ADMISSION.md).
The separate channel-count and anisotropic-group repair is recorded below.

### 2026-11-17: squeeze field-vector Rust 1.100 lint

CI run 44018300977 fails both strict Clippy jobs on constant-size
`chunks_exact(2)` in the new squeeze wire-vector test. Its iterator now uses
`as_chunks::<2>()`; vector bytes and assertions are unchanged. Matching Rust 1.100 workspace all-target and focused expert Clippy pass, as
do both field-vector tests (`squeeze-current-rust1100-lint-2.log`, rc0,
219 seconds; run-heavy peak RSS 1.68 GiB, minimum available 20,081 MiB).
This is a test-lint repair, not a pixel change or a passing CI claim.

### RESOLVED 2026-11-17: squeeze count and anisotropic group repair (issue 144)

Before repair, explicit count twenty panics and tall/transposed squeeze streams
fail rendering. The shared serializer now validates explicit fields before
writing; larger lossless channel sets use matching implicit defaults. LF frames
squeeze only their XYB prefix above nineteen channels, retaining zero extras.
Multi-group admission simulates ordered band geometry, preserves valid full
plans and retains an encodable prefix or the ordinary producer for invalid
plans. The global prefix still ends at the first oversized band.

Fresh full-library and unchanged byte-lock/drift gates pass. Actual samples
cover boundary channel sets, layouts, shifted extras, LF reconstruction,
request/legacy/streaming/animation/planar routes and one/two workers. The
external Rust grayscale panic is tracked separately; the pinned native repair
and djxl recover those samples. Allocation/error-return coverage and exact
native-dependency platform verdict gaps remain explicit in the
[contract and verification record](docs/SQUEEZE_CONTRACT.md).

### 2026-11-16: request cancellation lost a one-poll stop

The E1 public cancellation sweep observes a stop at checkpoint nine of the
strict global-tree request, yet encoding returns success and appends output.
The Stop trait does not require repeated errors. Some learner helpers return
early and rely on a later caller poll, so a transient stop can disappear.
The animation request independently loses a one-poll stop at strict lossy
checkpoint two (`animation-stop-before.log`). The raw JPEG stop API instead
returns JpegParse at checkpoint one after its coefficient decoder reports
cancellation (`jpeg-stop-controls.log`); this is an error-classification defect,
not a successful output. A private latch retains the stop for still/animation requests and cancellable
JPEG transcodes. Public JPEG parsing translates the coefficient decoder's typed
cancellation directly. No-Stop requests retain None; no public signature changes.
Default/parallel/JPEG sweeps pass (request-stop-final.log, rc0, 82 seconds,
peak RSS 1.02 GiB, minimum available 21,379 MiB); strict library/test/example
lint and minimal std/convenience compile pass (extra-edge-stop-lint.log, rc0).
Direct JPEG parser/recompression controls pass with both decoders.
The exact independently committed source passes without the E1 repair
(request-stop-exact.log, rc0, 126 seconds; peak RSS 1.77 GiB, minimum available
20,680 MiB). Retained-binary profiles cover all listed stop adapters and typed
JPEG mapping; bypass mutations detect each original fault. These are selected
region/retention checks, not latency bounds or full parser/pipeline coverage.
[Contract and coverage scope](docs/CANCELLATION.md). The failing full run is retained in
`~/tmp/jxl144/extra-edge-final-coverage.log` (rc101); all eleven pixel checks
in that run pass. It is not an accepted coverage or whole-command pass.


### 2026-11-16: cancelled ANS accumulation built partial distributions (issue 144)

An immediate Stop on a one-token ANS build panicked during normalization:
partial zero counts reached the distribution builder. Chunked accumulation now
returns the observed cancellation through sequential/parallel map-reduce and
all three private Stop-aware builders. Ten modular call sites propagate the
error, including LZ77 candidate selection. Public non-Stop signatures stay
unchanged. Single/multiple groups, a chunk boundary and a transient one-poll
error are checked; unstopped histograms match direct accumulation. The exact
pinned-source commit passes the library suite, unchanged normal/strict byte locks,
divergence checks and strict library Clippy, including parallel accumulation.
Logs: `~/tmp/jxl144/ans-cancellation-exact.log` (rc0, 349 seconds,
peak RSS 1.85 GiB, minimum available 20,610 MiB) and
`ans-cancellation-exact-lint.log` (rc0). These are focused cancellation and
unchanged-output controls; they do not establish every caller's cancellation
latency or full encoder coverage.

### RESOLVED 2026-11-16: shifted modular extra samples at group edges (issue 144)

Both unsqueezed modular producers clipped color rectangles before shifting,
losing final native samples at odd edges. Shift-three channels also went into
AC groups instead of LF groups. The shared repair shifts the complete group
rectangle, partitions LF spatial channels and writes their local entropy
streams. Grayscale alpha/depth planes no longer enter RGB RCT/palette paths.
Pinned v0.12 rectangle vectors, marker/aligned-canvas decoder comparisons,
exact native 8/16-bit controls, real-image, packed/strided and supported-policy
checks pass. All four group sizes and actual one/two-worker paths participate.
CMYK controls check exact depth, not physical CMYK color accuracy. CLI layout
forwarding has its own change and controls.

The current pinned-source library, unchanged normal/strict/drift locks, minimal
feature pixel matrix and threaded route pass in
`~/tmp/jxl144/extra-edge-current-final-validation.log` (rc0, 599 seconds,
peak RSS 1.71 GiB, minimum available 20,807 MiB). Focused strict lint passes.
Selected coverage retains one extraction/error region and eight serializer
error returns unexecuted; allocator failure and malformed internal serializer
state were not injected. Existing ignores/byte expectations stay unchanged.
[Caller inventory, before failures, mutation checks and limits](docs/SHIFTED_EXTRA_CHANNELS.md).

### RESOLVED 2026-11-16: final ICC pairs, canonicalization and gray animation

Source admission and the shared header/ICC writer enforce the grayscale model
and selector/payload coupling. Canonicalization updates its derived selector;
lossy gray animation now selects the gray header. Streaming admission catches
model errors before CLI output creation and rechecks after attaching a profile.
Unmodified v0.12 CMS-backed API controls distinguish model errors that decoders
can render. Arbitrary non-gray profile bytes retain the opaque-codec contract.
[Actual paths, failing controls and limits](docs/COLOR_METADATA_CONTRACT.md).
Full ICC-content validation, H10 CMYK requirements and H4/H5 color mathematics
remain separate work. Existing expectations and scientific bounds are unchanged.


### RESOLVED 2026-11-16: impossible ICC tag counts became predictor commands

A 132-byte payload declaring one tag violated the ICC command output bound;
the primary Rust decoder refused it while djxl rendered it. The selector now
uses opaque coding for unsafe counts, preserving arbitrary payload acceptance,
exact ICC bytes, exact lossless samples and JPEG reconstruction. The existing
4 MiB level-selection fixture and every assertion remain unchanged. Unmodified
v0.12 shares the permissive predictor/inverse behavior, so independent E.4.4
preamble checks supply the conformance gate. The new selector's twelve regions
execute; unrelated ICC operations are not claimed exhaustively covered.
Owner decision on November 17 retains raw ICC acceptance. Pinned v0.12
public-setter controls reject malformed profiles through the default CMS;
its internal raw setter preserves the same bytes without parsing. The API
difference and independent codec-bound correction are intentional.
[Production paths, retained identities and limits](docs/COLOR_METADATA_CONTRACT.md).


### RESOLVED grammar 2026-11-16: XYB/Unknown color-description fields

The shared writer now uses enum coding, omits XYB's implicit white/transfer
fields, and includes Unknown primaries. Unmodified v0.12 component vectors
and independent complete-file/payload controls verify the field repair.
Corrected XYB streams render in djxl v0.12; pinned jxl-rs rejects the tag,
and both pinned decoders reject Unknown without ICC. Exact RGB control
pixels and identical lossless payloads do not constitute observed rendering
of those refused descriptions. Source-color/admission findings remain open.
[Measured routes and limitations](docs/COLOR_METADATA_CONTRACT.md).


### RESOLVED 2026-11-16: explicit ICC selector without payload

An explicit `ColorEncoding.want_icc` could promise an absent ICC stream.
Shared still/animation admission and the separate lossless streaming writer
now refuse that request; lossy streaming delegates to still admission.
Present-profile controls retain exact ICC bytes, render through the primary
Rust decoder and pinned djxl v0.12, and match streaming bytes across the
selected policies. Channel correspondence and profile structure remain open.
[Contract and exact scope](docs/COLOR_METADATA_CONTRACT.md).


### 2026-11-16: i686 reference subprocess admission

Run 43874324031 fails reference launches with ENOSYS (os error 38), including
a test-executable child. The checksum-pinned v0.12 tool works in local cross
controls with Rust 1.99.1 and 1.100.0, including a release test worker and the
same container image digest. The image runner defaults to native i686.
The paired control in run 43877137348 fails under the normal container policy
and succeeds with seccomp disabled, using the identical binary and image.
CI now scopes that setting to i686 execution; all library/decoder assertions
remain unchanged. The exact rejected syscall and full-suite remote verdict
remain separate from this policy isolation.


### 2026-11-16: issue 144 frame-header and GrayAlpha animation controls

The strict-mode 64x32 ReferenceOnly RGBA streams and identical 8x8 RGB
animation fail full rendering in jxl-rs 0.4.3 and djxl v0.12 before the repair.
The component oracle calls unmodified v0.12 FrameHeader code and distinguishes
the covering-crop fields. The layout matrix independently exposes missing
GrayAlpha metadata in a single-frame lossless animation. Shared grammar and
the existing GrayAlpha constructor correct these local reproductions.
[Path inventory and evidence](docs/FRAME_HEADER_CONTRACT.md) record the selected
mode/layout/entry interactions. Measured region coverage and default/minimal
feature matrices supplement the existing library, lock, divergence, animation
and auxiliary-frame checks. Remote qualification remains separate; the rest
of issue 144 remains open.

### RESOLVED 2026-11-05: concurrent version-bound update imported sibling lock drift

`e7523108` widened the archmage/magetypes bounds but also recorded mutable
local sibling dependencies in Cargo.lock, including a git beta archmage
universe. Its current-main lock fails `cargo metadata --locked` against the
frozen CI siblings. Resolving that exact pinned closure with the widened
manifests reproduces the previous lock byte for byte (SHA256
`e71fdbe9400fd3b8486a9f607ecbda8d3063e3df550b50650499470525b77f57`).
The corrected lock keeps the authorized version bounds. Frozen sweep inputs
and binaries are untouched. Metadata repair is verified; the broader checks
and remote CI retain their separate verdicts.


### 2026-11-05: fresh sweep PQ agreement and lossless effort findings

The ongoing frozen sweep has additional PQ near-black agreement failures;
[retained numerical controls](benchmarks/pq_agreement_2026-11-05.md) preserve
the unchanged 0.0200 bound, decoder pins and both libjxl builds. Source MAE
passes do not settle decoder agreement. Numerical attribution remains open
under decoder issue 73; the newer native precision flag does not close the
five retained streams; independent linear controls localize the split before
PQ transfer. The exact preceding arithmetic and precision contract remain open.

The nightly effort gate independently reproduces scan 6824's lossless
180557-byte e3 to 182641-byte e5 rise. Explicit tree learning produces
175842 bytes; the 28-control ablation isolates the automatic tree budgets,
without qualifying a replacement default. The gate's empty-corpus false
success is repaired, and its six-cell control retains the original failing
verdict. [Evidence and reproduction](benchmarks/nightly_failures_2026-11-05.md#remaining-lossless-effort-regression-and-gate-evidence-repair).


### 2026-11-05: nightly LZ77 child diagnostics and streaming timeout

[Nightly run 42066511463](https://github.com/imazen/jxl-encoder/actions/runs/42066511463)
passes the corrected checksum-pinned gate-image fetch, then fails the LZ77
keep-best `on` child. The parent previously printed only a runner-local path,
and the workflow did not upload that directory. The parent now includes the
failed child's full log and the always-run evidence upload includes both
LZ77 arms. Existing assertions and selection rules remain unchanged; this
repairs evidence retention. Local replay identifies the failing pre-encode
assertion: explicit faster-decoding tier 1 left the keep-best permission
enabled. The resolver now restricts it to tier zero, preserving the existing
assertion and adding tiers 2–4 to the refusal controls (`07e117f7`). The
complete 70-pair grid, strict corpus-enabled Clippy, 1,667 library tests and
all 69 hash/five strict/seven divergence checks pass unchanged. See the
[current investigation](benchmarks/nightly_failures_2026-11-05.md).

The separate streaming fuzz job exceeds its unchanged 60-second per-input
limit on an unmutated 512x259 RGB8 lossless effort-8 seed (seven-row chunks),
SHA256 `62102547b5d0582c8c563ca1983cb8b2cd4081cd0bca3deb6f16c9747a0fcc0f`.
The input is retained outside git. A stable direct replay shares the actual
fuzz entry, retains the JXL and also requires pinned djxl rendering. A timeout
alone does not establish incorrect pixels. Stable replay passes exact streaming
bytes and Rust pixels plus pinned djxl rendering: 2.26 seconds, 36,060 KiB
maximum RSS (`/usr/bin/time -v`). The build/replay wrapper passes, 346 seconds,
peak RSS 0.88 GiB, minimum available 45,659 MiB. GCC and Clang alone both
reproduce the instrumented timeout. Clang plus hardware POPCNT in libFuzzer's
C++ callbacks passes the original 16 seeds and 300-second mutation campaign:
42 executions, 20 added corpus units, slowest 53 seconds. Rust ASan/coverage,
all 499,904 counters, timeout, RSS cap and input-size limits stay unchanged.
The Linux x86 nightly job verifies the CPU flag before using that runtime.
The GitHub rerun still times out on that same unmutated input (77-second
slow unit, then a 67-second alarm); this local pass is insufficient. cc 1.9's
new automatic ASan forwarding also instruments the C++ fuzzer engine. A
wrapper scoped to pinned libfuzzer-sys 0.4.13 engine sources passes locally;
Rust and other dependency instrumentation remain unchanged. The rerun passes
the repaired LZ77 gate. Its separate 72-pair faster-decoding replay passes
every sample check in all three decoders; seven streams change bytes.
The scoped runtime campaign passes 52 executions with 30 added corpus units
and a 36-second slowest unit; all Rust sanitizer/coverage checks remain.
Remote confirmation is pending. The rerun reaches a separate lossless effort
failure on the 512-square Redouté crop: e3 180,557 bytes, e5 182,641. The
rate gate remains unchanged; local stream verification and attribution are
in progress. The final evidence upload now includes that effort table.


### RESOLVED 2026-11-05: nightly gate fetched raw originals for pinned SDR renders

Nightly run `41995258239` stopped before encoding because the NOAA 5308
fixture failed its existing SHA256. All five default hashes in
`scripts/hunt/fetch_imazen26_gate_files.sh` identify published PNG-v3 SDR
renders, while the default URL pointed at unprocessed originals. The source
URL now selects the matching `.sdr.png` object; local destination names,
all five expected hashes and explicit optional-manifest URLs are unchanged.
A fresh five-file download passes every checksum; shell syntax and the
hash/path preservation check pass. No fixture bytes or quality expectation
were replaced. Reproduce with `just gate-fixtures <new-corpus-dir>`.


### RESOLVED 2026-11-05: PQ DC quantization exceeded existing signal-fidelity bounds

Repair `dfec8f05` uses finer nearest DC quantization for PQ pixel input
outside strict parity, shared by still/streaming and animation. All 21
reported records and 76 additional paired cases pass with unchanged decoder
pins and tolerances. Existing HDR loop defaults are unchanged. The PQ
RGB16 ramp fingerprint changes 3189 to 5638 bytes; independent mean PQ
signal error improves from 0.0010578811 to 0.0009311982. The owner approved
that single expectation update in `a73137ac` on November 5. The complete
validation recipe passes, including all 69 hash checks.
All other hash checks, strict locks, drift checks and focused/broad lint
gates pass. [Complete evidence and tradeoffs](benchmarks/issue138_pq_dc_fix_2026-11-05.md).

### RESOLVED 2026-11-05: independent envelope parser lost extra-channel fields

The diagnostic parser omitted nondefault alpha association, spot-color and CFA
payloads, and its nonempty extra-channel name-length offsets were one too high.
A real float-alpha PQ header consequently reported a negative intensity instead
of 10000 nits. Conditional fields and name-length coding now match the wire;
the frozen issue-138 header fails before the repair and passes afterward. This
changes only diagnostic parsing, not encoder bytes or sweep quality thresholds.

### RESOLVED 2026-11-04: animation ignored request HDR loss dispatch and loop traces

Animation resolved HDR loss with `(layout, None)`, a stale assumption from
before request color encoding existed, and never copied `request.loop_trace`.
It now resolves the request encoding and shares the still-image private loop
budget policy: default HDR Auto/VDP2 skips the loop, explicit budgets and
Butteraugli retain their selection. Traces append in encoded frame order.
Thirty-six two-frame cases fail before repair through missing records and
HDR default/zero mismatches; afterward all 72 displayed frames decode fully
through Rust and djxl. Use djxl `--output_frames` with PFM for separate float
files; PNG may encode one APNG file with both frames.

All 48 still-image controls retain their pre-refactor bytes. Existing animation
and HDR tests, 122 selected unchanged locks/trace checks, 1,668 library tests,
strict focused lint and minimal std/convenience checks pass. Existing ignores
are unchanged. `~/tmp/jxl-animation-hdr-after.log`: rc0, 123 s, peak RSS 1.62 GiB.


### RESOLVED 2026-11-04: explicit HDR loop budgets were discarded; VDP2 packed rows used padded stride

The HDR VDP2 suppression now applies only when the iteration budget is unset.
Explicit budgets select the requested loop; zero and default HDR remain off.
The override regression failed all 16 explicit cases with zero recorded frames.
Enabling it exposed a pre-existing odd-width panic: VDP2 indexed the packed
reference using reconstruction padding. It now reads source rows at width and
reconstruction rows at their stride. Independent planar/packed comparisons cover
one-pixel axes and NaN padding; both that unit regression and a 259x17 encode
panic before repair. VDP2 traces now name the scorer correctly.

All 48 selected override/default streams render through Rust and djxl, and the
32 default/zero streams match the retained pre-fix bytes exactly. Eighteen
existing HDR integration tests, 82 selected unchanged locks/trace checks,
1,668 library tests, strict focused lint and minimal std/convenience checks pass.
Existing ignores and byte expectations remain unchanged. Full log:
`~/tmp/jxl-hdr-loop-after-stride.log`, rc0, 123 s, peak RSS 1.65 GiB.
This repairs explicit control and row handling; it does not qualify VDP2 as a
new default or establish issue-138 quality resolution.


### RESOLVED 2026-11-04: alternate-color gain-map bundle metadata consistency

The bundle serializer accepted nonzero versions and all ICC/`want_icc`
mismatches. Clause 9.11 requires version zero and matching ICC presence. Both
checks now run in `serialized_size` before allocation or reserved writes.
The color fields describe the reconstructed alternate image; docs are corrected.
All 15 invalid regression cases failed before repair; valid byte-layout checks
retain their field assertions with a matching ICC flag. HDR/JPEG library and
five gain-map reconstruction checks, 81 unchanged lock/drift checks and strict
HDR/JPEG library/integration Clippy pass. Existing ignores are unchanged.
`~/tmp/jxl-gainmap-bundle-after.log`: rc0, 163 s, peak RSS 1.73 GiB. This
validator does not parse compressed ICC contents or nested image structure.


### RESOLVED 2026-11-04: strict DC CfL post-scale cancellation crossed rounding boundaries

`requantize_dc_group` cancelled source-domain Y subtraction into a post-scale
constant and claimed f32 identity. Ten controls from unmodified v0.12 Quantizer
and QuantizeGradient objects distinguish five cases. Strict parity now keeps
`(B - quant_Y * (GetDcStep(Y) / mul)) * inv_B`; normal calibrated arithmetic
stays unchanged. Still, precomputed, animation and Butteraugli reconstruction
passes share the same helper. Both predictor modes, offset strides and padding
are checked. All 81 selected lock/drift checks, 1,667 library tests and strict
library/test Clippy pass with existing ignores and expectations unchanged.
`~/tmp/jxl-cfl-fix-check.log`: rc0, 85 s, run-heavy peak RSS 1.66 GiB.
Ten issue-138 PQ quality failures remained at this point; the November 5
finer-DC repair and approved fingerprint update resolve the original replay.


### RESOLVED 2026-11-04: secondary gain-map ICC altered gain-value interpretation

The private gain-map JPEG transcode now imports the primary's orientation
and ignores secondary ICC. Ordinary JPEG and pixel-header paths retain their
own profiles. The [Ultra HDR gain-map rule](https://developer.android.com/media/platform/hdr-image-format#gain_map_compression)
does not use a stored gain map's color profile. Previously its profile was
copied into the gain codestream, enabling a color transform of gain values.
The original secondary profile bytes remain in the outer JBRD tail.

All 32 regressions fail before repair. After repair, both sizes, conflicting
secondary tags and absent/invalid/valid primary EXIF pass with and without
primary Display P3: the primary ICC remains exact, gain pixels match cjxl's
profile-free reference, and both Rust/djxl reconstruct every original byte.
The full 1,152 orientation matrix, reconstruction/validity controls,
JPEG-enabled library suite, optional RGB8 HDR/ICC/shape controls, strict
JPEG lint and minimal JPEG build also pass. Log:
`~/tmp/jxl-gainmap-icc-after.log` (rc0, 199 s, peak RSS 1.74 GiB).
No public API, default quantization policy or tolerance changed.


### RESOLVED 2026-11-04: strict JPEG integration-test lint

The JPEG integration target now uses explicit error decomposition, a range
pattern and the established alignment predicate. Outcome diagnostics have an
explicit Debug implementation that reads every payload and retains the prior
derived formatting. No field, assertion, accepted/rejected fixture or warning
is removed. Strict JPEG library/test Clippy and fourteen reconstruction,
validity and typed-error checks pass (`~/tmp/jxl-jpeg-lint-check.log`, rc0,
60 s, peak RSS 1.09 GiB). The prior seven diagnostics remain recorded in
`~/tmp/jxl-gainmap-after.log`.


### RESOLVED 2026-11-04: gain-map EXIF overrode an absent/invalid primary tag

The gain-map side transcode always receives the primary's resolved native
orientation, including Identity when its EXIF is absent, invalid or truncated.
Previously that fallback imported the secondary JPEG's own EXIF and rotated
its gain map independently. The [Ultra HDR format rule](https://developer.android.com/media/platform/hdr-image-format#gain_map_compression)
requires matching primary orientation and ignores secondary orientation metadata.
No new orientation type or public API is introduced; original JPEG metadata
and tail bytes remain in JBRD unchanged.

The regression fails 224 of 1,152 cases before repair and passes every case
afterward: primary/secondary absent, tags 0–9 or truncated EXIF, both TIFF byte
orders independently, both image sizes, and conflicting XMP. All cases check
native headers, full Rust/djxl rendering, exact gain pixels against cjxl v0.12
with the independently chosen primary tag, and exact reconstruction through
Rust and djxl. The primary pixels stay unchanged. Existing JPEG library and
reconstruction/validity checks pass. Functional log:
`~/tmp/jxl-gainmap-after.log`; that encompassing command stops at seven
pre-existing strict JPEG-test lint diagnostics, repaired separately.


### RESOLVED 2026-11-04: optional subsampling silently discarded payload choices

All three optional RGB8 subsampling modes accepted additional depth channels
but omitted them. Their animation requests produced streams byte-identical
to Full444. Both new refusal regressions fail before repair, including all
three modes (`~/tmp/jxl-subsampled-shapes-before.log`). Additional channels
now return InvalidConfig in the subsampled still path; non-Full444 lossy
animation returns InvalidConfig at the shared request entry point used by
both legacy and request APIs. Full444 animation and supported RGB8 stills
retain their existing behavior. Public subsampling docs now describe the
implemented feature pair and these limitations rather than the old
signal-only stage.

The existing 72 HDR/nine ICC/48 shape cells, new refusal controls, 34
animation checks, 1,733 JPEG-enabled library tests and minimal JPEG build
pass. Strict focused Clippy passes too. Log:
`~/tmp/jxl-subsampled-shapes-after.log` (rc0, 96 s, peak RSS 1.73 GiB).


### 2026-11-04: native CI runner disk exhaustion

Run 41889610596's Linux native job 126783674073 ended with the runner's
`System.IO.IOException: No space left on device` while workspace tests were
in progress. Its test step has no failed-test verdict or downloadable job
log; the failure is recorded in the check-run annotations. The native job
configuration now disables incremental output and debug symbols in dev,
test and release artifacts, retaining optimization and assertion settings.
The native cache prefix changes with that configuration. Cross, coverage
and lint job profiles retain their existing settings. Verify a new complete
CI run; this configuration change is not itself a passing CI result.
Cargo's [profile debug setting](https://doc.rust-lang.org/cargo/reference/profiles.html#debug)
controls debug information separately from debug assertions.

The pinned local native-profile control passes the full workspace tests and
doctests, HDR/optional-subsampling checks and workspace all-target Clippy.
`RUST_TEST_THREADS=1` isolates local wall-clock gates: the initial parallel
run fails the unchanged lossy 10x bound at 22.45x, its isolated control passes
at 4.07x, and the same full workspace suite passes serially. The initial
failure remains in `~/tmp/jxl-ci-disk-check.log`; accepted control is
`~/tmp/jxl-ci-disk-check-serial.log` (rc0, 484 s, peak RSS 1.56 GiB).
This does not establish a speedup or quantify the CI disk saving.



### RESOLVED 2026-11-04: implicit tone-mapping peaks and binary16 underflow

Request/animation validation now receives the peak the writer will use:
explicit request, then metadata, then the existing path/color default. This
keeps the current lossless 255-nit default and lossy 255/1000/10000-nit
SDR/HLG/PQ defaults. Lossless streaming validates its actual peak too.
Previously `min_nits` with an unset peak was checked against 65504 instead:
SDR/HLG requests emitted headers the independent decoder rejects as invalid.
Positive peaks below binary16's smallest positive value serialized as zero.
API admission rejects that underflow; the header writer independently checks
all serialized tone fields before writing any bits, including internal callers.
No valid header bits, public API, quality threshold or default peak changes.

Rejection probes fail on the old code (`~/tmp/jxl-tone-before-2.log`) and pass
after repair. Thirty-six legal default/override streams parse the expected
peak/minimum and decode their first displayed frame through Rust and djxl
v0.12; implied PQ/HLG float cases do too. The smallest positive binary16 peak
remains accepted. Header tests cover invalid values with both compact-header
policies and require an untouched output writer. The existing 80-case PQ
signal check, optional metadata/shape matrix, JPEG-enabled library suite,
unchanged byte locks/divergence checks, strict focused lint and minimal JPEG
build pass (`~/tmp/jxl-tone-check.log`, rc0, 176 s, peak RSS 2.77 GiB).
The additional implied-HDR controls pass in `~/tmp/jxl-tone-implied.log`.


### RESOLVED 2026-11-04: optional subsampled RGB8 partial MCU grids

The RGB8 synthetic JPEG builder now completes each component's MCU grid:
visible coefficients are retained; fully invisible blocks copy the nearest
visible DC with zero AC. Previously 38 of 48 real-image shape/mode/color
cases panicked during AC collection. All 48 now fully render through the
primary Rust decoder and djxl v0.12 with matching dimensions and samples;
packed and strided requests produce identical bytes. Public coefficient
inputs with incomplete grids or zero sampling factors return typed errors.
The JPEG-enabled library suite, reconstruction conformance gate, twelve JBRD
validity checks, fifteen existing subsampling checks and focused strict
Clippy pass (`~/tmp/jxl-subsampled-grid-check.log`). Wrapper: rc=0, 158 s,
peak RSS 2.72 GiB. No existing expectation changed.

### RESOLVED 2026-11-04: optional subsampled RGB8 metadata forwarding

The synthetic pixel-coefficient path now supplies its RGB color encoding,
ICC, tone mapping and intrinsic size to the JPEG-shaped writer through a
private header override. Ordinary JPEG input retains its original ICC/EXIF
import and reconstruction path. Request tone overrides win over metadata;
unset PQ/HLG intensity targets use 10,000/1,000 nits. Source gamma is tagged;
incompatible gamma/color-space combinations fail explicitly. The request's
Stop and memory budget also reach coefficient coding. EXIF/XMP container
forwarding already existed and remains independent.

The 72 selected HDR cases cover all three subsampling modes, aligned/odd/
multi-group sizes, default/metadata/request intensity and tone overrides.
Every stream fully renders through Rust and djxl v0.12; djxl PQ/HLG samples
and Rust PQ samples stay within the fixed 0.005 source-signal bound. Rust HLG
output has the separately tracked Z1 discrepancy, so only full rendering is
claimed there. Nine Display P3 streams preserve exact ICC bytes and render in
both decoders. Gamma and incompatible-color controls pass. The original
48-cell shape matrix, minimal JPEG build and strict focused Clippy pass
(`~/tmp/jxl-subsampled-expanded-2.log`, rc=0, 16 s, peak RSS 1.12 GiB).
Library/JBRD/subsampling gates also pass with the metadata writer
(`~/tmp/jxl-subsampled-metadata-check-2.log`); that earlier encompassing
command fails only at the subsequently repaired collapsible-if lint.
CI explicitly exercises the optional feature pair through
`just subsampled-metadata-check`'s test targets.


### RESOLVED 2026-11-04: envelope parser misread floating-point exponent width

`scripts/jxl_bitstream_diff.py::bit_depth` read `exponent_bits` with U32
selector coding, while the writer and libjxl v0.12 use `1 + Bits(4)`.
On a real PQ F32 stream it reported exponent 34 and shifted every later
field, including a false 1.279-nit intensity. The frozen-header regression
fails before the repair and passes afterward with exponent 8, PQ, XYB and
10000-nit intensity. `just bitstream-parser-check` preserves the existing
reference-frame test too. This repairs diagnostic parsing, not pixels.

### 2026-11-04: perceptual-loop HDR scale and reference primaries

Confirmed by `metric_color_domain` before the repair: at 1000 nits the
reference `[0.1, 0.2, 0.3]` was compared with reconstruction
`[0.39222655, 0.78433686, 1.17631]`. With BT.2020 primaries the source
reference stayed unconverted while inverse XYB returned sRGB. The repair
normalizes reconstruction by `255 / intensity_target` and converts metric
references to sRGB after forward XYB. Callback tests and independent jxl-rs
and djxl pixel checks pass. Broad gates remain separate.
Default PQ/HLG disables the perceptual loop, so this finding does not explain
all remaining issue-138 quality failures. [Domain contract](docs/PERCEPTUAL_COLOR_DOMAIN.md).

### 2026-11-04: issue 138 current-main replay

The original dynamic-reference replay passed eight of 21 records; matching
cjxl's alpha and supported options raised that historical result to 11/21.
Fresh current-main `2118c352` replay against the checksum-pinned static
v0.12 reference passes 10/21: ten PQ quality failures plus cell 2965/28968's
cross-decoder agreement failure. The historical dynamic runtime still gives
11/21 with the same current encoder binary. Three retained encoder revisions
produce identical bytes for that extra cell, while the two reference PFMs
differ by 0.023304897360503674 at one blue sample. The new native precision
repair still exceeds the static-reference gate there. Numerical attribution
remains open in [decoder issue 73](https://github.com/imazen/zenjxl-decoder/issues/73).
No threshold or expected bytes changed. [Identities, exact values and
reproduction](benchmarks/issue138_replay_2026-11-04.md#current-main-replay-and-reference-output-split).
The matched-reference repair affects only the standalone test tool.

The sweep now checks float alpha too: in-range samples require exact f32
bits; the documented out-of-range f32 plane fallback requires the exact
clamped 16-bit sample codes. Non-finite decoder output is rejected before
clamping or mean-error reduction, including the reference scorer. Previously
float alpha was untested and a NaN mean could pass `error > bound`.

### RESOLVED 2026-10-19: Relative constructor header policy

CI caught four VarDCT byte-lock failures after the Relative constructor change:
the generic compact-header predicate also enabled compact serialization for
VarDCT's explicit long-form policy. The normal color writer opts in to the
spec-default fast path; an opted-out VarDCT writer stays long. Keep the four
existing hash expectations unchanged.

### RESOLVED 2026-10-19: minimal loop-trace feature build

The private trace mutation helpers compiled without their `butteraugli-loop`
callers, failing strict lint for `--no-default-features --features std,convenience`.
They now share the callers' feature gate. `just loop-trace-feature-check` checks
strict minimal and default library builds. No encoding choice changes.

### 2026-10-16: ship-gate CI source closure and ARM checks

The native research example's updated zensim/zenpredict dependencies require the
matching frozen sibling revisions and lockfile; resolving against mutable local
siblings did not verify CI's locked source closure. The corrected closure passes
local locked metadata and strict native Clippy (`5c18e3b6`). CI then exposed
remaining ARM-only deprecated token constructors and a bundled libpng preprocessor
include path: pinned libjxl v0.12's placeholder ZLIB_INCLUDE_DIR propagated to
FindZLIB instead of the source/generated header directories. Keep all existing
warnings-as-errors and reference-tool requirements. ARM constructor and Windows
reference-build repairs are under verification; do not infer remote success from
an x86 build.


### 2026-09-26: RD gate evidence repair and #114 reproduction

The distance gate previously passed empty runs, incomplete/duplicate ladders
and non-finite scores. Three regression tests fail before the repair; the
corrected gate also refuses skipped inputs and failed reference/decoder work,
retains streams/source crops/diffmaps and preserves existing outputs. Both
streams fully render through jxl-rs and djxl before scoring is accepted.
Thresholds and the known-violation allowlist are unchanged.
[Current six-cell evidence](benchmarks/rd_known_2026-09-26.md): two historical
comparisons exceed both thresholds; the document d3→3.25 comparison still
inverts both metrics but falls below the 2% Butteraugli tolerance. Do not call
it fixed. Historical source hashes are absent, so identical input bytes across
dates are not established. Time ratios remain diagnostics with unequal scopes.


### 2026-09-24: ISO JPEG gain-map container integration (#122)

[PROVEN] The original 259x133 pixel-parity failure was caused by JPEG CfL
maximum-tie selection, corrected separately in `d6bbdda2` (see Resolved Bugs).
Both 64x32 and 259x133 real frymire crops now expose the secondary JPEG as a
`jhgm` codestream, preserve its exact ISO 21496-1 rational metadata, match
cjxl v0.12's rendered gain-map pixels, and reconstruct the complete original
JPEG through Rust and djxl. The primary codestream's pixels are unchanged.

The private tail scanner recognizes secondary images by their own ISO APP2
metadata. Version-only signals and unrelated trailers stay opaque; malformed,
duplicate, truncated, or multiple identified gain maps fail explicitly. The
same caller pixel limit, memory budget, cancellation and effort reach the
secondary transcode. Reserved bundle serialization avoids a payload copy;
no public API or new encoding strategy is introduced. XMP-only gain maps
remain opaque JBRD tail data; this increment targets the ISO-tagged camera
originals in #122. The 33-file SHA-bound corpus gate is
`just jpeg-gainmap-corpus-check <label> <corpus>`. All 33 originals pass at
effort 3 with exact gain-map pixel equality against cjxl/djxl v0.12, full
jxl-rs rendering, unchanged primary pixels and byte-exact JPEG reconstruction
through both Rust and djxl. Results: `benchmarks/jpeg_gainmap_2026-09-24.tsv`;
private originals and artifacts remain outside git under `~/tmp/jxl-backlog/`.
The JPEG-enabled library suite passes 1,665 tests (31 existing ignores).
All 75 normal/strict lock and divergence checks, 1,618 default library tests,
and both real-image RD regressions pass unchanged. Strict workspace Clippy
retains the baseline library diagnostics; warning-mode JPEG library/test
Clippy finishes with no diagnostics in the new gain-map code or bundle helper.
The newly enabled HDR test exposed a constant-chunk iteration lint; that test
now uses fixed arrays with unchanged input values and assertions. All 12 HDR
unit tests pass; the `46dca8bd` commit message mistakenly says 16.

### 2026-09-24: JPEG feature build regression after strict tree refactoring

[PROVEN] `cargo test --features jpeg-reencoding` at `0ca49f00` fails
before tests run: `write_jpeg_transcode_context_tree` lost its entropy-builder
import and JPEG's WP-tree caller omitted the new `libjxl_root_split` argument.
The compile repair qualifies the existing builder and passes `false`, keeping
the historical JPEG root split. The earlier issue #121 duplicate `limits`
declarations are already absent on this branch; these are separate failures.
The minimal `std,jpeg-reencoding` check passes, and the JBRD gate reconstructs
47 fixtures exactly while cleanly rejecting six unsupported fixtures. CI now
checks that feature combination and the reconstruction gate on Linux.

### 2026-09-24: W45-RECON cleanup coverage findings (behavior unchanged)

[RESOLVED 2026-09-24, W45-RECON part 24] At `f4bfa242`, e8+
ChannelCompact applied unconditionally. It now compares the candidate image,
including palette metadata and earlier accepted transforms, with the original
whole-image EstimateCost. Rejection restores samples in place inside the same
Global stream; it is not a private-writer fallback. The strict estimator uses
the reference's HybridUint conversion, separate integer/fractional entropy
sums and the strict learner's canonical AVX2 reduction order. All 96 integer
costs match an oracle calling unmodified libjxl v0.12 on this ARM64 host.
`scripts/libjxl_estimate_cost_oracle/` carries the generator and goldens.
`strict_palette_cost_reverts_and_keeps_candidates` pins both decisions and the
original-baseline rule across multiple extra channels. No normal strategy,
EPF dispatch, gate default or public API changes. Six real RGB-plus-alpha
cells (64×32/259×133, efforts 7–9) preserve every alpha value through
jxl-rs and djxl v0.12. Validation passes 75 lock/drift checks, 1,618 library
tests and both real-image RD regressions. Clippy diagnostics match the parent.

[RESOLVED 2026-09-24, W45-RECON part 23] Small progressive RGBA
frames prepared a global extra-channel stream but emitted an empty global
section. The real frymire 64x32/e4/two-pass regression fails before the fix
with jxl-rs `SectionTooShort`. LfGlobal assembly now serves both TOC layouts;
globally coded extras are excluded from HF-group writes. The regression
`progressive_extras_preserve_alpha_in_both_decoders` fully decodes single-
and multi-group crops in jxl-rs and djxl and checks every alpha sample.
Validation: 24 real-image cells pass, alongside unchanged 63 normal locks,
5 strict byte-lock tests, 7 drift tests, 1,615 library tests and both RD
regression tests. Clippy retains the same 26 baseline diagnostics.
The earlier multi-group/downshifted-extras concern is currently unreachable
through the lossy API, which explicitly rejects `dim_shift > 0`.

The cleanup preserved both predicates; part 23 fixes the emission mismatch. The single extras gate remains in
`gate_registry.rs`, consumed through `api.rs` and `EffortProfile`;
`ac_meta_libjxl_tree` remains a structural dependency because it selects
the merged exact tree at e8+. Removing that check changes custom gate
combinations. No third strategy or probe encoding route was introduced.
The two tree-prefix wrappers already share one implementation. Meta channels
retain the paired `u32::MAX` shift sentinel; sample collection's hshift test
is unchanged. All nine EPF passthrough sites retain exactly
`is == 0.0 || is < K_MIN_SIGMA` (eight SIMD sites, one VarDCT step-0 site).

### 2026-09-10: the d=1 effort ladder is poorly calibrated -- e4 is free, e7 is dominated by e5

[MEASURED] 10 stratified images, 512^2, lossy d=1.0, min of 3 reps
(`benchmarks/effort_ladder_d1_2026-09-10.{tsv,meta}`):

| e | bytes vs e3 | mean ssim2 | wall vs e3 |
|---|---|---|---|
| 3 | 1.0000 | 88.428 | 1.00x |
| **4** | **0.9972** | **88.428** | **1.06x** |
| 5 | 0.9860 | 88.040 | 4.77x |
| 7 | 0.9892 | 88.059 | 7.37x |
| 9 | 0.8957 | 87.060 | 30.22x |

Two things worth acting on:

- **e4 STRICTLY DOMINATES e3, and the mechanism explains why it is free.** It is
  0.28 % smaller at IDENTICAL mean SSIM2 for ~5 % more wall. The SSIM2 delta is
  exactly **+0.0000** at both d=1 and d=4 and at both 512^2 and 1024^2, which is
  the tell: e4 = e3 + `custom_orders` (gated `effort >= 4`), and custom
  coefficient orders change only how the SAME quantised coefficients are entropy
  coded. Decoded pixels are bit-identical; only the byte count moves. Lossless is
  unaffected (e4/e3 = 1.0000) because `custom_orders` is VarDCT-only.
  **But "dominated" is the wrong word once TIME is counted**: e3 is ~5 % faster,
  so on the three axes that matter (bytes, quality, wall) e3 is the cheaper
  point and e4 is the smaller one. 0.28 % bytes for 5 % wall is a real trade at
  the fast end of the ladder, not a free upgrade -- an earlier version of this
  entry called e3 dominated, which overstates it.
- **e7 is dominated by e5 at d=1**: MORE bytes (0.9892 vs 0.9860) at the same
  quality for 1.5x the wall. The margin is 0.32 %, just under the effort gate's
  0.5 % slack, which is why the gate does not flag it -- worth knowing the slack
  hides an inefficiency of that size.

**The e5-e7 cost is NOT in entropy coding.** `__JXL_ENC_PHASE_TIMING=1` (needs
the `__env_var_diagnostics` feature, NOT `profile-phases`) shows
`encode_two_pass` essentially identical at e5 and e7 -- tok_dc 0.0, co 0.7-1.0,
bcm 0.0, ac_tok 0.5-0.6, lz77 0.0, build_codes 3.1-3.7, pass2_write 1.5-1.8 ms
at both. The time is entirely in pre-entropy analysis (the e>=7 additions:
patches, tree_learning, try_dct64, chromacity_adjustment).

**Across distances (same 10 images, d in {0.5,1,2,4,8},
`benchmarks/effort_ladder_by_distance_2026-09-10.tsv`)**: e4 is ~0.3 % smaller
at identical SSIM2 for ~1.05x wall at EVERY distance -- free everywhere. e5 is
strictly bad at d=0.5 (+0.83 % bytes, -0.03 ssim2, 3.5x wall) and clearly good
from d=2 up (-1.6 % to -11 % bytes). And **e7 returns MORE bytes than e5 at four
of five distances** while sitting within +/-0.4 SSIM2, for about twice the wall.

**BUT that last one is SIZE-DEPENDENT, and a 512-crop-only read overstates it.**
Re-measured at 1024^2 (`benchmarks/effort_ladder_1024_2026-09-10.tsv`, 5 images):

| size | d | e7/e5 bytes | e7 - e5 ssim2 | wall |
|---|---|---|---|---|
| 512^2 | 1..8 | 1.000-1.007 | +/-0.4 | ~2x |
| 1024^2 | 1 | 0.9983 | +0.024 | 2.48x |
| 1024^2 | 4 | 1.0087 | **+0.783** | 2.81x |

At 1024^2 d=4 e7 buys real quality (+0.78 SSIM2 for +0.87 % bytes) that it does
NOT buy at 512^2. So **do not conclude "e7 does not earn its cost" from
512-crop data** -- the e7 features (patches, tree_learning, try_dct64,
chromacity_adjustment) have more to work with as size grows, which is consistent
with the T3 sectioned work having been measured at 3840x2160.

**CAVEAT, the same one this repo has been bitten by before**: these are matched
DISTANCE. "Higher effort scores lower" is not by itself an RD loss -- e9 is
10.4 % smaller at d=1, so it may simply sit at a lower-rate point on the curve.
Only a matched-QUALITY comparison can settle that, and none of these grids do
one.

### 2026-09-10: where we actually sit against cjxl, by distance band (660-cell census)

Matched-DISTANCE comparison over the 660-cell census (16 stratified images, e5
and e8, 22 distances). Read the two efforts differently -- they are at different
points on the curve, not better and worse:

| band | e5 bytes ours/cjxl | e5 we score higher | e8 bytes | e8 we score higher |
|---|---|---|---|---|
| d <= 1 | 0.996 | **74/75** | 0.910 | 14/75 |
| 1 < d <= 4 | 0.996 | **165/165** | 0.848 | 12/165 |
| 4 < d <= 10 | 0.983 | 55/60 | 0.788 | 6/60 |
| d > 10 | 0.893 | 19/30 | 0.773 | 17/30 |

**At e5 we PARETO-DOMINATE cjxl** -- smaller AND higher-scoring on essentially
every cell, 165/165 in the mid band. That is a clean win.

**At e8 do NOT read "we score lower" as a loss.** We are 15-23 % smaller at the
same requested distance, i.e. sitting at a lower-rate point on the curve.
Matched-distance byte ratios cannot settle that; only a matched-QUALITY
comparison can, and this census does not do one. This repo has made that mistake
before (see the HDR and screenshot entries), so the census tooling deliberately
reports both columns rather than a single "ratio".

The one corroborated census violation lives in the extreme band: on
`2400_textures` at e5, d 12 -> 15 inverts on both oracles, and at d >= 12 our
BYTES are non-monotone too (2,940 -> 2,972 at d 12 -> 14; 2,531 -> 2,818 at
15 -> 17 on a 512 crop). cjxl is monotone and smaller through the same points
(52.92 -> 48.85 SSIM2, 2,644 -> 2,196 B), so the extreme-distance instability on
that content is OURS.

### 2026-09-10: CI was red for ~10 commits -- the local sibling lock drift reached the release lock

[PROVEN] Every CI job (x64/aarch64 clippy, Linux/macOS/Windows-ARM builds, both
WASM targets, coverage) failed with

    error: cannot update the lock file ... because --locked was passed

from `587778f7` onward; `87f6aec7` immediately before it was green. **Cause: that
commit put the LOCAL SIBLING RESOLUTION DRIFT into `Cargo.lock`**, moving
`zenforks-cubecl` from rev `9084240103f9` to `92e4a157e160`. The net diff
between the green lock and the red one was ONLY that rev (29 source lines plus
two feature entries that follow from it).

This is the drift this file already warns about -- "not applied to the release
lock ... build validation must use the pinned closure" -- arriving by the exact
route the warning anticipates. CI resolves the sibling path-dependencies at
their committed state, which needs `9084240103f9`; a developer machine with
sibling WIP resolves `92e4a157e160`. Committing the latter makes the lock
unsatisfiable under `--locked` everywhere else. Fixed in `13eae858` by restoring
the lock to its `87f6aec7` content.

**THE TRAP, and it is easy to fall into: running ANY cargo command on a machine
with sibling WIP rewrites `Cargo.lock` straight back to the drifted rev.** The
restore has to be the LAST step before committing. My first attempt at this fix
was silently undone by the `cargo build` I ran to verify it -- `jj diff` then
showed zero changes and the "fix" would have been an empty commit.

September 24 recurrence: `e31488a8` again contains the local `92e4a157`
resolution, and a fresh CI source export refuses `--locked`. Regenerate the
lock against `.github/sibling-revisions.tsv` using the clean-source exporter,
then validate with that export's manifest. Do not blindly restore an old lock
after changing pins: the matching Zensim refinement revision also requires
its pinned `zenresize` and `zenblend` dependencies. The corrected closure
uses CubeCL `90842401`; Cargo against unrelated local sibling state can
reintroduce the drift. Both cleanup recipes now accept the exported manifest.

**Related process note:** the run for the fix itself came back `cancelled`
because the next push superseded it. Per the existing cancellation warning in
this file, a cancelled run is an ABSENCE of a verdict -- do not read it as a
pass, and re-check the head commit's own run.

### 2026-09-10: RD gate corrected twice, and the hard contract is nearly MET (1 violation / 660 cells)

Two corrections to the design-D gate shipped a day earlier, both found by
measuring the gate against itself, both producing wrong verdicts in OPPOSITE
directions:

1. **SSIM2 alone is not a reliable ORDERING oracle near its ceiling.** At
   d = 0.25..0.6 on two images SSIM2 jitters +/-1-2 points with no trend (91.9,
   91.7, 91.3, **93.0**, 91.3, 92.3) while butteraugli over the same cells is
   smooth and monotone (0.316 -> 0.613). A hard violation now requires **BOTH**
   oracles to agree; single-metric inversions are advisories. All four
   previously "hard" cliff-set violations demote to SSIM2-only -- butteraugli
   says every one is correctly ordered.
2. **The ladder was too coarse to see the real bug.** It jumped 3.0 -> 3.5 and
   missed a CORROBORATED inversion at 3.0 -> 3.25 that `d3_dip_probe` had
   already found. Added 2.25 / 2.75 / 3.25.

**Census with the corrected gate: 660 cells (16 stratified images x e5/e8 x 22
distances) yield exactly ONE corroborated IQA violation** --
`2400_textures e5, d 12 -> 15: ssim2 52.700 -> 53.994 AND bfly 6.8020 -> 6.3303`,
in the SSIM2 ~53 regime. Plus 2 on 5058 e8 from the cliff set (d 2.25 -> 2.5 and
d 3.0 -> 3.25). **Three known corroborated violations in total.** Advisories: 1
SSIM2-only, 9 butteraugli-only, 37 byte inversions (5 at filter boundaries).

So the hard contract the owner set -- IQA monotonicity -- is very nearly met
already, and design C's remaining target is three specific cells on
document/texture content, not a systemic rebuild. Weigh that against the fact
that the two prior loop controllers were rejected for regressing matched-quality
screenshot bytes: the cost of a general fix is known to be high and the
remaining benefit is now measured to be small.

Data: `benchmarks/rd_monotonicity_census_2026-09-10.{tsv,meta}`.

### 2026-09-10: design C diagnosis -- the IQA violations are the LOOP's stopping rule, not the seed

[PROVEN] Ran the hard IQA violations from design D's gate to ground with
`examples/d3_dip_probe.rs`. Five findings, in the order they change the picture:

**1. It is OURS, not inherited.** On 5058 e8 our ladder dips at d=3.0
(SSIM2 86.655) between 89.403 at d=2.5 and 88.359 at d=3.25, while **cjxl v0.12
is monotone through the same points** (89.650 / 89.326 / 88.342). Contrast with
the design-B finding, where the e4->e5 domination WAS inherited -- ask this
question first, the answer differs per bug.

**2. It is not a metric artifact.** Butteraugli -- the metric the loop actually
optimises -- inverts at the same place: d=3.0 delivers **2.7128** while d=3.25
delivers **2.4520**, i.e. the coarser request gets better quality with FEWER
bytes (37,972 vs 39,322). Both oracles agree, so this is a real efficiency
failure, not SSIM2 disagreeing with butteraugli.

**3. It is not dot detection**, despite `kMinButteraugliForDots` gating at
exactly `distance >= 3.0`. Output is byte-identical with `with_dot_detection`
on and off on this image (the "no text-like patches" precondition excludes it).
The coincidence of thresholds is a red herring.

**4. It is not under-convergence, and TWO SEPARATE non-monotonicities are in
play** -- printing both metrics per iteration count is what separated them, and
a butteraugli-only read had me briefly reporting this wrong:

| 5058 e8 | it=0 (no loop) | converged (it>=2) |
|---|---|---|
| butteraugli | **monotone** 1.841 / 1.857 / 2.100 / 2.165 / 2.326 | **NOT** (d3.0 = 2.713 > d3.25 = 2.452) |
| SSIM2 | **NOT** 90.6 / 87.8 / 87.5 / 89.7 / 89.4 | **NOT** 89.4 / 86.7 / 86.7 / 88.4 / 88.2 |

So the **SSIM2 dip at d=2.75-3.0 PREDATES the loop** -- it is in the base
quantisation, not the loop -- while the **loop additionally breaks butteraugli
monotonicity**, on the very metric it optimises. Any fix has to address both;
fixing the loop alone would leave the SSIM2 dip standing.

Other convergence facts from the same sweep: 5058 converges by **it=2**
(it=2..6 byte-identical); on 9291 and a photo the loop is a net FIX (it=0
non-monotone, converged monotone); 9291 needs **it=3** at d=2.75 (it=2 gives
3.233, it=3 gives 2.872) while **e8 defaults to 2** (libjxl's
`kDefaultButteraugliIters=2`; e9/e10 get 4). So the loop helps on some content
and hurts on other, and e8's budget is occasionally short of convergence.

**5. The flagged violations are EFFORT-INDEPENDENT.** The same four fire with
identical numbers at e8 (2 iters) and e9 (4 iters), so they are not the
iteration budget -- they are the stopping rule delivering inconsistent quality
relative to target across distances.

**Two cells are simply inefficient operating points**, strictly worse than their
coarser neighbours on BOTH axes: 5058 d=0.4 (58,862 B / 92.589) vs d=0.5
(56,670 B / **92.924**), and d=12 (22,048 B / 68.139) vs d=15 (20,249 B /
**69.311**). Spending more to deliver less is never right regardless of contract.

**Aside worth keeping: at d >= 10 we are enormously better than cjxl on this
document** -- ours 77.99 / 68.14 / 69.31 SSIM2 against cjxl's 22.17 / 21.61 /
20.79 -- because cjxl auto-resamples there and we do not (the never-resample
default). That is the #101 resampling verdict showing up as a quality cliff in
the reference, and it is a reason not to re-enable auto-resampling.

**Scope check -- the violations are CONTENT-SPECIFIC, not systemic.** Running
the same it=0/converged ladder at 512^2 over a photo, a landscape, a web
screenshot and the 9291 product shot: **SSIM2 is monotone at it=0 AND converged
in all four**. The it=0 SSIM2 dip is specific to 5058 (a grayscale document
scan) at 1024^2. That matches design D's corpus result -- the 4-image
photographic grid was IQA-clean over 304 cells -- so the hard-contract failures
live on document/graphics content, not in the general photo path. Butteraugli
non-monotonicity at it=0 is more widespread (it shows on the car photo too).

**Do NOT reopen the rejected loop controllers on this evidence.** Two prior
attempts are preserved on `rejected/issue103-full-distance-feedback` and
`rejected/issue103-coordinate-control`; both improved distance accuracy and both
**failed the matched-quality screenshot RD gate** ("three of thirteen firing
cells reach the requested band; matched-quality screenshot losses remain").
Nothing measured here suggests that gate would now pass -- and since the
violations are concentrated on exactly the document/graphics content those
controllers regressed, the risk is if anything higher. New evidence must include
the screenshot RD gate passing, not just better targeting.

**Status: diagnosis, not a fix.** The fix is design C proper -- make the loop
converge to the requested target consistently rather than stopping at whatever
quality its rule admits. Data: `benchmarks/rd_monotonicity_knowncliffs_2026-09-09.tsv`,
probe `examples/d3_dip_probe.rs`.

### 2026-09-10: LZ77 keep-best (design A) -- lossless-only, and the lossy win was SYNTHETIC-ONLY

Historical implementation and measurements below. The September 27 production
selector supersedes this standalone comparator; its own evidence and coverage
are in [the current report](benchmarks/lz77_keep_best_2026-09-27.md). These older
rate/time numbers do not measure the replacement.

[PROVEN] `JXL_LZ77_KEEP_BEST=1` replaces the estimator threshold
(`bit_decrease > total_symbols*0.2 + 16`) with a real clustered-ANS coded-size
comparison -- both candidates built and written through production's writers,
smaller wins. Opt-in; default byte-identical (68/68 hash locks, 5/5 byte locks).

| content | path | bytes on/off | best cell | wall |
|---|---|---|---|---|
| **real graphics** | **lossless e8/e9** | **0.9934-0.9946** | **0.928** | +10 % |
| real graphics | lossy e9 | **1.0037 (worse)** | 1.0000 | +13 % |
| synthetic line-art | lossy e9 | 0.944 | -- | +172 % |
| photos | either | 1.0000 | -- | +8 % |

**The lossy result INVERTS between synthetic and real content** -- 0.944 on the
synthetic float line-art set, 1.0037 on real screenshots/plots/clipart/patents.
Had the real-graphics arm not been run, this would have shipped as a 5.6 % lossy
win that does not exist. This is the no-synthetic-only rule paying for itself;
run the real arm before concluding.

**Recommendation: lossless at high effort only** (0.5-0.7 % mean, up to 7.2 % on
the best cell, ~10 % wall). **Do not enable on the lossy path at any effort.**
Not flipped by default -- 8 images is not a corpus for a byte-moving change.

Two caveats that must travel with it. (1) Keep-best **disables the sound
early-out**, because that bail's proof is derived from the threshold keep-best
removes; the ~73 % of streams it discards nearly free are then evaluated in
full, which is most of the +10 % wall. (2) The comparison runs in a STANDALONE
context (`total_pixel_hint: None`, per-stream clustering) while production
builds with the real hint and may group differently -- the +0.22 % on one
photo-lossless cell and the +0.37 % on real-graphics lossy are that gap, not
noise. Data: `benchmarks/lz77_keep_best_2026-09-10.{tsv,meta}`.

### 2026-09-10: e5 is strictly DOMINATED by e4 at d=1 on photos -- and libjxl does it too (design B)

[PROVEN] The new effort-envelope gate (`examples/effort_monotonicity_gate.rs`,
design B of the RD RFC) found 2 cells where **e5 is worse than e3/e4 on BOTH
axes** at d=1 -- more bytes AND lower SSIM2, which no effort level should ever
be. Data: `benchmarks/effort_monotonicity_2026-09-10.tsv`.

**e4 is the strict optimum of the low ladder**, matching e3's quality for fewer
bytes (car 31,664 B @ 88.954 vs e3 32,128 @ 88.954; food 17,254 @ 91.617 vs
17,338 @ 91.617). The whole regression is the **e4 -> e5 step**.

**Mechanism, isolated with `examples/e3_e5_domination_probe.rs`** -- it splits
in two, and only one half is about quality:
- **Gaborish costs ~1-1.3 SSIM2 points.** Disabling it at e5 lifts the car
  87.777 -> 88.736 and the food 90.872 -> **92.201**.
- **The AC-strategy search spends the bytes.** Even with gaborish off, e5 uses
  36,472 B against e4's 31,664.
`adaptive_gaborish` does NOT recover it (87.175 / 90.685 -- slightly worse than
plain e5), so that is not the lever.

**[PROVEN] It is INHERITED, not ours.** cjxl v0.12 on the same crop, same
distance, shows the same domination: food e4 16,256 B/90.769 -> e5 19,180
B/90.198 (+18 % bytes, -0.57 SSIM2); car e4 30,938/88.308 -> e5 34,046/87.237
(+10 %, -1.07). So this is not a porting defect and **Libjxl mode must keep it**
to stay faithful. It is a legitimate zen-mode divergence candidate under the
owner's "zen mode should fix the cliffs" directive.

**Now measured against BOTH metrics (2026-09-10), and the answer splits:**

| 512^2, d=1 | bytes | ssim2 | butteraugli |
|---|---|---|---|
| food e3 | 17,338 | 91.617 | 0.8420 |
| food e4 | 17,254 | 91.617 | **0.8420** |
| food e5 | 20,229 | 90.872 | 0.9066 |
| food e5, gaborish OFF | 20,687 | **92.201** | **1.0584** |
| nature e5 | 52,023 | 89.001 | 1.1474 |
| nature e5, gaborish OFF | 54,196 | **90.397** | **1.0181** |

- **The e5 domination is CORROBORATED by butteraugli on food**: e5 is worse than
  e3 on all THREE axes -- more bytes, lower SSIM2 AND higher butteraugli. The
  original finding used SSIM2 alone; it survives the second oracle.
- **"Gaborish costs quality" is CONTENT-DEPENDENT, not general.** On food,
  disabling it improves SSIM2 (+1.33) while WORSENING butteraugli (+0.15) -- a
  genuine metric disagreement, and gaborish is doing the job it was calibrated
  for (EX-J13/W20-1/W25-1, a 480-cell butteraugli bench). On nature, disabling
  it improves BOTH (+1.40 SSIM2, -0.13 butteraugli) at +4 % bytes. So do not
  generalise either way from one image.
- **e4 has butteraugli IDENTICAL to e3** (0.8420 and 0.9102 to four decimals),
  independently confirming that `custom_orders` leaves decoded pixels
  bit-identical and only moves bytes.

**Do NOT "fix" this by re-gating `ac_strategy_enabled`/`try_dct16`/`try_dct32`
from `effort >= 5` to `>= 6`** -- that just renames e5 to e4. The measured shape
says the AC search does not pay at d=1 but clearly does at d=4 (e5 -> e7 trades
of +2.47 and +3.32 SSIM2 for ~2 % bytes on the same corpus), so any fix is
distance-dependent, which makes it a keep-best (design A) evaluated per effort,
exactly as the owner scoped it.

Grading note worth keeping: the gate's first draft flagged any byte rise where
quality merely failed to fall, which mislabels genuine Pareto TRADES as
regressions -- it produced 5 false positives before being tightened to strict
domination (worse on BOTH axes). Trades are now recorded as advisories.

### 2026-09-09: the RD contract is IQA-monotonicity; bytes are advisory (#113/#114)

Owner decision: **"byte monotonicity is a great-to-have, iqa monotonicity is the
key"**, with mimic-libjxl mode staying faithful and zen mode fixing the cliffs.
The gate `examples/rd_monotonicity_gate.rs` (`just rd-monotonicity`) enforces
exactly that: delivered SSIM2 must be non-increasing as the requested distance
coarsens, **everywhere including filter boundaries** (hard, exits non-zero);
byte inversions are reported and never fail.

**[PROVEN] The measured split is the opposite of what was predicted, and it
simplifies the work.** An earlier draft assumed filter boundaries would be where
IQA monotonicity breaks. On the #103 cliff images at e8:

| | within-regime | at filter boundary |
|---|---|---|
| IQA inversions (hard) | **4 of 4** | **0** |
| byte inversions (advisory) | 0 | all |

So the boundary costs BYTES (5058 e8: 56,670 → 66,266 B at d 0.5 → 0.6, the
crossing libjxl v0.12 is also non-monotone at) but never quality ordering. Every
hard violation is a within-regime **targeting** bug. Consequence: design C
(distance as a target, not a seed) covers the entire hard contract, and the
filter-gating question sits wholly inside the deprioritised advisory half — do
NOT redesign filter gating to chase the key contract.

Photographic grid (4 images × e{3,5,7,9} × 19 distances = 304 cells): IQA clean,
2 advisory byte inversions, both at boundaries.

**Per-effort wall is now baselined and tracked against cjxl** (owner asked for
both): e3 **0.714**, e5 **1.827**, e7 **2.541**, e9 1.062 ours/cjxl; stable
against baseline at 0.996–1.006. **e7 at 2.54× is the standout** — e3 is faster
than cjxl and e9 is near parity, so the gap is specifically the e5–e7 band.

Oracle traps: `fast-ssim2` is PINNED at 0.7.1 (0.8.2 moves every score, 0 of 84
cells bit-identical, so a bump silently rebases this gate), and both sides must
be fed **sRGB, not linear** — `compute_ssimulacra2` linearises internally.
Full contract, designs A–C and the per-effort keep-best constraint:
[docs/RFC_RD_MONOTONICITY.md](docs/RFC_RD_MONOTONICITY.md).

### RESOLVED 2026-09-09 (2 of 3): `encode_planar_int` admits AFTER allocating, and sizes admission against a 16-bit layout (#95 chunk 4)

[PROVEN by reading + probe `examples/planar_admission_probe.rs`] Three gaps in
the wide-integer entry point, all in #95's un-started chunk 4:

1. **Allocation precedes admission.** `encode_planar_int` calls
   `ModularImage::from_planar_int` -- which materialises every channel -- then
   builds the encoder and sets `enc.input_admitted = true` **by hand**,
   skipping the push-time admission that the 2026-09-08 streaming fix added
   precisely to stop allocate-then-check. `finish_inner` does still run
   `encode_preflight_with_sectioned`, so there IS a cap; it just applies after
   the whole image exists.
2. **The admission is sized against a BORROWED 16-bit layout.** The path
   deliberately borrows `Rgb16`/`Gray16` "so the pre-flight has something to
   size against", and `finish_inner` passes `self.layout.bytes_per_pixel()`.
   Measured at 2048x2048 RGB 31-bit: real input planes **50,331,648 B** vs the
   admission's input term **25,165,824 B** -- a clean **2x under-count**.
   `api.rs` already guards the tree-learning lift against this same borrowed-
   layout hazard (see the `planar_bits.is_none()` check); the memory estimate
   is not guarded.
3. **Callers cannot tighten this path.** `LosslessConfig` exposes no
   `with_limits` (lossless limits arrive via `EncodeRequest`), and
   `encode_planar_int` bypasses `EncodeRequest`, so it always runs on defaults.

**Severity: LATENT, not live -- do not overstate it.** The same probe measures
peak RSS **413,220,864 B** against an `estimate_peak_memory_bytes` of
**736,519,782 B**, so the total estimate is still conservative at this size: the
generous per-pixel working-set term more than covers the under-counted input
term. The under-count bites only where input bytes grow relative to working set
(very large or very wide input), or if that per-pixel term is ever tightened.
So this is a correctness gap to close on its own terms, not an OOM emergency.

**FIXED (1) and (2), plus the fuzz gap.** `LosslessEncoder::admission_input_bpp`
charges the real u32 width whenever `planar_bits` is set and is used by BOTH the
`push_rows` and `finish_inner` pre-flights; `LosslessEncoder::admit_input` runs
the checks with no allocation and `encode_planar_int` calls it BEFORE
`from_planar_int`. New `wide_lossless` fuzz target + 336 stable regression seeds
cover the planar and lossless-float surfaces, which had none.

**(3) FIXED 2026-09-09 with owner approval**: `LosslessConfig::with_limits` was
added and the lossless encoder now inherits the config's limits (it hardcoded
`limits: None`), so `encode_planar_int` is constrainable. `LosslessConfig::
with_strategy` landed alongside it, initially byte-inert. The September 24
strategy wiring now consumes it for self-repair and large-image buckets.

**The call ORDER is now pinned too**, via `with_limits`: an input that is both
over-budget AND out-of-range discriminates the two orders, because admission
first yields a budget refusal while `from_planar_int` first yields a
sample-range error. Mutation-verified -- removing `enc.admit_input()?` produces
`sample 4294967295 exceeds the 31-bit maximum` and fails the test. Asserting
merely that it errors would have passed either way.

### 2026-09-08: LZ77 greedy is REJECTED on ~95% of streams -- sound early-out shipped (#110)

[PROVEN] Instrumenting the matcher (`JXL_LZ77_STATS=1`) shows the greedy pass is
computed in full and then **discarded**: `apply_lz77_backref` returns `None`
unless `bit_decrease > total_symbols * 0.2 + 16`, and that test **fails on 86.7 % of
streams** in the recorded 1200 greedy calls from 40 general photographs
(imazen-26 IDs 1000..1039 -- `benchmarks/lz77_acceptance_grid_2026-09-09.tsv`).
The original claim of all 21 strata was false: the retained encode table names
only those photographs, and all 1200 rows match its retained log. See
[the September 27 audit](benchmarks/issue103_110_audit_2026-09-27.md).
An earlier 8-image sample put this at 98.5 % line-art / 92.7 % photo;
none establishes a content-stratified population rejection rate. The earlier
instrumentation found matches at ~87 % of
positions and emits hundreds of match tokens, all thrown away.

**The distribution is strongly BIMODAL, and that is the useful part.** Of 1200
streams, **877 (73.1 %) sit below 0.01x the threshold** -- they miss by two
orders of magnitude -- while the 160 accepted ones clear it by a mean of 6.9x
(max 78.5x). Zero streams land between 0.5x and 1.0x **on that corpus** -- but that
gap is NOT universal and an earlier version of this entry wrongly generalised
it: the synthetic float line-art set has **6 of 132 streams (4.5 %) in exactly
that band**. So the gap is a property of imazen-26 photo/document content, not
of the cost model.

**The threshold DOES cost runtime, and mostly not through the early-out**
(measured 2x2, `JXL_LZ77_ACCEPT_SCALE` x early-out, interleaved, 3 reps, min per
arm, on the float-synth corpus):

| scale | wall vs 1.0 (early-out on) | wall vs 1.0 (off) | bytes vs 1.0 |
|---|---|---|---|
| 0.5 | **1.377** | 1.362 | **0.971** |
| 1.0 | 1.000 | 1.000 | 1.000 |
| 2.0 | 0.949 | 0.957 | 1.0029 |
| 10.0 | 0.927 | 0.956 | 1.0029 |

Halving the bar buys **2.9 % smaller files for 37 % more wall**; doubling it
saves ~5 % wall for +0.29 % bytes, and past 2x nothing further changes (2.0 and
10.0 are byte-identical). The effect survives with the early-out DISABLED, so
the dominant cost is **the downstream work an ACCEPTED stream causes** -- the
optimal/Viterbi path plus entropy coding with LZ77 params -- not the length of
the greedy walk. That makes 0.2 a genuine rate/time dial rather than an inert
constant, which is the opposite of what the bimodality alone suggested. It is at
libjxl parity, so moving it is a deliberate divergence, not a free win. **That threshold
is at exact libjxl parity** (`enc_lz77.cc:165` and `:634`), so this is the cost
model working as designed, not a divergence -- libjxl discards the same work.

**Two corrections to the #110 triage, both measured:**

1. **Greedy is NOT confined to lossless e8.** `apply_lz77_optimal` calls
   `apply_lz77_backref` as its Step 1 ("if greedy doesn't help, optimal won't
   either", `lz77.rs:1358`) and returns `Ok(None)` immediately when greedy does.
   So the greedy matcher runs at EVERY LZ77-enabled effort -- lossless e8 and
   e9+, and lossy e9+. Verified by counting invocations per effort. A second
   effort-independent caller is `icc.rs:771` (profiles >= 16 KB).
2. **Reach is not effect.** The earlier entry ranked the new Murmur hash first
   because of its reach; measurement says its effect is nil (see below).

**Shipped: a SOUND early-out in the greedy walk** (default ON; disable with
`JXL_LZ77_NO_EARLYOUT=1` for A/B). Every future `bit_decrease` increment is
`literal_cost - lz77_cost` with all three cost terms non-negative, and matches
cover DISJOINT ranges, so the remaining gain is bounded by the remaining literal
cost `sym_cost[n] - sym_cost[i]`. When `bit_decrease + that bound <= threshold`,
the call is already destined to return `None`, so stopping is **result-identical,
not an approximation**. Because Optimal bails when greedy returns `None`, the
saving cascades into the Viterbi path too.

Measured (interleaved, 3 reps, min per arm; bytes 1.00000 on every cell):
line-art lossless e8 **0.90-0.92x wall**, e9 0.95-0.96x; photo u8 e8 0.95x,
photo lossy e9 0.97x. Photo f32/u16 e8 is ~neutral because LZ77 is accepted more
often there, so the early-out fires less -- the saving is exactly proportional to
the rejection rate. Ceiling check: skipping greedy outright gives 0.89-0.92x on
line art but costs +1.01 % bytes on f32 photos, so the early-out captures nearly
the whole win with none of the loss.

Pinned by `lz77_early_out_tests_110::early_out_is_result_identical_to_the_full_walk`
(63 fixtures incl. a repetition-density sweep across the acceptance boundary;
asserts both regimes are exercised). **Test-strength caveat, stated honestly**: it
CATCHES a premature bail (a zero bound fails it), but a merely-halved bound still
passes, because `0.5 x total literal cost` still hugely exceeds a `0.2n` threshold
-- so it proves the early-out does not fire too early, not that any conceivable
bound is sound. 68/68 hash locks, 5/5 Libjxl byte locks, 507/507 it, 1579/1579 lib
all byte-identical.

**Still open**: why the acceptance threshold rejects so much is a cost-model
question, not a matcher one. If LZ77 is genuinely not paying on modular
residuals, the larger win is not searching at all at those efforts -- but that
needs the acceptance rate measured across the full content grid before anyone
touches a default.

### 2026-09-08: #110 LZ77 -- the new HASH is a byte no-op; the CHAIN-LENGTH dial is the win

[PROVEN] Ported libjxl's post-v0.12 `GetHash<3>` (commit `e8ff0976`, PR #4928 --
boost-style accumulate + Murmur3 finalizer) behind `JXL_LZ77_MURMUR_HASH=1`, and
measured it. **It does not move bytes.** Synthetic line art: **70/70 cells
byte-identical**. HDR photos: 36/42 identical, the rest within 0.06 % in either
direction (aggregate f32 1.00001 -- marginally WORSE). Measured across u8/u16/f32
built from identical content, lossless e8 (Greedy) + e9 (Optimal) and lossy e9.

**The null is real, not a broken experiment** -- a probe that panics inside
`get_hash_murmur` fires, so the toggle reaches the matcher. Verify this way
before reporting any null result on a gated path.

Mechanism, confirmed by measurement: a better hash only reduces COLLISIONS, and
collisions only change the selected match when the chain walk is TRUNCATED at
`max_chain_length`. At the shipped 256 nothing truncates (42/42 identical); at
8, one cell moves; at 1, two move and u16 improves 0.03 %. So the hash's reach
is broad but its effect is nil. **This CORRECTS the ordering in the #110 triage
comment, which predicted the hash was the high-value item because it reaches
both Greedy and Optimal.** Reach is not effect.

**`max_chain_length` IS a real dial** (`JXL_LZ77_MAX_CHAIN`, default 256 =
shipped; upstream makes it a template param with {1,3,8,256}). Process-level
INTERLEAVED timing, 3 reps, min per arm:

| path | chain 1 vs 256 wall | bytes |
|---|---|---|
| lossless e8 | **0.91-0.93** | **1.00000 (zero change)** |
| lossless e9 | 0.95-0.97 | **1.00000** |
| lossy e9 | **0.741** | 1.00135 mean, worst cell 1.0127 |

Lossless gets 7-9 % off e8 wall for **literally zero bytes** -- free. Lossy e9
gets **26 % off wall** for +0.14 % mean bytes (chain 8: 24.5 % off for +0.04 %),
which is a trade worth putting to the owner rather than taking silently.

**Do NOT trust block-ordered timing here.** Running chain 1, then 8, then 256
reported chain=1 as 1.45-2.54x SLOWER -- the exact inversion the T3 work hit.
Only the interleaved numbers above are usable.

Both knobs are OFF/default and byte-locks are unmoved (68/68 hash, 5/5 Libjxl).
Data: `benchmarks/lz77_hash_ab_2026-09-08.{tsv,meta}`, harness
`examples/lz77_hash_ab.rs` + `scripts/lz77_hash_ab_join.py`. Mechanism pinned by
`lz77_hash_tests_110` (the fold is blind to bits 15..30; Murmur moves on >90 % of
positions and spreads wide tokens over >4x the buckets; the `& 0xFFFF` per lane
is a proven NO-OP because `hash_mask` is 0x7FFF).

### 2026-09-08: lossless FLOAT effort ladder is inert below e7 (#109 F5)

[PROVEN] On the f32 lossless path our **e3 and e5 produce BYTE-IDENTICAL
output** — 24/24 (image, size) pairs across 8 HDR photos x {64,256,1024};
cjxl v0.12's own e3/e5 differ in 24/24. The `max_bitdepth` budget disables RCT
and palette at `bit_depth = 32` (the #109 F3 row), which is most of what the e5
profile would otherwise add, so the profile change has nothing left to apply.
The entire gain arrives in one step at e7, where `tree_learning` turns on
(`effort.rs`: `tree_learning: effort >= 7`). **e5 is a dominated operating
point for lossless float** — e5 time for e3 bytes, and the only cell where cjxl
beats us (1024^2 e5 ratio 1.012, 0/8 wins).

Parity, verified bit-exact on BOTH sides (ours via djxl on all 96 cells; cjxl's
own output separately confirmed lossless, 0 of 3,145,728 samples differing at
1024^2 e5/e7/e9 — without that control the comparison could have been
lossless-vs-lossy): aggregate bytes ours/cjxl **e3 0.958, e5 1.010, e7 0.508,
e9 0.518**. At 1024^2 e7 median ours 3,411,209 B vs cjxl 7,203,886 B (raw
12,582,912 B).

The e7 win is a FIXED-COST-vs-RATE trade, not a uniform lift: fitting
`alpha + beta*pixels` gives ours `alpha = 107,053 B, beta = 3.26 MB/MP` against
cjxl's `2,687 B / 6.97 MB/MP` — the learned tree is ~106 KB of fixed cost that
halves the per-pixel rate. Equating the two puts the crossover at **0.028 MP
~= 168x168 px**, which is why the 64^2 win is only ~4 % while 1024^2 is 2x.
Do NOT quote a bare MB/MP or a single-size ratio for this path; the intercept
is the whole story at small sizes.

Cost: **33x slower than cjxl at 1024^2 e7** (2,891 vs 88 ms) and 10x at e9. So
the float ladder currently offers two useful points, e3 (fast, ~parity) and e7
(2x smaller, ~33x slower); e9 buys 1.5 % over e7 for 5x the time.

Scope limit worth respecting: the corpus's float set (`.hdr.png`) is
**photographic only** (nature/interiors/photos-general/food), so none of this
transfers to float line-art, plots, screenshots or synthetic data — that needs
a different corpus. n=8, single aarch64 host, mantissas derived from 16-bit
integer sources. Data + method:
[benchmarks/lossless_float_parity_2026-09-08.md](benchmarks/lossless_float_parity_2026-09-08.md),
harness `examples/lossless_float_parity.rs`.

**Harness trap**: djxl v0.12 writes PFM with scale **+1.0 (big-endian)** where
we write -1.0 (little-endian). A reader that assumes one endianness silently
byte-swaps every sample and reports a bit-exact stream as corrupt; that is
exactly what happened until the bit-exactness gate caught it. The reader in
`lossless_float_parity.rs` now honours the sign of the scale field.

### 2026-09-08: development dependency refresh (#107)

The tuning runner now uses Arrow/Parquet 59.3.0. Its locked dependency graph
no longer includes Thrift. The existing Parquet tests compare all 55 column
types and values after writing and reading, including nullable artifact keys;
all 21 runner tests and workspace all-target Clippy pass against the pinned
sibling closure (`6510695d`). The secondary decoder now uses the Imazen fork's
upstream 0.12.6 merge (`08395e61`), preserving the empty-section handling in
`fd4e2c3e`. All thirteen crate patches advance together: jxl-oxide 0.12.6,
jxl-grid 0.6.2, and jxl-modular 0.11.3 contain the upstream fixes. Fork CI
passes on i686, Windows ARM64, and macOS ARM64, alongside its existing suites.

The encoder's `empty_modular_section_roundtrip` now fully decodes with jxl-rs,
jxl-oxide, and djxl v0.12 and checks exact alpha in the reference output.
Both the 512x512 RGBA case and real imac_g3 patches case pass.
The original screenshot packed into a 268x260 reference with 512-pixel
modular groups: ONE group, despite the old test's multigroup claim.
The test now stacks the screenshot and its horizontal/vertical reflections;
its reference is 464x448 with four 256-pixel groups. It asserts ReferenceOnly,
more than one group, and a following display frame before full rendering.
The old fixture fails the new assertion. The independent bitstream parser
also now checks the frame type before reading a blending-mode variable that
ReferenceOnly frames do not have; a frozen real header pins this regression.
The script still inspects only the first frame, so its whole-file accounting
warning is expected on a reference-plus-display codestream. The patches
test previously returned success when its fixture was absent; it now requires
`CODEC_CORPUS_DIR`, fails on missing input, and is selected by nightly CI.
Run locally with `just empty-modular-compatibility <manifest>`.

The local sibling-resolution drift is preserved on the remote
`research/local-sibling-resolution-drift` branch (`50aac4d7`), not applied
to the release lock. Local sibling WIP changes CubeCL's git revision and
zensim's dependencies; build validation must use the pinned closure.

### 2026-09-08: zensim candidate integration source-pin mismatch

Commit `9f038d4d` calls `zensim::BakeScorer` and
`zensim::ScoredAttribution`, but CI still fetched sibling revision `902aa68f`,
which exports neither. Both Clippy platforms fail on the missing APIs; the
later ambiguous-float error is downstream inference, not a separate numeric
bug. The candidate report names `b33d6199` as its source dependency. Pinning
that committed revision resolves the APIs without changing Cargo.lock.
Validate against the exported pinned siblings: local sibling WIP is not the
CI dependency closure. `just zensim-dependency-validation <manifest>` runs
the optional all-target Clippy lane and attribution/candidate smoke tests;
the tests require `parallel` alongside `zensim-loop`.
Both smoke tests and optional all-target Clippy pass against the new pinned
closure. CI now executes these tests on Linux x64 and ARM64.
The `690f09f5`/`902aa68f` baseline and `c5892c2e`/`b33d6199` update
produce identical bytes for all 384 configuration-matrix cells and 16
default metric-backend cells (two CID22 validation photos plus two odd-size
procedural fixtures, distances 1/4, efforts 6/7). All four deterministic
trace files also match. This proves preservation on that matrix, not new
model RD qualification. Reproduction uses `zensim_config_byte_identity`
and `scripts/zensim-loop-eff/byte_identity_matrix.sh`, with `TMPDIR=$HOME/tmp`
and four Rayon threads. The old binary and both output sets are retained.

September 24 recurrence: encoder `c1ab16c9` consumes `refinement_gain` and
`unsupported_refinement_feature_ids`, but the CI pin remained `f99b91eb`,
which lacks both methods. Pin `e246d954`, the committed source accompanying
the September 15 complete-refinement work. The exported pinned closure passes
optional workspace all-target Clippy and both Zensim smoke tests under
`--locked`. This repairs build consistency; it does not qualify a model or
establish RD improvement. Log:
`~/tmp/jxl-backlog/encoder-zensim-refinement-pinned-fixed-ci-lane.log`.

### RESOLVED 2026-09-08: CPU Butteraugli comparison scratch evaded memory admission (#106)

**[PROVEN]** The pinned-clean 2550×3300 brochure, d4/e8/t4, measures
2,642,804,736 bytes maximum resident set size with macOS `/usr/bin/time -l`.
The model reports TYP 1,192,576 KiB and MAX 2,080,096 KiB, while the runtime
budget accounts for 1,465,013 KiB. All twelve pinned cells render in jxl-rs
and djxl; this is a resource-accounting finding, not pixel corruption.
[Measured cells](benchmarks/production_resources_pinned_2026-09-08.tsv).

**[PROVEN]** `encode_preflight_with_sectioned` admits the whole-image path
using TYP. `perceptual_loop.rs` reserves
`ButteraugliReference::estimated_reference_bytes`, which covers persistent
precompute only. The pinned butteraugli `precompute.rs` explicitly excludes
comparison scratch, and `compare_linear_planar_impl_into` allocates both
full/half-scale XYB, separated-frequency and diffmap working sets. Its
`memory_bytes()` reports retained data, not peak transient live memory.
Those omissions do not quantify the whole RSS delta: allocator-retained pages
and other encoder allocations also contribute. Do not label the delta a leak.

**[PROVEN] explicit-cap reproduction:** the same pinned binary succeeds with
`max_memory_bytes = 1_600_000_000`, accounts for 1,465,013 KiB, and reaches
2,807,529,472 bytes process peak RSS. The 148,626-byte bitstream is identical
to the default-cap cell and renders in both decoders. The cap is not a process
RSS ceiling. This test does not distinguish live heap from retained pages.

**Fix verified on the explicit-cap reproduction:** owner-approved Butteraugli API `eab74f26`, refined in `d2466a4e`, provides
`estimated_planar_peak_bytes`: reference + scratch + idle pool, including
concurrent scales and exact-capacity pool reuse. Backend selection now
precedes the reservation so CPU fallback/shadow paths participate. The maximum estimate adds the full reference-and-scratch bound to the historical
e7 typical band, which contains no perceptual reference;
e8+ admission uses that maximum. The typical estimate remains historical.
This remains an allocation estimate, not an operating-system RSS limit.
Do not claim a production concurrency budget from the two-source grid. The 1.6 GB
case now rejects before encoder allocation (27,492,352 bytes process peak).
The default-cap encode remains byte-identical, renders in both decoders, and
measures 2,665,889,792 bytes RSS, below the 3,064,194,048-byte maximum estimate.
The historical typical estimate remains an underprediction on this input;
admission no longer uses it for CPU-loop-capable efforts.
Evidence: `benchmarks/production_memory_fix_2026-09-08.json`.



### RESOLVED 2026-09-08: parallel-only tuning build had unused tree-learning helpers

The MAB sink predicate and four parallel split/gather constants were compiled
with `parallel` although every consumer also requires `parallel-tree-learning`.
Their cfg conditions now match those consumers. Values and runtime choices are
unchanged. Clippy with `tuning-override,parallel` and workspace all-targets
clippy both pass; this was a build-permutation gap, not an encoding change.


### RESOLVED 2026-09-08: streaming omitted content analysis and changed real-image output

The new seeded streaming fuzz target stops on an unmutated codec_wiki center
crop, 513×259 RGB8, effort 5, distance `0.1 + 40*(24.9/255)`, seven-row chunks.
Input SHA256: `e04fba6274cb62e33c2d175cf639e7ed48a0404bf05cdc62fdb20f9d9fc25844`.
Source verified: one-shot computes smooth-photo, content-class and zenanalyze
proxies from the source; streaming calls only `effective_profile_for_image`
and explicitly leaves proxies absent. This is a structural difference, not
an allowed floating-point tolerance. Reproducer:
`production_resources::real_screenshot_streaming_keeps_one_shot_content_dispatch`.
Raw input is preserved outside git under
`~/tmp/jxl-fuzz-2026-09-08/artifacts/streaming_roundtrip/`.
The fix retains admitted source rows and routes finish through the same
one-shot request pipeline. Before: 3135 bytes one-shot versus 3571 streaming.
After: exact byte equality for chunk heights 1, 7 and 259, fully rendered by
jxl-rs and djxl v0.12. This removes the duplicated analysis/conversion path.
Canonicalization remains explicitly unavailable on the streaming API.
Additional coverage verifies all 24 supported lossy streaming layouts at e5/e8
on single/multi-group real content (96 cells, each with chunk heights 1 and 7),
including grayscale, alpha, binary16, PQ, HLG and BT.709. Both decoders fully render every cell. Streaming HDR metadata stores optional
overrides directly: an explicit 255-nit intensity must not be mistaken for
the unset SDR default (regression `streaming_preserves_explicit_hdr_intensity_equal_to_sdr_default`).


### RESOLVED 2026-09-08: short lossless encodes did not poll late cancellation

The real-photo resource gate found only one cancellation poll on a 63×47
lossless e7 encode. Requests now poll before validation/allocation and before
returning output, in addition to existing encoder checkpoints. The regression
cancels after two successful checks on both lossless/lossy and single/multi-group
photos, requires `Cancelled`, preserves the caller's destination, and fully
renders the next successful encode through jxl-rs and djxl v0.12. This proves
request-boundary cancellation; it does not establish a maximum polling latency
inside every algorithm. `production_resources` also verifies isolated limits
and byte identity for 1/2/4 concurrent RGBA encodes, e5/e8, with canonicalization
on/off and opaque/nonopaque alpha.

### RESOLVED 2026-09-08: streaming input allocated before limits could attach

[PROVEN] The lossy constructor reserved whole-image RGB/alpha vectors and the
lossless constructor allocated modular channels before `with_limits` could be
called. The new `api::tests::streaming_admission_before_input_allocation` test
fails on the pre-fix constructor (741 f32 slots allocated for a 19×13 input).

Both constructors now defer image storage until the first valid nonempty row
push. That push checks the configuration, request dimension/iteration limits,
and the same path/effort/thread-aware memory preflight used by `finish`.
Changing limits invalidates admission; the next push and `finish` recheck them.
Already accepted buffers are retained when a caller tightens limits later.
Lossless channel allocation now also honors the caller's fallible-allocation
policy. No public signatures, encoding gates, or numeric thresholds changed.

Validation: 42 streaming unit tests pass; the complete encoder all-target suite
and workspace all-target clippy pass. Tests cover single/multi-group shapes,
rejection before allocation, a billion-pixel shape without allocating its
planes, retry with raised limits, and limits changed after input was accepted.
The existing oversized streaming integration tests now require rejection on
the first push, rather than after the buffers were filled. No hash lock moved.



### RESOLVED investigation 2026-09-08: the low-distance line-art cliff also occurs in libjxl v0.12

[PROVEN] On imazen-26 7026 at 1024², cjxl v0.12 effort 8 goes from
71,368 B / Butteraugli 0.4742 at d=0.5 to 94,002 B / 0.6893 at d=0.6.
Efforts 5 and 7 also increase bytes across this boundary. Our unlifted arm
increases from 64,712 B / 0.5234 at d=0.5 to 85,317 B / 0.9226 at d=0.75;
cjxl at d=0.75 is 86,730 B / 0.8719. These are fully decoded, identically
scored normalized RGB inputs, not differing PNG metadata.

The source gates agree: both enable Gaborish only above d=0.5, and use EPF
thresholds 0.7, 1.5, 4.0. The reference reproduces the symptom; no wrong-pixel
or porting defect was demonstrated. Do not impose universal byte monotonicity
across this reference filter transition as a parity test. This is independent
of the Zenjxl seed/iteration discontinuities at higher distances.
Evidence: `benchmarks/cjxl_filter_boundary_2026-09-08.{tsv,meta}`; the
`distance_targeting_probe` now supports a `cjxl` arm with pinned tools and the
same source pixels, decoders, metrics and artifact persistence as the Rust arm.



### RESOLVED 2026-09-08: one-shot input canonicalization consumes its setter (#104)

`LossyConfig::with_canonicalize_input(true)` now calls zenpixels-convert's
exact analysis/rewrite before one-shot encoding. It removes uniformly opaque
alpha, exactly equal RGB channels, and full-range u16 samples of the form
257*k. All-zero alpha stays transparent; one colored outlier prevents gray
collapse. ICC signaling is carried or replaced by the converter. BGR, CMYK,
f16, non-linear f32 and reduced-precision u16 retain their original format
because this adapter does not establish an exact reduction for them.

User correction: canonicalization needs two passes over source pixels, so it
is **one-shot only**. Streaming construction rejects the flag before allocating
pixel planes. Temporary conversion storage is reserved on the encode budget;
unaligned input and odd row strides are copied into aligned storage only when
needed. Default-off encoding is unchanged.

Verified by `just canonicalization-test`: exact-predicate, metadata,
stride/alignment, precision, budget and cancellation checks plus 16 real-photo
cells (63x47 and 511x259, colored/gray, opaque/transparent, u8/u16). The encoded
bytes equal explicitly reduced inputs and fully decode in jxl-rs and djxl
v0.12. The nightly caller enables `corpus-tests` and installs the pinned
reference tools; no missing-corpus runtime skips. No claim of smaller output
or identical lossy decisions across different input layouts.


### RESOLVED 2026-09-08: EPF padding test imposed scalar/SIMD bit identity

The new `epf_visible_pixels_ignore_transform_padding` test failed on x86 CI
at the 1x1 EPF1 channel-1 cell (1022202217 versus 1022202218 float bits),
while ARM passed. It compared dispatched production kernels to a scalar
oracle, conflating image-edge padding with arithmetic differences. libjxl
v0.12 `render_pipeline/stage_epf.cc` uses Highway `MulAdd` and a
precision-dependent reciprocal; `image_ops.h::Mirror` and the render
pipeline define reflection at the visible image boundary.

With owner approval, the test now independently constructs reflected input
using the reference's signed-coordinate mirror algorithm, then runs the same
dispatched kernel with block-aligned storage on both sides. Visible pixels
still require exact bit equality at all four sizes and all three pass counts;
NaN-filled transform padding remains the poison input. Mac validation passes,
and deliberately mirroring the transform-padded dimensions instead fails.
The existing SIMD numerical-parity tests remain unchanged. This changes no
production filter arithmetic, tolerance, or encoded-byte expectation; x86
validation is tracked on the fix's CI run.

### ACTIVE 2026-09-07: #103 resampling cost — bit-preserving batching implemented; cost target still open

`vardct/resampling.rs` batches independent output pixels in the sharper,
upsample and adjoint kernels, retaining each output's tap order and the
adjoint's per-tap f64→f32 rounding. The all-one normalization field is now
computed once per interior support, with explicit border sums. Frozen scalar
oracles in `resampling_reference_tests.rs` verify bits through odd 513×257
shapes; existing libjxl golden vectors are unchanged. Before/after benchmarks
also require identical round-trip and encoded SHA256s for every repetition.

Measured on this Mac (aarch64): photo 1421 at native 3000×4000, iterative
round trip 7197.3→1234.5 ms, accompanying e7 d2 r2 encode
1414.8→1089.4 ms. The extra iterative cost is still 82.5% of encode time;
**the “well below encode wall” target is not met**, and no keep-best kernel
policy or auto-resampling change was made. Full method, tiny-image caveats,
source/binary hashes, per-cell data, and artifact locations:
[benchmarks/jxl_resample_kernels_2026-09-07.md](benchmarks/jxl_resample_kernels_2026-09-07.md).
A subsequent adjoint row-staging comparison against `61dccb75` reduces the
same photo from 1215.4 to 1127.2 ms (five interleaved repeats, identical
hashes), with encode time 1077.3→1078.2 ms. Data: the report above and
`benchmarks/jxl_adjoint_staging_*_2026-09-07.{tsv,meta.json}`.
Upsampler phase-loop reordering was also measured and rejected (1024²
terminal 105.7→106.6 ms); its data and recoverable change are named in the
report. No x86 performance measurement yet. Thread 1 (qf-seed distance targeting)
remains open in the entry below.

Additional local imazen corpus files are at `/Users/lilith/work/zen/imazen-26/png-v3/`
(normalized SDR PNGs), including image 9291. The `splits/validate/` 9291 entry
is a BROKEN symlink to an absent original; check `is_file()`, not just a glob
match. The normalized 9291 still reproduces the issue's exact e8 d3.6 byte
count (56720 B, 1024 centre crop; delivered/requested 0.598). The smaller
`~/work/codec-corpus/imazen-26/` checkout does not contain that image.
The corpus's `STORAGE-MAP.md` and `ACCESS.md` identify canonical distribution
URLs; `VARIANT.md` describes the SDR renders.

### ACTIVE 2026-09-07: #103 DCT4x4 internal reconstruction sign defect

[PROVEN] `reconstruct.rs::idct_for_strategy`, DCT4X4 arm, reconstructed
quadrant 2 DC as `dc00 - dc01 + dc10 + dc11`; libjxl v0.12
`dec_transforms-inl.h::TransformToPixels` and our standalone SIMD inverse
both subtract the last coefficient. The new
`dct4x4_reconstruction_dc_basis_matches_libjxl` tests all four Hadamard
basis vectors and failed at coefficient 9 / pixel (0,4): +1 versus -1.
Changing that sign makes the test pass. This affects the encoder's internal
pixel reconstruction (perceptual loop and EPF search), rather than the
bitstream decoder's inverse transform.

On the 5058 brochure 1024 crop at e8 d4, the pre-fix internal score is
4.204 while BOTH jxl-rs and jxl-oxide score the emitted pixels at 1.156.
Internal/production quant fields and global scales are identical;
per-iteration EPF sharpness recomputation does not remove the discrepancy.
The maximum internal pixel error is in a DCT4X4 block (block15,117).
With the sign fixed and the experimental scale search still enabled,
delivered/requested moves 0.289→0.929. The neighboring d3.6 and d5 encodes
stay byte-identical to that same experimental baseline. Other internal
pixel differences remain and are being isolated before accepting a wider
claim of reconstruction parity. Logs and persisted internal f32 RGB,
strategy maps, quant fields and JXLs:
`/Users/lilith/tmp/jxl103-targeting-recon-{qf,strategy,dct4fixed}.log` and
`/Users/lilith/tmp/jxl103/targeting-recon-{strategy,dct4fixed}/`.

### ACTIVE 2026-09-07: #103 patch-reference reconstruction mismatch

[PROVEN] `patches.rs::add_patches` added the original `ref_image` floats,
while `encode_reference_frame` integer-quantizes them using distance-dependent,
F16-serialized factors. The decoder adds the quantized reference. On 5058 at
512² e8 d4, forced DCT8 with gaborish/EPF disabled, the maximum internal-versus-
decoded pixel difference was 0.0523; disabling patches reduced it to 2.38e-6.
The same mismatch occurred across all ten tested single-block strategies,
whereas their 64² cells agreed within 1.61e-6.

The reconstruction now reproduces the reference frame's integer conversion
and dequantization, including the modular decoder's float Y+(B-Y) addition
order. All three perceptual loops pass the host frame distance (the same
value used by both reference-frame writers). With patches enabled the
DCT8 512² maximum difference drops to 2.03e-6, with quant fields/global scales
still identical between internal and production transforms. Regression:
`reconstruction_uses_quantized_patch_reference_on_strided_rows` covers explicit
wire-derived samples at d0 and d4 and checks untouched row padding.
Evidence: `/Users/lilith/tmp/jxl103-recon-strategies.log`,
`jxl103-targeting-recon-{nopatches,patchfixed}.log` in the same directory;
raw internal RGB, maps and bitstreams are under `~/tmp/jxl103/` in the
corresponding `recon-strategies` / `targeting-recon-*` directories.
Full filter-enabled parity and distance-targeting validation remain open.

### ACTIVE 2026-09-07: #103 EPF border reconstruction mismatch

[PROVEN] Both EPF padding paths replicated image-edge pixels. libjxl v0.12
`render_pipeline/simple_render_pipeline.cc` mirrors them before every stage.
`epf_padding_matches_decoder_mirroring` pins all padded pixels for 1, 2 and
4-pixel square planes with a 3-pixel halo, including repeated reflection on
small inputs. It failed before the correction (0 versus 3 on the 2-pixel
plane). Both allocating and scratch-buffer EPF paths now share the private
mirror-padding implementation; the general SIMD crate's public padding API
keeps its documented replication behavior.

The preceding DCT/patch fixes and experimental production-sharpness search
leave the largest pixel discrepancies at the image edges on 5058 e8:
d3.6 (1023,203), d4 (1023,542), d5 (0,512). With mirror padding, the maximum linear-RGB differences in those three
1024² cells fall from 0.015–0.045 to 2.38e-6, 6.44e-6 and 3.10e-6,
respectively. A 259² crop still differs substantially; its filter and
sharpness contributions are being isolated. Evidence: `~/tmp/jxl103-epf-padding-{before,after}.log`
and `~/tmp/jxl103-targeting-recon-productionepf.log`.

### ACTIVE 2026-09-07: #103 filtering included transform padding

[PROVEN] The perceptual loops passed block-padded dimensions into gaborish
and EPF. On a 259² crop, forced DCT8 / EPF disabled, gaborish produced a
0.03493 maximum linear-RGB disagreement at the bottom edge; disabling
both filters left only 2.26e-6. Restricting the gaborish neighborhood to the
visible image reduces the filter-enabled error to 1.91e-6. The image's
reconstructed transform-padding pixels are not decoder neighbors.
The three perceptual loops now pass the visible dimensions to EPF's
mirror-padding layer and use `gab_smooth_visible` before EPF. The aligned
path retains the existing contiguous kernel; strided rows keep their stride.
Tests compare packed versus padded buffers, including 259×133, with NaNs
in the padding to expose accidental reads. Remaining EPF sharpness-policy
differences on non-lifted cells are separate from this boundary defect.
Evidence: `~/tmp/jxl103-targeting-recon-odd-{nofilters,gab,gabfixed,epf1}.log`.

Validation of the reconstruction corrections: `just issue103-reconstruction-parity`
fully decodes real frymire crops through jxl-rs and djxl v0.12 at 64²,
259×133 and 512², with DCT4x4 / no filters, DCT8 / gaborish, and
DCT8 / gaborish + all EPF stages. All nine cases meet the unchanged 1e-3
linear-RGB bound with both sides pinned to uniform EPF sharpness. This
separates reconstruction from the still-distinct sharpness-selection policy.
The test is a separate binary because the reconstruction hook is global.
The probe's diagnostic jxl-rs conversion now mirrors jxl-rs's signed sRGB
extension (`abs` transfer then `copysign`), so negative reconstructed values
are compared correctly; the persisted primary metric remains jxl-oxide's
linear output. Default tests and workspace clippy pass on the reconstruction
fixes without the experimental seed-targeting code. Libjxl byte locks (5),
divergence drift checks (7), djxl odd-size validation and both RD-regression
tests pass unchanged. The reconstruction hook, SSIM2 loop and Zensim loop
also pass targeted clippy together.

### ACTIVE 2026-09-07: #103 EPF used unsignaled quantizers inside large transforms

[PROVEN] libjxl v0.12 `epf.cc::ComputeSigma` reads the first quantizer of a
transform and uses it across every covered 8×8 block, preserving per-block
sharpness. Our `compute_inv_sigma_map` instead read all quant-field slots;
only the first is serialized, and the perceptual loop can leave different
values in the covered slots. On 9291 e8 d3.6 after the other reconstruction
fixes, the maximum 0.01345 linear-RGB difference lies in a DCT8×16 whose
two slots contain 10 and 9. The decoder uses 10 for both.

The sigma builder now traverses transform origins and broadcasts the first
quantizer. The shared builder also serves production sharpness selection.
`visible_reconstruction_matches_both_decoders` failed before the change on
64² frymire forced DCT8×16 + gaborish/EPF (0.000997 versus -0.0000255).
Afterward all 36 decoder cases pass, covering DCT4×4 and all nine multi-block
shapes through 64×64 at 64², 259×133 and 512². The dedicated
`sigma_uses_first_transform_quantizer_and_each_blocks_sharpness` regression
pins quantizer broadcast while retaining distinct sharpness values.
Logs: `~/tmp/jxl103-large-transform-epf-{before,after}.log` and
`~/tmp/jxl103-large-transforms-parity.log`.
Independent validation without the seed-targeting prototype passes the default
suite, normal workspace clippy, targeted reconstruction/SSIM2/Zensim clippy,
all 36 decoder cases, unchanged Libjxl byte locks, divergence drift checks,
odd-size djxl validation and both RD-regression tests. Logs use the
`~/tmp/jxl103-sigma-` prefix. The broader feature-enabled all-target check
encounters two pre-existing `collapsible_if` errors in
`examples/adaptive_gaborish_wider_corpus.rs`; its logic is outside this fix.

### ACTIVE 2026-09-07: explicit low-effort loops dropped extra DC precision

[PROVEN] Explicit `with_butteraugli_iters(2)` at effort 5 reproduces a
large brightness error without any seed-targeting experiment. The loop
rebuilt `DistanceParams` with `extra_dc_precision=0`, while the DC-group
writer signaled `profile.extra_dc_precision=1`. Internal pixel 0 red on
the 64² frymire crop was 0.994868 versus decoded 0.189061. The same rebuild
pattern existed in the SSIM2 and Zensim loops. All six rebuild sites now
use `DistanceParams::with_quant_field` to retain the signaled precision,
chromacity scales and EPF settings. The existing 36 decoder cases and six
new explicit e5/e7 cases pass the unchanged 1e-3 bound. Before/after logs:
`~/tmp/jxl103-explicit-low-loop-before2.log` and
`~/tmp/jxl103-explicit-low-loop-precision.log`. The seed-targeting prototype
also hit this defect after its linear-RGB lifetime issue was corrected.
Independent default tests, workspace lint, affected SSIM2/Zensim targets,
Libjxl byte locks, divergence checks, djxl odd-size validation and both RD
gates pass unchanged (`~/tmp/jxl103-dcprecision-*.log`).

### ACTIVE 2026-09-07: #103 targeting after reconstruction corrections

The 336-cell reconstruction-only run is at
`benchmarks/qfseed_targeting_reconstruction_2026-09-07/`, with its command,
build revision and persisted-artifact location in `meta.json`. The original
9291 e8 cliff is unchanged: d3.4→3.6 remains 28355→56720 B. Fixing the
reconstruction defects is necessary but does not undo the seed displacement.

[PROVEN] A second mechanism on 5058 (brochure): W44-169 narrows the spatial
loop from two iterations to one at d4 on smooth/screenshot content. With
`JXL_W44_168_MODE=C` (which keeps the e8 base count and suppresses that narrow
decrement), d3.4/d3.6 remain byte-identical, while d4 changes 50458→45225 B
and d5 46264→41427 B. The d3.6→4 rise of 6.2% becomes a decrease. Delivered/
requested still sits at 0.383→0.436, so keeping two iterations does not fix
targeting. No iteration gate has been changed. Evidence:
`benchmarks/qfseed_second_gate_2026-09-07.{tsv,meta.json}` and
`~/tmp/jxl103-targeting-second-gate.log`; artifacts under
`~/tmp/jxl103/targeting-second-gate/`. This identifies the brochure mechanism;
the replacement web-screenshot representative 8106 has no such byte cliff.

### RESOLVED 2026-09-06: the "our sharper port is ~35 % worse" finding was a VERSION artifact; a real (small) port bug was found and fixed

**Status**: RESOLVED. The differential was run against the WRONG libjxl
(`cjxl v0.11.1`, the packaged binary). Re-run against **v0.12**, the version we
actually target, our 2x resampling is at parity: e7 ours 8.4365 vs cjxl 8.4619
(ours 0.3 % better), e10 ours 6.3907 vs cjxl 6.3278 (ours 1.0 % worse). There is
no ~35 % gap. v0.11.x switches to the iterative downsampler between e5 and e7;
v0.12 restricts it to `speed_tier <= kGlacier` and OUR GATE MATCHES v0.12.
A real but SMALL port bug was found on the way and IS fixed (`a75655f4`): the
ringing clamp seeded its upper bound with Rust's `f32::MIN` where libjxl uses
C++ `numeric_limits<float>::min()` (the smallest POSITIVE normal). Now bit-exact
against golden vectors from the linked C function; measured effect on real
content is 0.00 % (20 floors, 10 images), so it is a correctness/parity fix.
The tooling hole that caused the whole detour is closed: see the v0.12-only
rule under "Reference Implementations".

**Evidence** (same image + crop: imazen-26 `renders` abstract-flower-render,
1024 centre crop; `--resampling=2`, d=0.5; butteraugli at FULL resolution via
jxl-oxide linear decode, scorer cross-validated bit-identically against
`examples/distance_targeting_probe`):

| | sharper | iterative |
|---|--:|--:|
| cjxl v0.11.1 | 6.3714 (e7) | 6.3521 (e10) |
| ours | **8.5834** (computed floor) / 8.4365 (achieved e7) | 6.5095 (computed floor) |

libjxl's two kernels agree to 0.3 %. Ours differ by 32 %, and our ITERATIVE port
is faithful (6.51 vs libjxl 6.35, 2.4 % apart). So the defect is in
`sharper_downsample_2x_plane`, which is the kernel used at every effort <= 9.

**Ruled out [PROVEN]**: an effort-gate mis-port. libjxl gates iterative on
`cparams.speed_tier <= SpeedTier::kGlacier` and the enum is INVERTED
(`common.h`: kTectonicPlate=-1, kGlacier=0, kTortoise=1, kKitten=2,
kSquirrel=3), so `<= kGlacier` is effort 10-11 ONLY — the same as our
`effort >= 10`. cjxl `-e 7` is kSquirrel and therefore uses Sharper, and still
beats us. Also ruled out: the encode being the limiter — our achieved 2x
(8.4365) sits at our own computed sharper floor (8.5834).

**Scope**: 8-image differential, median floor ratio ours/cjxl **1.095**, worst
1.324, better on 1/8 (`benchmarks/libjxl_resample_differential_2026-09-06.md`).
Effort >= 8 (the buttloop) was NOT differentially tested, so a loop-specific 2x
defect would be invisible in that report.

**Impact is bounded**, which is why this is filed rather than fixed: the zen
default is never-resample (user directive, same date), so this reaches only
`EncoderStrategy::Libjxl` at d >= 10 and callers who set `with_resampling(2)`
explicitly at effort <= 9. It does NOT overturn the "2x is essentially never
worth choosing" result: substituting libjxl's better downsampler moves the win
rate from 2/80 to 3/80 quality points.

**Caveat this places on the #101 sweep**: `benchmarks/resample_admissibility_
2026-09-06.*` drove its 2x regime through this defective kernel at e5/e8, so the
ACHIEVED 2x quality there is pessimistic by ~9.5 % median. The soundness
analysis is unaffected (it uses the iterative floor, which is faithful), and the
0.08 % oracle headline is unaffected in direction per the 2/80 vs 3/80 check.

**A corpus trap found while doing this**: 4 of the 43 images in
`benchmarks/lossless_bench_set_2026-06-10.tsv` carry an `iCCP` chunk (2
mobile-screenshots, 2 photos-png). cjxl honours it, our probe reads PNG as raw
RGB8 and ignores it, which pinned one image's cjxl butteraugli at a constant
~12.6 regardless of bitrate and inverted its result until the chunk was
stripped. Strip ICC before any cross-encoder comparison on this corpus.


### RESOLVED default policy 2026-09-08: screenshot seed lifts displaced requested distance (#103)

**Current policy:** all four named presets disable `buttloop_qf_seed`,
`adaptive_quant_qf_seed`, `adaptive_buttloop_iters` and
`adaptive_buttloop_iters_narrow`. Custom policies retain all four experiments.
Their constants and content predicates are unchanged. Environment shims only
apply to explicitly selected legacy seed policies; they cannot re-enable a
named preset's `Off` policy. The enum-level `Default` remains legacy-compatible
because the macro uses it to identify env-fallback eligibility; do not change
that default without testing Libjxl isolation.

**Test contract:** W44-213, W44-221 and W44-222 tuning wiring tests now
select the Custom seed policy they exercise. Their byte-change, default-identity
and error assertions remain intact; disabling a named preset must not turn an
opt-in wiring test into a test of that preset. The five tuning binaries pass
nine tests with `tuning-override,parallel`; W44-221 renders through jxl-rs,
djxl v0.12 and jxl-oxide.

**Measured:** 4,536 full three-decoder cells (nine sources, four crop caps,
efforts 5/7/8, 21 distances, legacy versus unlifted) reduce >10% byte increases
from 60 to 17 among 2,160 adjacent steps per policy. Above distance 2 they
fall from 24 to zero. The remaining low-distance line-art increase also occurs
in C++ v0.12. This is a targeting-policy correction, not a universal RD win:
among 576 changed, quality-bracketed cells, legacy is >2% cheaper on 251 and
>2% dearer on 229. Explicit custom opt-in preserves the useful cases.
[Data and backups](benchmarks/qfseed_unlifted_2026-09-08.pointer.md).

**Corrected expectation, verified against C++:** a universal delivered/requested
band of 1.0–1.2 is invalid. libjxl v0.12 itself falls outside it on 214/297
normalized-input cells, including every terminal and codec_wiki cell.
[Reference evidence](benchmarks/cjxl_target_semantics_2026-09-08.pointer.md).
Neither exact global Butteraugli targeting nor global byte monotonicity across
reference filter changes is promised. The earlier claim below that a seed
change restores monotonicity "by construction" was a proposal, not proof.
Rejected loop controllers are preserved on the `rejected/issue103-*` branches;
do not reopen them without new evidence.

**Nightly baseline correction:** its Windows95 e7/d3.5 sentinel explicitly
locked the old quality overshoot. Fresh three-way rendering/scoring gives
Butteraugli 3.3934 (default), 1.5338 (Custom legacy), 3.4644 (C++ v0.12).
The default lock uses the measured CI output at `db4b441c`: 31,423 bytes,
SSIM2 73.7898, Butteraugli 3.3935. All other cell expectations and every
slack are unchanged. The complete old 21-cell baseline also runs under the
explicit legacy policy, so the useful experiments retain their quality gates.
Both policies fully render with jxl-rs, djxl v0.12 and jxl-oxide.
[Reference comparison](benchmarks/windows95_reference_baseline_2026-09-08.tsv).

**Historical mechanism and alternatives (2026-09-06):** the following records
why the previous defaults were investigated. The default-on descriptions and
unimplemented proposals below are historical; the current policy above wins.

**Symptom.** Asking for a COARSER distance produces a much LARGER file.
`cjxl-rs -e 8` on imazen-26 9291 (ai-products, 1024 crop): d=3.4 -> 28355 B,
d=3.6 -> 56720 B (**+100 %**). Native size: 31197 -> 62038 B (+98.9 %).

**Mechanism [PROVEN].** The buttloop screenshot qf-seed scale (4.0), gated at
`d >= 3.5`. `JXL_BUTTLOOP_INITIAL_QF_SCALE=1.0` (== off) removes it entirely
and `EncoderStrategy::Libjxl` (`ButtloopQfSeedPolicy::Off`) is monotone across
the same range. Harness: `examples/distance_targeting_probe` (requested vs
DELIVERED butteraugli).

**It is mis-targeting, NOT RD waste [PROVEN].** Delivered/requested butteraugli
on 9291 e8 — lift OFF: 1.02-1.15 at every distance (promise kept, bytes
monotone). Lift ON: 1.07 at d=3.4 then **0.47-0.60** for every d >= 3.6, i.e.
the encoder silently delivers ~2x finer quality than requested across the whole
band, not just at the boundary. At MATCHED delivered quality the lifted points
cost 0.99x (d=4), 1.12x (d=3.6), 1.15x (d=5) versus the unlifted curve on THAT
image at e8. So the extra bytes buy real quality; they are simply quality nobody
asked for. (Across more content the SIGN varies — see the firing-cell table
below; an earlier version of this entry generalised from this one image and was
wrong.)

**Two gates, and the ONE-SHOT path is the tell [PROVEN, 2026-09-06].** There
is no single qf-seed gate: `adaptive_quant_qf_seed` (W44-109) pre-scales the
quant field at e in [5,7] (2.0 at e5/e6, 3.0 at e7) and `buttloop_qf_seed`
(W44-105/107/108) scales the buttloop seed at e >= 8 (4.0). e5/e6 run NO
perceptual loop, so "the loop cannot walk back from the seed" cannot explain
them - yet they displace too (9291 at e5: delivered/requested 1.01 -> 0.68 at
the d=3.6 gate). The mechanism that explains BOTH: the lift scales the
quantisation field and nothing renormalises it to the requested distance. In
one-shot mode the scale passes straight through; at e8+ the loop walks part of
it back but not all. Measured displacement (off_ratio / on_ratio, median over
firing cells) against each gate's own scale: e5 1.69 (scale 2.0), e7 2.22
(scale 3.0), e8 1.70 (scale 4.0) - e8's smaller displacement despite the larger
scale is the loop partially compensating. e9/e10/e11 converge to the SAME point
as e8 (ratio 0.550, 51850 B identical), so extra loop budget does not fix it.

**It DOES sometimes pay on the RD curve - it is a coin flip, and its sign does
not match its rationale [MEASURED, small sample].** Over the 33 cells where the
lift actually fires (`benchmarks/qfseed_lift_ab_2026-09-06.*`,
`scripts/qfseed_lift_ab_analyze.py`), matched-quality cost has median 0.98 with
17 wins and 16 losses, range 0.78-1.49. By class: ai-products median 0.90
(13 wins / 2 losses) - the lift helps MOST on the content flagged as a misfire;
plots median 1.28 (0 wins / 5 losses); true screenshots (gb82-sc terminal +
codec_wiki, the W44-105 calibration content) median 1.06 (4 wins / 9 losses).
CAVEAT: 4 images, and the matched-quality rule is conservative in the lift's
favour (a coarse unlifted grid inflates the bytes it is compared against), so
the wins are an upper bound. NOT enough to re-calibrate W44-105/107/108 - it is
enough to say the RD case for the current gate is unproven on its own
calibration content, and that any fix should be judged on firing cells only
(non-firing cells score 1.00 by construction and hide both wins and losses).

**Prevalence.** 5 of 10 strata probed (one image each, e8, native): ai-products
+98.9 %, plots +45.3 %, patents +33.7 %, web-screenshots +9.0 %, nps-brochures
+5.2 %. Monotone: photos-general, photos-nature, museum-met, textures,
mobile-screenshots. Photographic content is clean; graphics and document scans
are not. ai-products/plots/patents break at the 3.4->3.6 step (the gate);
web-screenshots and nps-brochures break at 3.6->4.0, so a SECOND mechanism may
be involved there and must be localised before any fix.

**Historical proposed fixes** (superseded by the default-policy correction above):
1. Make the seed a seed, not a target — let the loop converge to the requested
   distance from any starting point. Feasible: with the lift off the same loop
   hits 1.02-1.07. Restores monotonicity by construction. Risk: moves bytes on
   the true-screenshot cells W44-105/107/108 was calibrated on, so it needs
   that sweep re-run.
2. Keep-best seed (the accepted `cfl_keep_best` pattern from #74 task #10):
   run the lifted and unlifted seed, keep whichever is cheaper at the delivered
   quality. Content-agnostic, costs a second loop on gated cells; bounds the
   damage but does not by itself restore distance semantics.
3. Distance-compensate the lift (target ~2d so delivered lands at d). A
   calibration, content-dependent (0.47-0.60 here) — weakest option.
DO NOT re-run the refuted blanket main-band exclude.


### RESOLVED 2026-08-31: resampling CHANGED THE IMAGE DIMENSIONS on any axis that is not a multiple of the factor — and it was reachable from the DEFAULT path

**Status**: RESOLVED same day (T4). **This is a zen-mode defect, not a
parity issue** — it was found while chasing libjxl byte parity, which is
exactly the second thing that job exists for.

**Symptom.** A 1118×1105 input encoded at `d = 10` came back **1118×1106**
— one row taller than the caller supplied. `djxl`, `jxl-rs` and `jxl-oxide`
all agreed, because the `SizeHeader` genuinely said 1106.

**Root cause.** The encoder downsamples by `div_ceil(dim, factor)` (correct,
matches libjxl `FrameDimensions::Set`), then `build_file_header` rebuilt the
advertised size as `downsampled × factor`. For any axis that is not a
multiple of the factor that product rounds **up**, by as much as
`factor − 1` (so up to 7 rows/columns at factor 8). libjxl writes the TRUE
size into the `SizeHeader` and lets the decoder's
`DivCeil(xsize_px, upsampling)` recover the coded grid and crop the
upsampled result back down. Verified directly: `cjxl v0.12.0 -d 12` on the
same input writes `ysize = 1105`; we wrote 1106.

**Why it is worse than it sounds.** `auto_resampling` is ON by default and
selects factor 2 at `distance >= 10`, so **no caller opt-in was required**:
any odd-width or odd-height image encoded at `d >= 10` silently came back
the wrong size. Explicit `with_resampling(2/4/8)` hit it at every distance.

**Why nothing caught it.** Every `resampling > 1` hash-lock cell uses a
512×512 fixture. 512 is divisible by 8, so the buggy product equals the true
size in every one of them — including the five cells T1 added on 2026-08-30
specifically because "no lock covered any e ≤ 9 resampling cell". A lock
grid can be complete on the axis you were thinking about and blind on the
one you were not; **dimension parity needs a fixture whose dimensions are
not multiples of the factors.**

**Two doc claims were wrong and are fixed in the same commit.** (1)
`with_resampling`'s rustdoc said "libjxl auto-selects factor = 2 at
distance >= 10. We don't auto-select yet; callers opt in explicitly" — we
have auto-selected for some time, and that stale sentence is what made this
look opt-in. (2) `api.rs`'s inline comment and `VarDctEncoder::upsampling`'s
doc both asserted "the file-header dims still report the original
(pre-downsample) size" as though the multiply achieved it.

**Fix**: `VarDctEncoder::display_dims: Option<(u32, u32)>` carries the true
pre-downsample size from the API (both the one-shot and the streaming lossy
paths) and `build_file_header` prefers it. The `downsampled × factor`
fallback stays for `with_already_downsampled`, where `dims × N` is exactly
what the caller asked for — pinned by its own test so the fallback cannot be
"simplified" away.

**Pinned**: `tests/it/resampling_odd_dims.rs` — odd dims 259×133 / 65×65 /
127×255 × factors {2,4,8}, the auto-resample arm at d ∈ {10,12,15}, a
no-resample control arm, and the `already_downsampled` contract; every cell
checked through **both** jxl-rs and jxl-oxide, and jxl-oxide's render is
asserted to match its own header. Mutation-verified: reverting either
`display_dims` assignment fails the two resampling arms (260×134 vs 259×133)
and leaves the control and `already_downsampled` arms green. No existing
hash lock moved.

**Issue #101 (2026-09-05) is this defect, not a recurrence.** It was filed
against bitstreams from a `zenmetrics sweep --codec zenjxl` run whose zenjxl
build path-patches `jxl-encoder` to THIS checkout (`~/work/zen/zenjxl/
Cargo.toml` `[patch.crates-io]`), and the checkout sat at 5f40694e
(2026-08-28) — before 71e0f6af / 11828823 landed. Verified by parsing the
SizeHeader of every persisted odd-dimension cell in
`/mnt/v/output/zensim/ladder-2026-09-05/grid_native/encoded/jxl/`: 130 of
585 declare +1/+1 = exactly the 13 odd-dim images × 10 distances at d ≥ 10,
while current `main` encodes the same shapes at the source size (pinned
below). Process lesson: a sweep that path-patches a sibling repo measures
that repo's WORKING COPY, not its `main` — `jj git fetch && jj new
main@origin` in the sibling before building the sweep binary, or a fixed bug
re-appears in the data. The issue's second signal — SSIM2 falling from 15.3
to −20.8 between d = 9.9 and d = 10.0 on an even-dim image — is libjxl's own
auto threshold + `d×0.25+0.25` remap (`enc_frame.cc:108-114`, verified in
source 2026-09-05): inherited behaviour, not a divergence. Extra coverage
landed as `tests/it/resampling_odd_dims_streaming.rs`: the streaming
`LossyEncoder` path, Rgba8, multi-group coded cells (513×769 → 257×385),
streaming == one-shot byte identity (also for `already_downsampled`), an
`#[ignore]` djxl leg and a decoder-independent SizeHeader bit parse. That
last cell caught a REAL residual: the streaming `LossyEncoder` ignored
`already_downsampled` (documented inline as "does not honour" it) — it
downsampled pre-downsampled input again and advertised the CODED size
(300×200 where one-shot says 600×400). Fixed the same day: the streaming arm
now carries the one-shot guard; byte-identical everywhere else.

### RESOLVED 2026-08-30: lossy `with_resampling(N>1)` + alpha emitted an UNDECODABLE stream (`ec_upsampling` left at 1)

**Status**: RESOLVED same day. Found by the new `resampling` hash-lock
cells (T1); independent of the domain bug below, and older than it.

[PROVEN] `vardct/bitstream.rs:3497` hardcodes
`fh.ec_upsampling = vec![1; num_extra_channels]`, but the lossy
resampling path DOES downsample alpha by `effective_resampling`
(`api.rs` both call sites → `box_downsample_alpha_u8`). So an RGBA encode
at `with_resampling(2)` writes colour `upsampling = 2` alongside
`ec_upsampling = 1`, which the spec forbids — jxl-oxide rejects the
header outright: `ValidationFailed("EC upsampling < color upsampling,
which is invalid")`. libjxl defaults `ec_resampling` to `resampling`
(`enc_frame.cc:118-120`) and then hard-clamps `ec_resampling =
max(ec_resampling, resampling)` (`enc_frame.cc:2658-2659`) before filling
`extra_channel_upsampling` with it (`enc_frame.cc:461-463`). Repro (before
the fix): encode any `PixelLayout::Rgba8` buffer with
`LossyConfig::new(1.0).with_effort(7).with_resampling(2)` and parse the
result with jxl-oxide. **Both** reference decoders reject it, so this was
never a jxl-oxide quirk — jxl-rs fails the same stream with
`InvalidEcUpsampling(2, 0, 1)` (measured by reverting both fix layers
under `effort_ladder_tiers::resampling_every_shape_decodes_in_both_decoders`).
The modular `--ec_resampling` half-res-alpha path (`with_dim_shift`) is a
*different* feature and was not implicated.

**Fixed** by writing `ec_upsampling = upsampling` for every extra channel
(safe because non-alpha extras are rejected outright at `resampling > 1`
and alpha is downsampled by exactly that factor), plus a
defence-in-depth refusal in `FrameHeader::write`: serializing
`ec_upsampling < upsampling` now returns a named `InvalidInput` instead of
emitting a header no decoder accepts. `resampling == 1` is untouched
(`max(1)` is the identity), so 58/58 pre-existing locks stayed
byte-identical and only `lossy_mg_rgba_512x512_blocky_r2_e7` — the cell
that exposed this — was added. Regression:
`api_tests::test_lossy_with_resampling_and_alpha_signals_ec_upsampling`
covers both api entry points × r2/r4/r8 and is mutation-verified (reverting
the one line fails it).

**The lesson is the lock-coverage one again**: this shipped unobserved for
as long as `with_resampling` + alpha has existed, because no hash lock
covered ANY `resampling > 1` cell, let alone an RGBA one. Two distinct
bugs — a wrong colour domain and an invalid header — fell out of adding
six cells. When adding a feature knob, add a lock cell for each *shape* it
can produce (here: colour-only vs colour+alpha), not just one.

### RESOLVED 2026-08-30: e≤9 `with_resampling(N)` downsampled in the WRONG domain (linear RGB, decoder upsamples XYB)

**Status**: RESOLVED — owner-approved byte move, landed with T1.

[PROVEN] The decoder's upsampling stage runs on the XYB planes BEFORE
the inverse color transform (libjxl `dec_cache.cc` adds
`GetUpsamplingStage` ahead of `GetXYBStage`; jxl-oxide matches), and
libjxl's encoder downsamples the OPSIN image — `DownsampleColorChannels(
..., Image3F* opsin)` at `enc_frame.cc:740-763`, called at `:1648` after
`ToXYB` converted `color` in place at `:1610`, and it dispatches sharper-2×
**and** the plain box for 4×/8× on that opsin image. Our e≤9 resampling
path (box 4×/8× + sharper 2×, `api.rs` both call sites) downsampled
**linear RGB pre-XYB**; averaging does not commute with the XYB
nonlinearity, so the round trip could not compose.

Fixed by moving the box + sharper wrappers into the opsin domain, the
same shape `e3a54d7e` used for the e≥10 iterative path: the two shared
helpers `to_opsin_planes` / `from_opsin_planes` in `vardct/resampling.rs`
now front all three wrappers (the iterative one was refactored onto them
byte-identically). **Correction to the pre-fix version of this entry**: it
quoted 19.68/30.20 vs 7.20/10.66 from two single cells at d1.0 — the
grid measurement is smaller and covers more (4 × CID22-512 × d{1,2,4,7,10}
× e{1,3,5,7,9,10} × r{2,4,8}, `benchmarks/jxl_resampling_domain_2026-08-30
.{tsv,meta,md}`):

| resampling | butteraugli | bytes |
|---|---|---|
| 2× (e1–e9) | −33.6 … −41.2 % | −6.0 … −20.2 % |
| 4× (all efforts) | −3.4 … −10.1 % | −1.3 … −2.6 % |
| 8× (all efforts) | −4.1 … −7.7 % | −1.2 … −2.7 % |

Both axes improve at once, and 2× now lands at cjxl's score (e7 13.95 vs
cjxl 14.46). The box change also moves e10/e11+ `r4`/`r8` — the box kernel
is effort-independent, so "e≤9" describes the *sharper* half only. `r2 e10`
is untouched (iterative, already correct): its lock is byte-identical.

On the two cells this entry originally cited — the repro is still
`cargo test -p jxl-encoder --release --test it
effort_ladder_tiers::iterative_downsample_cjxl_differential -- --ignored --nocapture`
— e9 sharper goes **19.68 → 11.52** (CID22-512 1025469, 15516 B) and
**30.20 → 14.51** (1044329, 40784 B). e9 sharper remains worse than e10
iterative (7.20 / 10.66) and that is BY DESIGN, not a residual bug: the
adjoint refinement is a real kernel improvement, which is exactly why
libjxl gates it at `kGlacier`. What was fixed is the domain; the
kernel gap is the effort ladder working as intended.

**Why it survived**: NO hash lock covered any `resampling > 1` cell below
e10. Five were added with the fix — `lossy_mg_rgb_512x512_noise_{r2_e3,
r2_e7,r2_e9,r4_e7,r8_e7}`. Regen evidence: of the 53 pre-existing lines,
**53 were byte-identical**, including every e1–e9 `resampling == 1` cell
and `r2_e10`; only the 5 new lines appeared. The r4/r8 *noise fixture*
cells score +1.06 bfly (worse) — a degenerate fixture (an 8× box of
per-pixel uniform noise is a constant; butteraugli on it is not signal),
not a regression; the corpus grid is the evidence.

### RESOLVED 2026-06-13: 12 MP HDR encode failed at 2 GiB cap — budget over-count + too-low default

12 MP PQ-HDR e9 d4 failed with `memory budget exceeded: requested 144 MB on
top of 2.13 GB (cap 2147483648)`. Measured: real peak RSS is ~2.14 GB
(byte-identical output 2820230) — NORMAL for VarDCT at 12 MP (libjxl `cjxl`
v0.12 uses 1.23 GB at e7 → **3.42 GB** at e9 on the same file; we're lighter
at e9). Two real defects: (1) the `MemoryBudget` tracker over-counted —
the buttloop's `TransformOutput`/recon/VDP2-ref buffers used
`reserve_permanent` so the reservations persisted into the post-loop entropy
phase after the buffers dropped (and the loop's `TransformOutput`
double-counted the base one — they never coexist), inflating the budget peak
to 2.99 GB vs 2.14 GB real; (2) `Limits::DEFAULT_MAX_MEMORY_BYTES` was 2 GiB
— too low for ≥ 11 MP. Fix: all four sites → RAII `BudgetGuard` (peak
2.99 → 2.55 GB, −438 MB, byte-identical; hash-locks 48/48, byte-lock 5/5);
default cap 2 GiB → 4 GiB. The `issue_54` / `w44_audit_2` no-spurious-OOM
tests were pinned to an explicit 2 GiB cap so the 4 GiB default doesn't blunt
them. Do NOT scale the default cap with image dimensions — that defeats the
DoS bound (a huge upload would get a huge cap). For trusted batch, callers
set `Limits::with_max_memory_bytes` higher (or `Some(u64::MAX)`).
**Follow-up 2026-06-14: the default cap is now PATH-AWARE** — lossy stays
4 GiB, lossless is 8 GiB (`DEFAULT_MAX_MEMORY_BYTES_LOSSLESS` +
`default_max_memory_bytes(is_lossless)`), because lossless tree-learning is
~440 B/px (≈ 5 GB at 12 MP) so a flat 4 GiB rejected ordinary ≥ 9 MP
lossless encodes. Both remain fixed ceilings (still not dimension-scaled);
the 5 internal budget-cap sites select by path; explicit
`with_max_memory_bytes` still wins. Commit nvupmply.
**Update 2026-08-28 (#96):** the lossless band is re-anchored on a
three-class grid after the August memory reductions — e7–e8 128 B/px,
e9 160, e6 92, alpha +72, effort-dependent intercepts
(`benchmarks/jxl_lossless_band_2026-08-28.{tsv,meta}`); the "~440 B/px"
figure above is the 2026-06 measurement. At the 8 GiB lossless cap the
whole-image path now admits up to ~65 MP at e7.

### RESOLVED 2026-06-11: `gpu-butteraugli` did not compile — two cubecl universes

The workspace patched crates.io `cubecl-*` to the lilith/cubecl git fork
while zenmetrics' GPU crates had migrated to the renamed
`zenforks-cubecl-*` 0.10.1 crates.io publication: `Butteraugli<R>`
bounded on zenforks' `Runtime`, our `CudaRuntime` came from the git
lineage → E0277/E0599. Fixed by dropping the git patch entries and
re-aliasing the member dep `cubecl = { package = "zenforks-cubecl",
version = "0.10.1" }` — the same aliases zenmetrics uses. All GPU
features (`gpu-butteraugli`, `zensim-loop`, `cvvdp-loop`) and the default
workspace now compile; hash-locks 40/40.

### RESOLVED 2026-06-10: env-var runtime-override tests flaked the `it` binary under parallelism

`content_class_dispatch_with_patches_false_respects_opt_out` failed in
full parallel runs, passed in isolation: 9 files mutated process env
(`set_var`/`remove_var`) while dispatch-sensitive roundtrip tests read
those overrides live mid-encode. Fixed structurally: the 9 mutator
modules moved to the separate `env_overrides` test binary
(`tests/env_overrides/`, process-isolated — cargo runs test binaries
serially, nextest gives one process per test) with an in-binary
`env_serial()` mutex taken by every `#[test]` (42 fns). Same isolation
contract as the standalone tuning-override targets. New env-mutating
tests go in `env_overrides`, never in `it`. nightly.yml corpus-gate
invocation carries `--test env_overrides` alongside `--test it`.

### RESOLVED 2026-06-10: `just rd-regression` red — was a one-time CID22 auto-download

The red run's "failed to open" cells were the 5 CID22-512 images, which
`codec_corpus::Corpus::get("CID22/CID22-512/training")` downloaded DURING
that first failing run; the immediate re-run is green 2/2 (13.9 s warm).
frymire's post-2c drift is FAVORABLE and within tolerances — no baseline
regen needed. (The initial diagnosis blaming a missing
`clic2025/validation/` dir was wrong for rd-regression — that path was only
referenced by ignored/visual tests + the fresh_encode example; the corpus
renamed it to `clic2025/training/`, and all 15 stale refs were re-pointed
the same day.)

## Investigation Notes

### 2026-10-07: a JPEG transcode's render is not the JPEG's decode, by spec

[PROVEN] A report that zenjpeg JPEGs transcode to JXL files rendering up to
45 levels from the JPEG decode is not an encoder bug: on all 8 inputs (e7
and e9) djxl renders our transcode byte-identically to libjxl v0.12's `cjxl
--lossless_jpeg=1`, and JBRD reconstructs byte-exactly. The gap is decoder
semantics: no per-sample Y/Cb/Cr clamp before YCbCr->RGB (up to 39 alone),
default AC quant bias (unsignallable: `opsin_inverse_matrix` needs
`xyb_encoded`), and float chroma-from-luma at 4:4:4 (the only
encoder-controlled term; CfL off lowers 1407 q90 4:4:4 from 39 to 8, but
8370 q30 stays 36). A spec model reproduces every render within ±1. Do not
chase "transcode pixels != JPEG pixels" in the encoder; JPEG-identical pixels
come from JBRD + a JPEG decoder. jxl-oxide fork `08395e61` panics
reconstructing 4:2:0 progressive transcodes, libjxl's included
(single-component scan geometry in `jxl-jbr`); djxl is exact.
[Record](benchmarks/jpeg_transcode_render_vs_jpeg_2026-10-07.md),
`just jpeg-render-attribution`, regression test
`jpeg_cfl_reference_zenjpeg_styles_match_libjxl_render_and_reconstruct`.

### 2026-09-26: #95 wide-integer validation scope

The 17–31-bit grayscale regression now covers 40x30 and multi-group 259x17,
with the existing float-output tolerance unchanged and explicit finite/sample-
count checks. Its name now says `decodes_within_f32_output_precision` rather
than claiming exact recovery. The RGB/RGBA and RCT-budget tests now fully render
through jxl-rs as well as djxl. All seven wide-integer tests and all three
admission tests pass against the pinned closure. The selected decoder checks
cover 38 streams; the encoder-sensitivity tests remain separate.

The pinned jxl-rs 0.4.3 public `JxlDataFormat` exposes U8/U16/F16/F32, not raw
wide integers. Exact source-bit recovery through both decoders is still an
open #95 acceptance criterion; these changes do not prove it or add input
layouts. Reproduce with `just wide-integer-check <pinned-manifest>`.

Sharing the decoder helper initially exposed its probe-only sRGB conversion
as dead code when `__internal_recon_hook` was enabled. The conversion now
lives beside its sole caller, with its body unchanged. `just triage-hook-lint
<pinned-manifest>` checks both probes and the integration target together
under that feature and passes with warnings denied.


### 2026-09-24: pre-publication API and release gates

[Current audit](docs/RELEASE_0.4.0.md#september-24-pre-publication-audit)
records the tested source, exact coverage and unresolved release gates.
Workspace all-targets/doctests/Clippy, 580 expert/JPEG/HDR integration tests,
nine feature compile configurations, both real-image RD gates, all five
resource tests and explicit djxl odd-size streaming resampling pass against
the CI-pinned source closure. Missing corpus invocations failed; the correct
resource corpus root on this Mac is `~/Library/Caches/codec-corpus/v1`.

Independent rustdoc semver comparison confirms the approved Custom gate
fields break exhaustive struct literals. Its other warning concerns shifted
ValidationError discriminants; an actual numeric-cast probe fails E0605
because the enum contains data. Committed API inventories are stale; ARM
regeneration must not replace the x86 SIMD inventory. The attempted
cross-target inventory produced an implausible public/internal split and
was not accepted. Snapshot expectations are unchanged. Direct registry
validation still fails on unpublished `butteraugli ^0.9.4`; passing the
pinned source build does not qualify package publication. Full logs and
proposed snapshot diff: `~/tmp/jxl-prepublish-2026-09-24/`.

### 2026-09-24: pre-publication changed-path matrix

`tests/prepublish_matrix.rs` exercises 1,080 lossless and 1,080 lossy
RGBA cells: nine dimensions (including one-pixel axes, 255/256/257,
259x133 and 2049x9), eight pathological patterns, a CID22 photograph and
frymire graphics. Twelve configurations per path cover strict/Zen,
effort boundaries, Huffman/ANS, forced WP modes, sectioned/squeeze and
progressive settings. This is a selected interaction matrix, not the full
Cartesian product. Automatic resampling is explicitly disabled so exact
alpha is the contract; resampling has separate tests.

Both the default-plus-parallel and minimal std/expert builds pass the entire
matrix: 4,320 streams fully decode through the primary Rust decoder and pinned
djxl v0.12. All 1,080 lossless pairs across builds are byte-identical. Both reproduce exact lossless RGBA and exact lossy alpha.
Strided and packed encodes agree; lossless streaming is byte-identical.
`just prepublish-matrix <photo> <artifacts> <pinned-manifest>` retains
streams, reference PNGs, diagnostics and per-cell hashes. Missing inputs
fail. The first run used CID22 validation 3156482; logs and outputs are at
`~/tmp/jxl-prepublish-2026-09-24/`. This does not measure lossy color quality,
wide samples, GPU execution, or every public setting combination.

### 2026-09-24: pre-publication process-wall and retained-stream audit

Five interleaved repetitions compare `f4bfa242` with `cfd6ef0a` on this
ARM64 Mac, using the same current CI-pinned dependency closure in both
builds. Two natural sources (photo/document), four sizes (64/256/1024/2048),
efforts 3/7/9 and threads 1/4 produce 48 cells each for lossless, Zen d1
and strict d4. These are process-wall measurements including image IO,
not a fleetwide quality or performance qualification. No native-CPU flags.
Per-cell medians range -7.11%..+2.30% lossless, -10.81%..+1.78% Zen,
and -38.86%..+2.19% strict. Tiny cells include millisecond process overhead.
The dated `benchmarks/prepublish_*.tsv` and companion `.meta` files preserve
all cells, source hashes, binary hashes and commands.

All 96 lossless/Zen cells are byte-identical. Ten strict e7 cells change
bytes; the identity harness correctly returns failure for that arm. The
old 1024 photo stream fails Rust decoding with `AnsChecksumMismatch`;
djxl rejects all five distinct changed baseline streams. Current output
succeeds. All 76 distinct current source/stream pairs fully
decode in the primary Rust decoder and djxl v0.12, with exact lossless
pixels. `just prepublish-perf-roundtrip <newline-separated-tables>
<pinned-manifest> ours_sha256` validates current outputs independently;
the default `both` checks both revisions and does not forgive old failures.
The grayscale source requires expanding the decoder's gray+alpha output
before comparison, preserving each sample. No image-format assumption is
substituted for a pixel check.

Build trap: a shared Cargo target's final CLI path retained the baseline
executable when the current export reported fresh. Identical binary hashes
caught this before accepting timings. That partial run is retained as
`*.invalid-same-binary`; accepted current timings use an isolated target
and distinct binary hashes. Never infer binary identity from Cargo's
freshness message when switching source exports.

### 2026-09-24: forced WP float-extreme validation

`lossless_float::forced_wp_float_extremes_match_rust_and_libjxl` passes
40 cells: f16/f32, 31x17 and 259x17, Zen/Libjxl and all five forced WP
modes at e7. Both jxl-rs and djxl v0.12 reproduce every finite sample's
bits, including signed zero, subnormals and the largest finite values.
The reference check reads PFM samples with their declared endianness and
bottom-up row order; it does not merely check decoder acceptance.
`just prepublish-float <pinned-manifest>` reproduces the check and retains
the streams, PFM output and reference diagnostics under `~/tmp/`.
This selected grid excludes NaN/infinity payloads and other effort levels.

### 2026-09-24: lossless strategy wiring

The owner approved replacing the CLI rejection/invariance contract once the
strategy controls real policies. `LosslessConfig` now resolves the existing
registry's `lossless_tree_self_repair` and
`lossless_large_tree_bucket_reduction` gates. Zen presets preserve both;
Libjxl disables both; Custom selects each independently. The CLI passes the
strategy to still-image and animation lossless configs. Explicit internal
parameters retain precedence over the image-size bucket adapter.

The self-repair strategy permission precedes the legacy OnceLock environment
override, so `JXL_TREE_SELF_REPAIR=1` cannot re-enable a disabled gate.
The shared modular learner still differs in sampling, predictor selection
and split cost; this increment is not full lossless v0.12 byte parity.
Validation: resolver boundaries and all four Custom combinations pass;
a child process proves the legacy environment cannot bypass the strict gate.
Sixteen real-image cells (four strategies, e5/e9, 64x64 and 259x133) fully
decode pixel-exactly through Rust and djxl v0.12, and streaming bytes match.
CLI tests cover all six spellings in both orders and API byte agreement.
All 75 lock/drift tests, 1,618 library tests, both RD regressions, workspace
all-target Clippy and expert lib/test Clippy pass without relocking.
`just lossless-strategy-check <manifest>` reproduces the focused checks.

### 2026-09-24: lossless oracle RCT/palette candidate axes (#24)

The existing oracle now accepts `--rct-ids search,0..41` (an explicit comma
list, not range syntax) and `--palette-modes auto,off`, alongside WP modes.
`auto` permits the existing palette decision; it does not force a transform.
`off` disables multichannel palettes and global/group ChannelCompact through
existing setters. Defaults retain the original 16 cells and scalar seeds.
Schema v4 records RCT/palette choices in each row and the artifact manifest;
u16 cell IDs cover all 8,256 combinations without wrapping at 256.

Three example tests pass, including all resolved categorical controls and
26 real single/multi-group encodes reconstructed exactly by Rust and djxl.
Eight CLI controls pass, including 320 distinct cell IDs, artifact hashes and
invalid/duplicate-mode refusal. Exact-example Clippy passes. This supplies
candidate controls, not an oracle-benefit result or a trained picker.
All 75 lock/drift checks, 1,618 library tests and workspace all-target
Clippy also pass unchanged. The pending trainer extension needs explicit
sibling/public-API approval; no trainer or model was changed here.

### 2026-09-24: approved explicit WP selection (#24)

`LosslessInternalParams::forced_wp_mode` selects modes 0..=4 in the existing
learned lossless paths. It takes precedence over WP search length; unset
preserves the existing defaults. Values 5 and 255 are rejected by sparse and
resolved validators and by both one-shot and streaming input admission.
Global/squeezed trees and sectioned metadata/probe/group trees all consume the
selection. Fixed-tree encodes do not use it. No new strategy or model is added.

`modular::forced_wp_tests::every_mode_reaches_wire_and_both_decoders` observes
actual production WP header bits against five frozen values, then fully decodes
real frymire crops through the primary Rust decoder and djxl v0.12. All 60
cells pass: 5 modes x 2 sizes (64x64, 259x133) x squeeze on/off x sectioned
Off/On/Hybrid. The matrix passes both with and without parallel support.
The header observer exists only in native expert library tests and does not
change encoding choices. `just forced-wp-check <manifest> [features]` reproduces.

The oracle harness accepts `--wp-modes search,0,1,2,3,4` (default `search`),
records the choice per cell and in provenance, and uses schema v3. Its six CLI
controls include 32 forced-mode cells with verified persisted artifacts.
These controls expose candidate choices; they do not qualify a trained picker.
Validation also passes all 75 lock/drift checks, 1,618 default library tests,
both real-image RD regression tests and workspace all-target Clippy. Expert
lib/test Clippy reports only three existing constant-chunk warnings in
`tests/it/empty_modular_section_roundtrip.rs`; the new library tests are clean.

### 2026-09-24: lossless picker oracle harness recovery (#24, partial)

`lossless_pareto_calibrate` is registered with
`__expert,parallel,learned-admission`. It retains every successful JXL by
SHA256, records that key in each result row, verifies source-file hashes,
and refuses existing output files. Input/encode/write failures now fail the
process instead of skipping inputs, dropping encodes or ignoring writes.
The artifact `_MANIFEST.json` binds source commit, binary and input-manifest
hashes, feature columns and run configuration. Custom size keys include the
requested size; the old shared `custom` key could collide when joining rows.
Integer feature values retain their integer spelling rather than coercing
through f32. Outputs use schema `lossless-picker-oracle-v2`.

Reproduce with `just lossless-oracle-build <pinned-manifest>`,
`just lossless-oracle-check <pinned-manifest>` and
`just lossless-oracle-cli-check <binary>`. The build recipe sets
`JXL_BENCH_COMMIT`; a binary built without it refuses a sweep. Two Rust tests
cover preserved corrupt artifacts and pixel-exact real-image reconstruction
in the Rust decoder and djxl v0.12 at 64x64 and 259x133. Five CLI tests cover
all 16 anchor cells' artifact hashes/lengths, provenance, overwrite refusal,
missing/changed sources, empty selection and distinct custom-size keys.
All 75 lock/drift tests, 1,618 library tests (29 existing ignores), exact-example
Clippy and workspace all-target Clippy pass against the pinned sibling closure.

This is oracle collection infrastructure, not a trained or qualified picker.
The retained 16 cells vary LZ77/squeeze/patches; scalar knobs vary search
budgets. That original v2 grid did not force RCT IDs, WP modes or palette choices as #24's
proposed picker requires. No model, policy threshold or default changes.
Owner decision on September 24: defer picker tuning and oracle qualification
until the fleetwide encode run. That run must compare measured e7/e9 baselines
and oracle candidates on content-stratified held-out inputs, with dense size
coverage before fitting a learned model. Single-worker timing is the default;
concurrent-worker timing is not isolated latency. No compression or runtime
improvement is claimed from the smoke cells.

Source audit of the next step: `forced_rct` and
`with_modular_palette_colors(Some(0))` already cover RCT selection and palette
refusal. `wp_num_param_sets` only searches a prefix of WP modes; forcing modes
1–4 needs a new explicit expert control, which requires owner API approval.
The pinned `zenpicker-train/src/pareto_dataset.rs::build_picker_dataset_with`
uses quality reach and encoded bytes, and does not read `encode_ms` or a time
budget. A size-only bake cannot establish #24's wall target. Do not call the
recovered harness a direct input to a time-budgeted trainer or silently replace
that objective. The owner approved `forced_wp_mode: Option<u8>` and
`ForcedWpModeOutOfRange` on September 24.

The approved sibling trainer extension is now on `zenanalyze/main`:
`01088356` adds `build_picker_dataset_with_time_budget` through the same loader
and winner selector; `6bbcacb1` adds paired CLI/recipe time columns and records
the constrained objective in training/export/evaluation manifests. Candidates
must meet quality and measured encode time <= a consistent per-rendition budget.
Bytes and scalar labels follow the same eligible winner; invalid timings or an
image/target with no eligible candidate fail. Existing builders stay unchanged.
All 27 standalone trainer tests, scoped formatting and all-target Clippy pass.
The oracle TSV still needs a training view with measured e7 baselines, feature/
selection overhead charged against the <=1.5x budget, and an e7 fallback.
No model has been fitted, qualified or adopted. Tuning waits for the owner’s
fleetwide encode run; no fleet launch is part of this infrastructure change.



### 2026-09-24: shared ANS normalization tables

`AllowedCountsCache::new` constructs only input-independent allowed-count
and fixed-point logarithm tables. Production histogram builders, uint-config
trials and strict cluster-cost queries now borrow one immutable `OnceBox`.
The public constructor, normalization arithmetic and strict/legacy cost flag
are unchanged. Initialization may race; `OnceBox` retains one result and drops
losing allocations. The retained data has fixed size and contains no pixels.

The initial validation passes all 75 lock/drift checks, 1,618 library tests
(29 existing ignores), default workspace all-target Clippy and the no-default-
features build. The latter emits 30 warnings. The sectioned harness
also reconstructs exact real-image pixels in both decoders at 64×64 and
259×133; its six driver tests cover failures and alternating binary order.
Both real-image RD regression tests pass unchanged. The interleaved bar has
19/19 repeated binary pairs byte-identical. Timing does not establish a broad
speedup: e9/t8's initial 1.027× paired median becomes 1.002× in seven follow-up
pairs, with substantial variation. The e7 1.3× target remains unmet at t1/t8.
[Measurements and scope](benchmarks/ans_tables_shared_2026-09-24.md).
Logs: `~/tmp/jxl-exact-cleanup/shared-ans-2026-09-24/` and
`~/tmp/jxl-backlog/shared-ans-*`.

Source-history finding, kept separate from this allocation change:
`0784632b` changed the normal kBest uint-config candidate cost from its earlier
Shannon/header estimate to normalized ANS cost. The part-18 `libjxl_costs=false`
branch preserves the pre-part-18 normalizer, not the pre-part-3 estimator.
No estimator is reverted here. Attributing the September sectioned wall/byte
change to that earlier cost change needs its own controlled comparison.

### 2026-09-24: sectioned performance harness evidence repair

`scripts/sectioned_k_bar_cell.sh` previously used unpinned `cjxl`, ran all
reference repetitions before the Rust arms, discarded Rust stderr and could
stat an old output after reference failure. It now resolves through the shared
v0.12 guard, alternates reference/Rust order and Rust arm order, retains complete
logs, refuses existing result files and stops on failed commands. The existing
comparison still labels reference **process wall** versus Rust **encode wall**;
those are different timing scopes and must not be presented as equal scopes.

`sectioned_k_corpus` now requires `ARTIFACT_DIR` for encoding modes and retains
both warmup and measured outputs by SHA256 outside the timed region. Sweep TSVs
include `encoded_sha256`; phase logs carry both hashes. Three driver regression
tests cover failed reference/probe processes and preserved prior results.
The persisted-output regression reconstructs exact real-image pixels through
zenjxl-decoder (jxl-rs lineage) and djxl at 64×64 and 259×133. The small driver
smoke produces all 24 expected rows with matching artifact hashes. This is
harness validation, not a new wall-bar measurement or predictor-policy change.
Reproduce with `just sectioned-harness-check <pinned-manifest>`; logs and smoke
artifacts live under `~/tmp/jxl-backlog/sectioned-harness-*`.

### 2026-09-24: permanent pixel-loss dump regression

The old `w45_loss_vs_dumped_inputs` test returned successfully without its
local mask dump and only printed losses when the files existed. The three
8×8 mask regions and nine error blocks are now frozen as f32 bit patterns in
`jxl-encoder-simd/src/pixel_loss_fixtures.rs`, with original-file SHA256s.
`pixel_domain_loss_frozen_blocks_match_eighth_power_sum` asserts each channel
against a separately accumulated f64 sum of the f32 eighth-power terms, across
packed/padded mask strides and every dispatch permutation available on the host.
NaN padding makes out-of-region reads fail. Power, offset and stride mutations
all fail the assertions. This checks the numerical kernel, not image quality
or complete reference-encoder parity. Production arithmetic is unchanged.
The SIMD suite passes 194/194; encoder lock/drift checks pass 75/75 and library
tests pass 1,618 with 29 existing ignores. Logs:
`~/tmp/jxl-backlog/pixel-loss-{fixtures,simd-suite,mutation-*}.log` and
`~/tmp/jxl-exact-cleanup/pixel-loss-fixtures-2026-09-24/`.

### 2026-09-24: encoder lint repair for the exact bookmark

The push filter excluded `libjxl-exact`, and manual dispatch returned HTTP 422.
Run 36058898611 then confirmed workflow rejection before any jobs: three plain
YAML `run` scalars ended test filters with `::`, which YAML treats as a mapping
separator. Folded scalars preserve the commands and parse successfully. The
push filter now includes `libjxl-exact`. This fixes workflow admission;
platform CI results must still be checked separately.
The entropy/MA lint cleanup preserves indexed ranges, iteration order and
short-circuit behavior. Its 75 lock/drift checks and 1,618 library tests pass
(29 existing ignores); workspace all-target Clippy still reports the separate
VarDCT, argument-count and test-helper diagnostics. No allowance or expected
hash was changed. Logs: `~/tmp/jxl-exact-cleanup/lint-entropy-2026-09-24/`.
The next cleanup groups resolved ANS build choices in an internal
`AnsBuildOptions` value at all nine callers; it adds no public API or strategy.
The same 75 checks and 1,618 library tests pass. Its all-target lint run clears
the ANS argument-count and test repeat diagnostics; VarDCT and SIMD test
failures remain. Logs: `~/tmp/jxl-exact-cleanup/lint-ans-options-2026-09-24/`.
The VarDCT continuation pairs dimensions at two internal helper boundaries
and retains every dispatch flag, arithmetic expression and diagnostic order.
All 75 lock/drift checks and 1,618 library tests pass again. Workspace all-target
Clippy now reaches only the two pre-existing `pixel_loss.rs` dump-reader
errors. Logs: `~/tmp/jxl-exact-cleanup/lint-vardct-fixed-2026-09-24/` (tests)
and `lint-vardct-2026-09-24/` (lint).
After the SIMD probe repair and the planar scoring example's iterator cleanup,
`cargo clippy --locked --workspace --all-targets -- -D warnings` passes locally.
The 75 lock/drift and 1,618 library checks remain unchanged. Formatting initially
failed on 58 hunks across 20 files. The owner approved the separate formatting
patch on September 24; every resulting file exactly matches rustfmt applied to
its parent version. The workspace format check, all 75 lock/drift checks and
1,618 library tests pass after applying it. No format gate or expected hash was
changed. Logs: `~/tmp/jxl-exact-cleanup/approved-format-2026-09-24/` and
`~/tmp/jxl-backlog/encoder-format-approved-proof.json`.
The corrected CI dependency closure also passes default all-target Clippy,
75 lock/drift checks and 1,618 library tests (29 existing ignores).
The all-target workspace run passes 1,638 feature-unified encoder library
tests and 508 integration tests, then initially stopped on the CLI lossless
strategy contract disagreement, now resolved with owner approval (see Resolved Bugs). Logs:
`~/tmp/jxl-exact-cleanup/ci-pins-fixed-2026-09-24/` and
`~/tmp/jxl-backlog/encoder-ci-pins-workspace.log`.
Both real-image RD regression tests also pass with unchanged expectations
against this closure (`~/tmp/jxl-backlog/encoder-ci-pins-rd.log`).

### 2026-09-27: #110 production LZ77 keep-best

The typed `lossless_lz77_keep_best` strategy gate selects at the lossless
production coding boundary. Zenjxl/Aggressive enable it; LeanFaster/Libjxl
disable it. Custom can choose explicitly. Production no longer reads
`JXL_LZ77_KEEP_BEST`. The method gate requires learned ANS plus Greedy/Optimal,
with an explicit effort >= 8 gate; explicit RLE/Huffman/LZ77-off/faster-decoding wins.
The existing result (including final Optimal tokens), plain, Greedy and the
three-entry bucket candidate compete using actual ANS settings, LZ77/tree/group
headers, per-section flushes and TOC costs. Ties retain the incumbent;
serialization errors propagate. Selected tokens and their histogram travel
together to emission; shared global histograms are measured jointly.

Strict Libjxl, lossy/ICC, explicit RLE, Huffman and LZ77-off remain outside
this policy. Squeezed/global/local learned pixel streams participate;
Hybrid retains its global baseline and compares improved local alternatives.
Sectioned meta-only coding is unchanged. The strategy follow-up replaces the
original environment opt-in; candidate construction and cost arithmetic stay unchanged.

On 256-square derived-f32 crops, frymire falls 60,333 to 54,222 bytes;
terminal keeps 22,072 bytes, rejecting the 23,018-byte bucket alternative.
The archived 29,702-byte terminal result was its estimator falling back to
plain tokens; it was not the size of the unfiltered bucket parse.
The 70-pair real-image gate covers u8/u16/f32, e8/e9, 64/256/259 pixels,
global/squeeze/local/Hybrid and strict/lossy controls. Both decoders fully
render all 140 outputs with exact lossless samples; float streaming matches
one-shot bytes in 48 additional encodes. No pair grows; strict and lossy
controls retain their hashes. This is selected regression coverage, not a
full default-adoption corpus or performance qualification.
[Evidence, scope and reproduction](benchmarks/lz77_keep_best_2026-09-27.md).
[Paired timing](benchmarks/lz77_keep_best_timing_2026-09-27.md) measures
96 cells on ARM64: 7 shrink, 89 stay identical. At 64/256 pixels integer
median overhead is 13.2% e8 / 12.5% e9; derived-f32 is 4.0% / 3.8%.
The 1–4 MP photo/document global cells add 7.1–13.6% at one thread;
1024² photo at four threads adds 27.1% e8 / 24.7% e9. Squeeze/local/Hybrid
259-pixel cells add 9.0–22.4%. This is selected coverage, not broad rate/time
qualification, and is the reason LeanFaster remains outside the search.
The typed-policy follow-up passes all 75 unchanged lock/drift checks,
1,625 default library tests, full workspace tests/doctests, workspace all-target
Clippy and both real-image RD regressions against the pinned sibling closure.
The production gate's 140 output hashes match the original opt-in implementation;
the obsolete environment variable cannot override the typed choice.

### 2026-09-24: #110 bucketed greedy adoption fails the byte screen

September 27 re-audit: all 72 screen artifacts still match their recorded
sizes and hashes. The separate September 9 rejection-rate grid was falsely
labeled all-strata; its 40 inputs were general photographs 1000..1039 only.
The then-current opt-in comparator omitted the LZ77 header and did not recheck
the Optimal path's final stream; production clustering context differed from
its isolated comparison. The September 27 implementation below replaces it.
These audit findings were source-verified limitations, not a compression measurement. [Audit and next experiments](benchmarks/issue103_110_audit_2026-09-27.md).

The post-v0.12 bucket matcher was implemented and screened at capacities
1/3/7/15/31. All five grow a real terminal screenshot's 256×256 lossless-float
cell from 22,072 to 29,702 bytes, while some other float cells improve.
All 24 float outputs from the six arms reconstruct exact source bits in both
jxl-rs and djxl v0.12. Another sixteen float outputs at 64×64 and multi-group
259×259 also reconstruct exactly. The three-entry candidate passes 1,621
library tests, but moves the existing e8 tiled RGB lock from 72,849 to 73,177
bytes; the other 74 lock/drift checks pass. No lock was changed.

This rejects unconditional adoption, not every possible future selection
policy. The broader default-calibration grid was not run after this failure;
the block-ordered timing is not a performance verdict. The prototype changes
the shared Greedy dispatcher, which also serves strict VarDCT tree coding and
ICC, so it is not shipping-ready lossless-only wiring. Preserve the current
matcher in production. Candidate code, exact corpus hashes, artifacts and
reproduction are recorded in
[the rejection screen](benchmarks/lz77_bucket_screen_2026-09-24.md) and
`abandoned/issue110-bucket-default`.

### 2026-09-24: #110 LZ77 comparison evidence

The old `scripts/lz77_hash_ab_join.py` called equal byte counts
"byte-identical" and intersected cell keys, silently dropping missing cells.
Its legacy TSVs have no hashes, so they establish size equality only.
The analyzer now distinguishes size matches from SHA256 identity and refuses
duplicate or unpaired cells. `examples/lz77_hash_ab.rs` retains each encoded
file by SHA256, records its path and source SHA256, and keys sources by relative
path rather than basename. `--verify-artifacts` checks the recorded bytes on disk.
Six analyzer regressions include same-size/different-byte data and artifact
corruption. `just lz77-artifact-check <label>` checks eight real frymire cells
at 64 and 259 pixels, covering lossless u8/u16/f32 and lossy u16. This verifies
the measurement records, not a new matcher or a performance improvement.

### 2026-09-24: legacy JPEG regression fixture provisioning

The 27 missing-input failures reported during the CfL validation were setup
failures. `jpeg_fixture_setup` now obtains imageflow and jpeg-conformance via
codec-corpus and generates the named real-image subsampling fixtures through
libjpeg-turbo `cjpeg`. It checks dimensions, sampling and component count,
preserves pre-existing differing fixture files, and reports every generated
file. `just jpeg-legacy-check <label>` provisions before testing; CI follows
the same caller-controlled order. No missing-corpus runtime skip was added.

All 31 `jpeg_reencoding` tests pass with zero ignores. The old roof-photo
ignore was stale: full jxl-rs rendering and exact djxl reconstruction both
pass. The two early JBRD tests now fail when djxl exits unsuccessfully; their
old branches only logged the error and returned success. Subsampling
reconstruction checks now also fully render through jxl-rs. Logs and generated
inputs: `~/tmp/jxl-backlog/jpeg-legacy-strict/`. Ordinary encoder bytes and
all existing sample/byte assertions are unchanged. Injecting a decoder that
passes the version check but exits 37 makes all three JBRD roundtrip tests
fail, including the two formerly false-positive cases; the intentional failure
log is `~/tmp/jxl-backlog/jpeg-legacy-failure-injection.log`.
The full JPEG-enabled integration suite also passes: 556 tests, 181 existing
ignores, using `just jpeg-enabled-check complete` with explicit reference
verification and persisted conformance artifacts. Fixture/CI cleanup landed
in `be819e91`; no decoder failure was converted into a skip.


### 2026-09-24: W45-RECON cleanup validation

Part 22.1 shares Global/DC/AC modular option defaults and retains the
stream-specific overrides. Tier property selection reuses its owned vector.
`just libjxl-exact-cleanup-check <label>` preserves full logs under
`~/tmp/jxl-exact-cleanup/<label>/`; locks are modules in the `it` binary,
and divergence drift requires `__internals`. Do not use
`binary_id(strategy_libjxl_byte_lock)` on this checkout.
Part 22.1 passes 63 normal hash locks, 5 strict byte-lock tests, all 7
drift tests and 1,615 library tests (29 existing ignores).
Part 22.2 shares extras preparation between the fixed and learned DC
branches and releases strict stream images/tree after residual collection,
before entropy construction. This is an allocation-lifetime change; no wall
or peak-memory improvement is claimed without measurement. The part-21
perf harness and artifacts remain unchanged. Part 22.2 passes all 75
lock/drift tests, 1,615 library tests and the full 527-test expert/internal
integration suite. Clippy retains exactly the 26 baseline diagnostics.
Part 22.3 reuses each owned extra-channel sample buffer for palette indices;
the sorted lookup, transform order and channel metadata are unchanged. It
passes the same 75 lock/drift and 1,615 library tests; both real-image RD
regression tests pass with unchanged thresholds.
Baseline workspace all-target Clippy at `f4bfa242` fails on 26 existing
warnings with Rust 1.98; the captured log is
`~/tmp/jxl-cleanup-2026-09-24/baseline-clippy.log`. No lint allowances or
expectations were changed by this cleanup.

Dated investigation narratives live in [docs/CODE-HISTORY.md](docs/CODE-HISTORY.md)
(chronological archive — full mechanisms, per-cell tables, acceptance gates,
verbatim DO-NOT lists). This section keeps only (a) the distilled binding
constraints and (b) live follow-ons. When an investigation closes, append the
full entry to CODE-HISTORY.md and add one line here if it leaves a binding
constraint.

### Binding constraints from closed investigations

Each line is enforceable; the named entry in docs/CODE-HISTORY.md carries the
measurement and the full DO-NOT list. Do not relitigate these without new
measurement at equal or better coverage.

**Cost model / AC strategy**
- No global `entropy_mul` lifts: variant Z/W global dct32 values in [1.20, 1.34],
  `dct16x32` > 1.30 (high-colour) or above 1.349 globally, all regress measured
  cells; only per-image discriminators ship. Don't move the calibrated
  discriminator thresholds (W44-98 m3=25, W44-96 ed=0.7/fcbr=0.01, W44-91 m3=80
  band d∈[3,5]) without re-running their bisections. (W44-91/94/95/96/98/99/207)
- `try_dct64: effort >= 7` stays — widening to e5 OOMs imac_g3 e9 and costs photo
  SSIM2; the W44-35 smart-dispatch window is the sanctioned route. (W44-93)
- AFV evaluation policy and per-call cost are AT PARITY with libjxl (16,384
  calls/variant verified) — do not respawn AFV-distribution chunks. (W44-60)
- coeff_orders: no single-scalar `savings_factor` recalibration — measured 6.4×
  weaker than the W44-201/205 per-bucket gates and additive EV below threshold;
  a future per-bucket `bits_per_zero: [f32; 8]` needs per-bucket measurement.
  (W44-206)
- Custom-order cost-gate stays for VarDCT; the JPEG path uses
  `compute_custom_orders_unconditional` (libjxl `is_nondefault`-only). (EX-J29)
- `try_dct4x8_afv` is already default-on at e ≥ 6 for EVERY strategy
  (libjxl parity; pin-probe byte-identical) — "enable AFV at e6+" specs are
  structural no-ops. The 2c Screenshot 8×8-class lift at e5 is banded to
  d ∈ [1.0, 2.0]: full-range mean missed the bytes bar (d=0.5 / d≥4 the
  block buys quality, not bytes) — don't widen the band without re-running
  the 2026-06-10 A/B. (issue #43 chunk 2c, ae62c219)

**Resampling / regime switch**
- **USER DIRECTIVE 2026-09-06: the default is NEVER resample.** Confirmed after
  the measurement below. Do not re-enable auto-resampling on the zen strategies,
  and do not reopen this as a byte-saving idea — the upside was measured at
  0.08 % with perfect knowledge. `EncoderStrategy::Libjxl` keeps libjxl's rule
  for parity, and explicit `with_resampling(N)` / `with_auto_resampling(true)`
  remain available to callers who want it.
- **2× resampling is not worth enabling on real content, and the ceiling on
  that judgement is measured, not argued** (#101, 2026-09-06,
  `benchmarks/resample_admissibility_2026-09-06.*`, harness
  `examples/resample_admissibility`): over the 43-image imazen-26 stratified
  pick list (23 strata × sizes {512,1024} × e5/e8 × 13 distances = 2236
  decision cells), a PERFECT ORACLE that picks the cheaper regime per cell at
  matched butteraugli saves **0.08 % of corpus bytes**. Only 3 % of cells are
  admissible at all; 72 % are UNREACHABLE (2× cannot deliver the requested
  quality at any bitrate, because quality saturates at the resampling floor).
  Below d=8 it is ~never admissible (98-100 % unreachable at d ≤ 5). Eight
  strata never admit it (ai-clipart, manuscript-text, patents,
  patents-gray-jpg, photos-nature, plots, textures, web-screenshots); the best
  are renders 29 % and photos-png 14 %. Do NOT spend further effort trying to
  win bytes with resampling on SDR still images — the upside does not exist.
- **If resampling is ever enabled anyway (parity mode, explicit
  `with_resampling`), gate it on the FLOOR, not on distance.** `floor/d` ranks
  admissibility at AUC 0.927; a fitted logistic on 4 predictors scores 0.913
  and adding all 101 zenanalyze features scores 0.897 — the single physical
  quantity BEATS the learned models, so do not train a picker for this. Useful
  form: admit only when the requested quality has ≥ 3× headroom over the floor
  (58 % precision, mean matched-quality ratio 0.97). Safety is the real win:
  across 2236 cells the floor gate selected **0** unreachable cells where
  libjxl's `d >= 10` selected **468 of its 1032** (mean ratio 1.49, worst
  7.56). Compute the floor with `__internals::resample_roundtrip_2x_rgb`.
- libjxl's auto-resample switch (`enc_frame.cc:108-114`: d ≥ 10 → 2× +
  `d×0.25+0.25`) is OFF for Zenjxl/Aggressive/LeanFaster and ON only under
  `EncoderStrategy::Libjxl` or an explicit `with_auto_resampling(true)`
  (gate `auto_resample_libjxl_rule`, #101 follow-up, 2026-09-05). Measured
  (`benchmarks/auto_resample_monotonicity{,_cjxl}_2026-09-05.*`, harness
  `examples/auto_resample_monotonicity`, 20 real images × e5/e8): at d=10 the
  2× regime is NEVER the cheaper one at matched butteraugli (40/40 cells) —
  photos pay +12 %/+30 % bytes at the switch for slightly worse butteraugli,
  graphics lose 9–26 butteraugli / 30–85 SSIM2 (their down→up floor alone is
  8–40 butteraugli); it wins only at d ≥ 17 on 6/40 cells by ≤ 14 %; cjxl
  v0.11.1 shows the same at its own d ≥ 20 switch. One regime per ladder =
  no structural monotonicity break (residual within-regime noise: bytes rise
  on 6/260 steps by ≤ 2.5 %; butteraugli/SSIM2 fluctuate on 20–25 % of steps
  at these coarse distances — metric noise, not a switch). Don't re-enable a
  fixed-threshold switch; the only sanctioned route back is a MEASURED
  matched-quality switch: score the 2× candidate at full resolution against
  the source inside the perceptual loop and take it only when it is smaller
  at equal butteraugli. When the rule IS on (Libjxl / opt-in), every
  downstream consumer sees the REMAPPED distance (`effective_distance()`),
  exactly like libjxl after `ParamsPostInit`; only `original_distance` (the
  `x_qm_scale` ladder, Libjxl-only gate) keeps the requested value — the
  profile adaptation + proxy gates used to see the requested 10 (fixed
  2026-09-05, pinned by `issue_101_libjxl_strategy_keeps_the_switch`).

**Perceptual loop / butteraugli**
- **Opt-in only since #103 (2026-09-08).** Buttloop screenshot qf-seed scale: gate ≥ d=3.5 (main band) plus the
  W44-108 m3<24 sub-band at d∈[2,3.5) (wedge-2 lowered 30→24), AND — since
  task #12 (2026-07-14) — ALL LOW-COLOUR (m3<24) firing on BOTH bands
  additionally requires `mask1x1_p25 ≥ 95` via the `(m3 ≥ 24 OR p25 ≥ 95)`
  term (`BUTTLOOP_QF_SEED_SCALE_SUB_BAND_MIN_P25`, both the e5-7 resolver
  AND the e8+ buttloop `auto_gate_fires`). The m3 axis LEAKS pure-white-bg
  low-colour product PHOTOS at m3<24 (beard-oil 9290 m3=23.4, is_screenshot
  median=100 → +112% sub-band / +136% main-band vs cjxl, distance-
  monotonicity violation); p25 separates them (photos p25<90, low-colour
  SHIP screenshots p25≥98.9) where m3/fcbr/edge/luma_var cannot. HIGH-colour
  cells (m3≥24) short-circuit the p25 check → main-band behaviour byte-
  identical. Don't re-widen to a flat d≥2.0 (codec_wiki e8 d=3 regression),
  don't lower the 4× scale constants without re-running the W44-105 sweep,
  and don't raise the p25 floor above 95 without re-checking imac_dark
  (98.9, the worst SHIP cell). HIGH-colour main-band: a blanket exclude was
  HYPOTHESISED then REFUTED (ledger #31, task #13,
  `benchmarks/qfseed_mainband_rd_efficiency_2026-07-14.*`) — on the true RD
  curve (matched-quality efficiency, NOT the matched-distance byte-ratio)
  high-colour screenshots contain genuine WINS (w8221 2.32×, w8102 1.55×);
  the apparent misfire is the lift overshooting the requested distance to a
  point ON cjxl's curve (deliberate screenshot design), NOT RD waste. So the
  main band keeps firing on all is_screenshot (minus W44-176 + AUDIT-6 m3≥80).
  Colour does NOT separate wins from losses; luma_var/detail is the candidate
  future discriminator (RD losses cluster at lv≤1223, wins lv≥3162) pending
  the dense Pareto-scored SHIP-validated re-baseline-screenshot-gates sweep.
  (W44-105/107/108, wedge 2, task #12/#13)
- No per-block mask1x1 bimodal scaling at e5-e7 — cjxl is NOT bimodal below e8;
  candidate only for the e8+ W44-105 path. LOW threshold bisection [70, 95] is
  conclusive. (W44-145)
- CPU butteraugli strip-tile is framework-only behind `strip-tile-butteraugli`
  (default OFF, measured slower at every size); keep the `*_strip` primitives +
  50-image parity test as the harness for a future true-tile refactor. Hot
  kernels are at LLVM's autoversion ceiling — no further inner-loop SIMD chunks.
  (W44-PHASE3-B7d, B6)
- Do not cite "FMA precision" or "XYB precision" for byte movements or parity
  wedges — the A11 XYB single-FMA fix was byte-identical on every cell; bytes
  move for structural reasons. (W44-RECON-DEEP/A11, W44-66)
- CfL: Mode C (libjxl math + LS warm start) is byte-identical to LS-only on
  measured cells — opt-in API only; `EncoderStrategy::Libjxl` keeps
  `cfl_newton_libjxl_parity = true` (byte-locked). The screenshot x=0-start
  route (Phase 3) is strictly worse under the Zenjxl cost model — opt-in only,
  don't default-flip either field. (W44-AUDIT-5 P2/P3)

**Quantization / k_ac_quant**
- `K_AC_QUANT` stays 0.765 (libjxl parity) on EVERY default path. The 0.65
  default-flip is RULED OUT (2026-05-25, 29/36 cells fail ±0.30 SSIM2) AND
  the issue #25 follow-on B content-aware smooth-photo gate is RULED OUT
  (2026-06-10, 198-cell A/B: photos pass 2/126 cells, no ZenanalyzeProxies
  threshold separates pass from fail at any margin). Don't re-spawn proxy-
  discriminator chunks for k_ac_quant; the per-cell ±0.30 SSIM2 / +2 %
  butteraugli budget is binding. Remaining routes: picker-oracle re-train
  with SSIM2 axis (follow-on A) or learned per-image dispatch via the
  `LossyInternalParams::k_ac_quant` opt-in (follow-on C). (issue #25,
  CODE-HISTORY 2026-06-10)

**Tier-2 knobs / sweeps**
- Never default-flip `Tier2Knobs::auto_for_distance` or raw per-stratum optima
  on screen strata: `k1 < 0.5` or `k2 < 1.0` on screen/{very_high,high}
  re-incurs the W44-105 SHIP-cell catastrophe (-4.9 to -5.1 SSIM2). The
  membership test pins this. Next-sweep optimizers must score Pareto
  (bytes AND SSIM2) and pre-validate candidate optima on SHIP cells.
  (W44-PHASE4-S2-validate, refit-c1/c2, W44-228c1)
- Sweep infra: keep the launcher corpus pre-flight AND the worker 3-retry fetch
  (both load-bearing, different failure classes); retries stay ≤ 5. Tier-2
  validation must check BOTH SHIP-cell protection and anchor-arm shifts.
  (W44-PHASE4-S1h, S2f)
- `encoded_bytes` is u32 in sweep sidecars — cast to int64 before diff
  arithmetic. (S2f)

**DC tree**
- `DC_TREE_VARIABLE_TRIAL_MIN_EFFORT = 8` and
  `DC_TREE_VARIABLE_PREDICTOR_FULL_MIN_EFFORT = 9` are libjxl-parity gates;
  the +0.7-1.6 % byte cost at e8 is the parity cost of `Predictor::Best`,
  not a regression. Don't move either without re-measuring both wall and
  bytes. (W44-171/172)

**JPEG-in-JXL path**
- DC stream uses kWPFixedDC (`Predictor::Weighted`); never revert to gradient
  (`JPEG_GRADIENT_DC` is A/B-only) and never swap
  `collect_dc_tokens_wp_region_jpeg` for the full-res VarDCT collector — the
  per-channel subsampling shifts are load-bearing. Accurate ANS population cost
  stays JPEG-scoped (global default-flip changes modular-lossless output).
  (EX-J31/J30)
- `frame_header.all_default` is STRUCTURALLY IMPOSSIBLE for JPEG frames
  (kSkipAdaptiveDCSmoothing flag, kYCbCr color_transform, loop_filter
  non-defaults); never experiment with `flags = 0` — decoder DC smoothing
  breaks byte-exact reconstruction. (all_default note)
- EX-J15 per-(channel × band) block contexts RULED OUT (+0.05 % on 200 files;
  16-ctx wire cap + per-cluster header cost); keep the
  `jpeg_dc_quantile_ex_j15` helper + env hook as the A/B harness; don't add
  more block contexts. (EX-J15)
- Pad-bit tracking: only `decode_coefficients_with_jbrd_metadata` carries the
  tracking cost; never default-enable in zenjpeg's legacy entry, never
  unconditionally set `has_zero_padding_bit`. (task #11)
- LZ77 on JPEG AC streams: RLE all-or-nothing is win-neutral, greedy regresses;
  libjxl does call ApplyLZ77 — the overhead exceeds savings on post-CfL AC.
  Skip without new evidence. (10-agent diff, A9)
- Lossy recompression: PreserveJxl wins only at gentle targets (crossover ≈
  zensim 88-89 for photos; bpp-based routing REFUTED at N=12); pixel path wins
  medium/aggressive. Never compare at aggressive targets without the `px_valid`
  flag; chroma ≤ 1.5× luma; scale-proportional deadzone stays (strict Pareto
  win); closed-loop targeting requires encode-measure-adjust, never fixed
  scale. Productization home is zenjxl (scorer callback), NOT jxl-encoder.
  (JPEG lossy router)

**Modular / lossless**
- Owned-clone tree-learn fallback regresses at every measured size (the
  2026-05-17 audit numbers are stale); keep the dispatch infra as the A/B
  harness, default stays borrowed-view. (issue #42)
- Parent-histogram subtraction (hist-sub, c19815ff) pays ONLY on the
  lossless-photo split path: post-W44-171/172 the lossy cells' whole
  find_best_split ceiling is 0-3.9 % of wall (don't respawn hist-sub-for-
  lossy), and lossless SCREENSHOTS are not split-bound (1.4-6.9 % — their
  cost is collect/gather/WP; see Live follow-ons). Single-sample RSS deltas
  on WSL2 swing ±120 MB from glibc adaptive-arena policy — pin
  `GLIBC_TUNABLES=glibc.malloc.mmap_threshold=131072` for memory A/Bs.
  (issue #64 chunk 1, benchmarks/perf_hist_sub{,_lossless}_2026-06-10.meta)
- Lossless-graphics gap vs cjxl (#74 "match always") — RE-MEASURED
  2026-08-21 (`benchmarks/noaa_lossless_refresh_2026-08-21.tsv`, 22
  train-legal NOAA docs, HEAD b21cba67): **at e7 we now WIN every doc**
  (−1.1 % to −75 %, 5336 −11.8 %, 5340 −9.5 %, 5342 −2.9 %; the July
  "+29.6 % e7 residual" claim is stale — property-pre-quant parity thread
  CLOSED, no work needed). At e5 a small tail still loses: 5332 +11.9 %,
  5342 +9.5 %, 5338 +7.2 %, 5326 +8.1 %, 5336 +0.5 % (self-repair
  holding). Historical record (2026-07-14, pre-self-repair-arc): sparse
  docs > ~80 % top_color_pct lost 5336 +26 %, 5340 +6 %, 5342 +9 %;
  lower won (5334 −53 %, 5324 −25 %), palette-friendly won big (8222
  499-colour −68 %). Four global levers RULED
  OUT (2026-07-14, don't re-try): context-map ANS+LZ77 writer is ALREADY at
  parity; histogram cap 128→256 is a NO-OP (clustering picks cost-optimal
  ≤128; CLUSTERS_LIMIT=256); global tree-threshold sweep helps ONLY the 5336
  outlier while regressing photos + not helping 5340/5342; trial-encode-two-
  trees is LOW-EV (1/13 img, ~1 pp). 5336 attribution: over-split global tree
  (2059 nodes / 10.9 KB LfGlobal vs cjxl 312 B) that ALSO codes residuals
  +21 % worse. A zenanalyze proxy PREDICTS the loss but there is NO winning
  alternative modular strategy to route to (unlike lossy Libjxl↔Zenjxl) —
  fix needs modular predictor/context RD on high-dominance content, not a
  knob. (#74, HYPOTHESIS_LEDGER #24, benchmarks/lossless_graphics_gap_probe_2026-07-14.*)
- cjxl v0.11.2 fails ("Getting pixel data failed") on some Display-P3 /
  Android-EXIF PNGs (e.g. imazen-26 8025) → produces NO file. Sweeps that
  stat() a reused temp path then compare vs a STALE prior output (observed:
  a bogus 8025 "+265 %" that was 8248's cjxl size). Record cjxl_fail, never
  compare; filter scoreboard cjxl-dominant counts for this. (2026-07-14)

**Process**
- Gate changes: update `gate_registry.rs` macro metadata + ALL_DIVERGENCE_ENTRIES
  + LIBJXL_DIVERGENCES.md row + EXPECTED_DIVERGENCE_GATE_COUNT together (the
  W44-194 drift test enforces). New gates go in the macro, not hand-written
  api.rs fields. (W44-193/194)

### Live follow-ons

- **Lossy wall vs cjxl v0.12 — RE-BASELINED 2026-09-10, and the old "e7 is
  2.54x cjxl" figure is WITHDRAWN.** 224-cell process-wall grid
  (`benchmarks/ladder_vs_cjxl_2026-09-10.{tsv,meta}`, harness
  `scripts/ladder_vs_cjxl.py`): 4 images x sizes {64,256,1024,2048} x efforts
  {3,5,7,9} x d {1,4} x threads {1,8}, both arms alternated inside each repeat,
  both reading the same metadata-stripped PNG and writing a file. **e7 is
  0.86-0.88x at threads=1 at EVERY size — our best band there, not our worst.**
  Do not carry 2.54x forward; whatever produced it used a different corpus,
  size, thread count or build. What IS slow: (1) **e3 at >= 1 MP t=1, 1.40x
  (1024) / 1.45x (2048)** — per-pixel, not fixed overhead, since the same band
  is 0.88-1.01x at 64/256; (2) **thread scaling at e5**, 1.32x/1.47x at t=8
  where t=1 is 0.91x/0.93x (not a general parallelism deficit — e7 t8 is
  0.99-1.08x and e9 t8 is 0.45-0.50x). Bytes: at 64x64 we are **9-22 % LARGER**
  than cjxl and at 256+ at or below it. **NOT a per-file intercept** (corrected
  the same day, `benchmarks/small_image_byte_gap_2026-09-10.{tsv,meta}`): the
  header part is a constant +4 B colour / +1..0 B gray and is the deliberate
  Libjxl-only `header_all_default_fast_paths` gate — `--strategy libjxl`
  reproduces cjxl's header exactly — while the payload part persists at 256^2
  (+12.7 % on webshot). The real shape is **e3-e7 losses on graphics content at
  every size, with e9 favouring us in 7 of 8 (image, size) pairs**; the 64x64 row
  is a sample of that, not a small-image phenomenon. **Localised** at 512^2
  (`small_image_byte_gap_sections_2026-09-10.{tsv,meta}`, the smallest size with
  separate sections): the loss is in the DC/LF/global plumbing, and **`LfGroup`
  (DC + AC metadata) is the largest single contributor on every losing cell**
  (48-87 %), with `HfGlobal` largest on the grayscale document. `HfGroups` — the
  AC coefficients, most of the file — is neutral or in OUR favour on 6 of 10
  usable cells and is where both of our wins come from. Consistent with the T4
  by-section result and it RAISES the priority of T4's named next step (an ANS
  reader in `jxl_bitstream_diff.py`), which now blocks two investigations.
  **Trap**: at e7/e9 patches emit a ReferenceOnly + display frame and the parser
  reads only frame 1, so 6 of 16 rows have meaningless per-section deltas that
  look plausible — the TSV carries a `sections_sum == delta` consistency column
  and you must filter on it.

  **RE-MEASURED after the same day's five byte-identical wall fixes (below)**
  (`benchmarks/ladder_vs_cjxl_after_2026-09-10.{tsv,meta}`, same grid, 0 of 224
  cells changed a byte): e3 at 2048 t=8 goes **1.19 -> 0.94** (from 19 % slower
  than cjxl to 6 % faster) and at 1024 t=1 **1.40 -> 1.25**; e5 t=8 goes
  1.32 -> 1.14 (1024) and 1.47 -> **1.32** (2048), now the loosest cell in the
  grid; e7 t=8 at 1024 reaches 1.00. 64x64 is unchanged, as expected — 4-5 ms
  encodes dominated by fixed cost give per-pixel parallelism nothing to bite on.
  An arithmetic composition of two fixes predicted 1.19x for e3/1024/t1 where
  the measured value is 1.25x, so compose ratios only as a hypothesis and
  re-run the grid before quoting one.

- **The patches SCAN is 11 % of lossy encode wall and 80 % of its runs produce
  nothing (2026-09-10).** `benchmarks/patches_scan_yield_2026-09-10.pointer.md`
  (1,330 cells, 21 imazen-26 strata): 542 scans ran, only 109 changed any bytes.
  ~0 % on photo/illustration strata (it never fires), 20-29 % on documents,
  screenshots, clipart, patents and textures — and on patents,
  manuscript-text, ai-clipart and textures **every scan was wasted**. The W36-3
  `PatchesDispatch::Auto` gate had ZERO false negatives here, so its problem is
  precision, not recall. **DO NOT ship a `num_seeds` early-out**: a strict cut
  looks like it kills 60 % of wasted scans with no used cells lost, but that is
  image SIZE leaking in — as a density the classes overlap completely (used
  cells down to 0.023 seeds/block, wasted up to 0.71). The stats that separate
  (`accepted_ccs < 39`, `final_occurrences < 15`) all arrive AFTER the BFS,
  which is ~90 % of the scan. Also note **e5 is not patch-free on graphics** —
  issue #43 chunk 2a lifts `patches` to e5/e6 on Screenshot-class content, so
  `e7, patches OFF` is FASTER than plain e5 there.
  `benchmarks/e7_cost_attribution_2026-09-10.*` prices the rest of the e5->e7
  band: try_dct64 0-4 %, cfl_two_pass 1-3 %, chromacity_adjustment 0-2 %, dot
  detection ~0 %.

- **Five byte-identical wall fixes landed 2026-09-10; each carries a
  frozen-output gate or a byte-equality grid, and the gates document what they
  do NOT cover.**
  (1) The patches BFS skipped nothing: it evaluated
  `weighted_distance_to_color_idx` for all 8 neighbours of every frontier
  pixel, including the ~3 already background from the previous level, whose
  bits the claim pass then discarded. Filtering on the level-start snapshot is
  exactly equivalent (`is_background` only goes false -> true). **BFS -21..-35 %,
  whole scan -16..-28 %.** Gate: `patches_scan_stage_counters_are_frozen`
  (all fifteen stage counters, values captured with the change REVERTED;
  mutation-verified).
  (2) `AccumulatedAnsData` built a `BTreeMap` entry per token into
  `value_freqs`/`lz77_freqs`, which are only read to re-derive symbol counts
  under a non-default `HybridUintConfig` — i.e. only at effort >= 9. Below that
  the clustered histograms already ARE those counts (verified symbol-for-symbol
  first). **e3 0.853x, e5 0.951x, e7 0.977x, e9 1.000x** (e9 is the control —
  the maps are still built there). Gate:
  `skipping_value_freqs_below_e9_changes_nothing`.
  (3)+(4) The `quant_field` phase scaled only 1.18x from t=1 to t=8 while
  `acstrat` scaled 5.0x. Its two sequential steps are now strip-parallel:
  `per_block_modulations` over block rows (5.12 -> 0.79 ms) and `fuzzy_erosion`
  over OUTPUT rows — each output cell is touched by exactly four input cells in
  a fixed order, so giving an output row both of its input rows preserves that
  order. About 0.98x process wall each at e5/e7 on 8 threads: small, and stated
  small. `fuzzy_erosion`'s parallel path is guarded to EVEN `region_h` because
  with an odd one the sequential loop indexes past `out`; that pre-existing
  panic is left exactly as it is rather than silently becoming a dropped row.
  (5) Pass 2 had **no parallelism at ordinary sizes**: it parallelises over DC
  GROUPS, and a DC group is 2048x2048 px, so a 1024^2 or 2048^2 image has
  exactly ONE and every HF group inside it was written sequentially
  (`pass2_write` 16.2 -> 16.8 ms from t=1 to t=8 — no scaling). The HF groups
  are now encoded in parallel; `encode_ac_group_section` is pure and
  `parallel_map_result` collects in index order. **e3 0.891x, e5 0.952x,
  e7 0.966x, e9 0.982x** at t=8, best cell 0.793x.

- **e5 at threads=8 is now the loosest band on the ladder, and `acstrat` is NOT
  its lever (MEASURED 2026-09-10).** After the cube-root change it sits at 1.30x
  cjxl v0.12 at 2048² / 1.11x at 1024², against 0.85-0.89x at threads=1 — so it
  is a SCALING problem, not per-pixel cost. Phase scaling at 2048², t=1 -> t=8:
  `acstrat` 5.14x (44 % of the t=8 encode — the largest phase and also the
  best-scaling one), `xform` 5.38x, `cfl1` 6.14x, but **`entropy` 2.29x and
  `quant_field` 2.08x**, together 37.4 ms of a 106 ms encode. At `acstrat`'s
  scaling those two would cost ~15 ms, which is about the whole gap to cjxl on
  that cell. Three named fully-serial blocks carry most of it:
  `cluster_histograms` (6.8 ms, 1.00x, 6930 histograms -> 67 — Phase A of the
  ANS build is already parallel, Phase B is 95 % clustering),
  `compute_pre_erosion` (2.44 ms, 1.00x — **FIXED same day**, see below), and
  ~8.3 ms inside `quant_field` not yet attributed. All three are scaling fixes
  rather than algorithm changes, so all three should be byte-identical.

  **`cluster_histograms` was ATTEMPTED AND REVERTED — do not re-try it without
  reading the record first** (`benchmarks/cluster_parallel_ab_2026-09-10.md`).
  The main clustering walk does parallelise (3.49 -> 1.57 ms, 2.2x) and
  `entropy` does drop 1.5 ms, but the whole encode measured SLOWER: `acstrat`
  gained +2.4 ms. A LAYOUT PROBE — the identical binary with the new branch
  disabled by a constant so it can never execute — reproduces that +2.4 ms, so
  it is code layout from adding the function, not anything the change does at
  runtime. Net on the shipping binary: **+0.6 ms**. Three durable findings:
  (a) the ASSIGNMENT half of `cluster_histograms` can never be parallelised —
  it calls `out[best].add_histogram()` as it walks, which is libjxl-faithful,
  so the whole block is worth at most ~3.5 ms of a 106 ms encode; (b)
  `Histogram`'s `Cell<f32>` -> `AtomicU32` (to make `&[Histogram]` `Sync`) is
  FREE, already priced; (c) per-worker scratch must be hoisted out of the outer
  loop — 536 small `Vec`s per clustering call cost 2.4 ms. **And the layout
  probe is the technique to reuse: any perf work in this crate with an effect
  under ~3 ms should run one before believing the sign of its A/B.**

  **`compute_pre_erosion` is done** (`benchmarks/pre_erosion_parallel_ab_2026-09-10.*`):
  strip-parallel over output rows, `quant_field` 14.40 -> 12.40 ms at threads=8
  (0.861x) and the whole encode 107.1 -> 103.4 ms; threads=1 unchanged by
  construction. Bytes unchanged, verified on 72 cells (8 images x e{3,5,7} x
  threads{1,4,8}) SHA256-identical — which is the check that matters, because
  the hash locks run at threads=1 and would pass whether or not the parallel
  branch is correct. Two traps worth carrying forward: (a) the split does NOT
  pass a sub-rectangle — it passes the two `tile_y*` values that make the kernel
  derive the row range it wants, so `tile_y1 < tile_y0` on a one-row strip is
  correct and must not be "fixed"; (b) the shape checks inside the strip loop
  are real `assert_eq!` because a mis-mapping that produces EXTRA rows is
  silently truncated away by `copy_from_slice` — measured: with
  `debug_assert_eq!` the mutation `4 * end - 4` -> `4 * end` passes the parity
  test in release. The parity test itself had to be made non-vacuous first: it
  forces the strip height instead of taking it from `effective_threads()`,
  which on a single-threaded runner is one strip and compares the kernel to
  itself.
  Full record, method, target list, and the TWO harness traps that produced
  convincing fake numbers first (the profile example ignored thread count
  entirely; `parallel` is not a jxl-encoder default feature):
  [benchmarks/e5_t8_phase_scaling_2026-09-10.md](benchmarks/e5_t8_phase_scaling_2026-09-10.md).

- **XYB forward transform: the cube root is 91 % of it, and ours is the
  expensive kind — OWNER DECISION, not taken (2026-09-10).**
  `benchmarks/e3_profile_2026-09-10.md`. `convert_rows_to_xyb` is the single
  largest self-time consumer at lossy e3 (15.3 %), ahead of every entropy
  symbol. `cbrt_fast` runs two Newton iterations on the cube root directly,
  each with an **f64 division**, three channels per pixel. libjxl
  (`base/fast_math-inl.h::CubeRootAndAdd`) Newtons the INVERSE cube root with
  multiplies and FMAs only, in f32, and recovers `x^(1/3)` as `r*r*x` —
  division-free; max relative disagreement with ours is 3.0e-7. Adopting it
  would keep `forward_xyb_impl` in `f32x8` lanes instead of round-tripping
  through `to_array()` + a scalar 24-lane guess loop + six `f64x4` rebuilds,
  and would restore the `v4` (AVX-512) tier that the f64 requirement currently
  excludes. It MOVES BYTES, so it needs lock regeneration and an RD check.
  **Two traps recorded there**: an arm writing one output plane instead of
  three made the shipped SIMD kernel look 35 % slower than scalar (it is 16 %
  faster), and libjxl's cbrt is 4 % SLOWER than ours in SCALAR form — its
  advantage is contingent on vector lanes, so the scalar table does not by
  itself prove a win. Byte-identical alternatives not yet measured: vectorise
  the initial-guess loop, drop the `[f32; 8]` staging arrays.

- **#24 lossless-docs stride-aliasing — MECHANISM FOUND + COST-BASED SELF-REPAIR
  DEFAULT-ON for the lossless path (2026-07-15, ledger #33, task #14).** Root cause (source-verified
  vs libjxl): our modular tree-learning sample gather uses a FIXED stride
  (`compute_gather_stride_from_profile`) that ALIASES against periodic document
  text-line spacing → non-representative sample → catastrophic tree over-split
  (5336 noaa-leslie e5 +36.9 % vs cjxl; the same content compresses to +0.3 %
  pixel-exact under a non-aliasing sample). libjxl `CollectPixelSamples`
  (`enc_ma.cc:972`) samples RANDOMLY (geometric), which cannot alias. Two opt-in
  fixes shipped, default BYTE-IDENTICAL: (1) `JXL_TREE_SAMPLE_RANDOM` (d0a304aa,
  `tree_learn.rs`) = unconditional randomized gap — fixes 5336 but regresses
  photos +0.7pp (NOT clean). (2) `JXL_TREE_SELF_REPAIR` (task #14,
  `section.rs` global tree learner + `encode.rs` predicates) = learn tree_a
  (fixed) + tree_r (de-aliased re-gather), keep whichever codes the ACTUAL
  residuals cheaper → STRICT byte win, ZERO regressions (5336 +36.9→+0.3 %, all
  13 photos byte-IDENTICAL). **Two refutations (do NOT re-try): node count does
  NOT discriminate aliasing** (5336 641 vs 613 nodes; photos over-split to
  1500-7859) and **ideal per-context entropy does NOT** (`estimate_token_cost`
  sees 1.7 % of the real 27 %) — ONLY the ≤96-histogram-clustered ANS cost
  (`build_entropy_code_ans_with_options`) reproduces the gap; a clustered/ideal
  ratio > 1.05 is the cheap aliasing pre-filter. **NOW DEFAULT-ON (task #14 flip,
  wins rd AND rdtime)**: (a) perf-opt (67d1dc91) caches the ratio gate's
  clustered_a build and reuses it in the downstream Step-4
  `build_entropy_code_ans_with_options` when tree_a wins (LZ77 off at e5/e6 ⇒
  byte-exact; photo wall 1.3×→1.12×), so non-aliased content pays ~0; (b) it is a
  plain `EffortProfile::tree_self_repair` field (`true` in `lossless_reference`,
  `false` in `lossy_reference`), `JXL_TREE_SELF_REPAIR=0/1` a runtime override.
  **Strategy update 2026-09-24:** `lossless_tree_self_repair` is now a
  shared-registry gate, enabled for Zen presets and disabled for Libjxl.
  The legacy environment override cannot re-enable a disabled gate.
  Historical measurements below describe the original default-on adoption. **NO hash-lock regen needed**: every fixture is lossless-e7/e9
  (stride-2, no fire), lossy (field OFF), or below the 256-node floor → 53/53
  byte-identical; 5/5 Libjxl byte-lock (LossyConfig) untouched. Validated (release,
  default features, no env): 5336 e5 288293→211098 (−26.8 %, djxl AE=0 pixel-exact),
  photos byte-identical, `=0` recovers 288293. **e7 residual — ×0.1 lever
  REFUTED at source (2026-07-15)**: self-repair fires only at e5-e6 (tree-lift
  stride ≥ 8); e7's base path is stride-2. The prior "fix e7 with a
  `tree_sample_fraction` ×0.1" idea is WRONG — libjxl's `GatherTreeData`
  (enc_encoding.cc:105/629, `pixel_fraction = min(1.0, nb_repeats)`, NO ×0.1) is
  the tree-learning sample gatherer and OURS MATCHES it; the ×0.1
  (`CollectPixelSamples`, enc_ma.cc:973) feeds only `PreQuantizeProperties`
  (property BOUNDS), not the tree-learn gather. Applying ×0.1 would DIVERGE +
  under-sample → regress. So the e7 5336 +29.6 % residual is NOT a tree-sample-
  density divergence; only un-refuted e7 thread is property-pre-quant density
  parity (source-verify first). `benchmarks/lossless_{stride_alias,self_repair_ab}_2026-07-15.*`.
- **cfl_two_pass line-art over-fit — FIXED via keep-best CfL Pass-2 guard
  (2026-07-14, #74 #1 SDR gap).** Aliased line-art (imazen-26
  `7000-plots/aliased-*`) lost +19..52 % to cjxl at **e7 d0.5** while our OWN e6
  BEAT cjxl (−0.7 %) — an effort-monotonicity violation. ROOT CAUSE (proven,
  `benchmarks/cfl_two_pass_lineart_ablation_2026-07-14.{tsv,meta}`, harness
  `examples/line_art_cfl_probe.rs`): the effort-≥7 CfL Pass-2 refit
  (`chroma_from_luma::refine_cfl_map`) minimizes an L2 chroma residual then
  UNCONDITIONALLY overwrites the Pass-1 multiplier; on aliased color edges the
  L2-optimal multiplier is dominated by HF aliased-edge energy → a chroma field
  harder to entropy-code than Pass-1 (min L2 residual ≠ min coded bits).
  **DO NOT try a content-proxy gate on the 4 proxies** (m3/fcbr/edge/luma_var) —
  RULED OUT: same-seed aliased/anti-aliased pairs are proxy-IDENTICAL but
  opposite (7022 −16.5 % vs 7076 SAME SEED +0.1 %; fcbr ranges fully overlap).
  The discriminator is ALIASING, invisible to those proxies. **FIX SHIPPED
  (task #10): the keep-best CfL Pass-2 guard** — `EffortProfile.cfl_keep_best`
  (Section C gate, ON for Zenjxl/Aggressive/LeanFaster at e≥7, OFF for
  `EncoderStrategy::Libjxl`). Per tile, `refine_cfl_map` compares the Pass-1 vs
  Pass-2 multiplier by an ANS-shaped chroma-AC coding-cost proxy (dead-zoned
  residual count + `log2` magnitude, `CFL_COST_DEADZONE=0.58`,
  `CFL_KEEP_BEST_MARGIN=0.02` confidence moat) over the ACTUAL AC-strategy
  coefficients and keeps the cheaper. Content-AGNOSTIC (no proxy discriminator).
  Quality-neutral: CfL recon error is bounded by ±0.5 quant-step regardless of
  the multiplier (signaled + inverted exactly at decode) → decoded butteraugli
  equal-or-better on all 5 quality-checked cells. A/B
  (`benchmarks/cfl_keep_best_lineart_ab_2026-07-14.{tsv,meta}`): aliased
  line-art saves mean **+17.7 %** (max +31.3 %), ≤+1.5 % elsewhere, 0/24
  real-content imgs regress. **DON'T disable it or move `CFL_KEEP_BEST_MARGIN`
  below 0.02** without re-running the A/B — the margin makes the tile decision
  platform-stable (float-noise ≪ 2 % moat) and avoids proxy-noise flips that
  regressed ~190-byte synthetic fixtures (Huffman/16-bit/error-diffusion, +1..2
  bytes, documented-acceptable). Libjxl byte-lock 5/5 UNCHANGED; hash-locks
  regenerated. Ledger #28, LIBJXL_DIVERGENCES.md `EffortProfile.cfl_keep_best`.
- **HDR e8/e9 buttloop over-refinement — FIXED (2026-07-15, #74 task #11,
  ledger #34).** SEPARATE from and LARGER than the e5/e7 diffuse gap below (the
  2026-07-14 scoreboard sampled only e5/e7 = no loop, so it MISSED this). At
  e8/e9 the perceptual quantization loop OVER-REFINES HDR PQ/HLG +100..500 %
  bytes vs cjxl across d1..d4 (worst at low-d: 1493 d1 base 9306 → loop 52729,
  5.7×). Root cause (source-verified): the default HDR loop steers on VDP2-lite
  (`HdrLoss::Auto`→`Vdp2`, `hdr_metrics.rs:176`), but Step 6
  (`perceptual_loop.rs:2448`) reduces VDP2's diffmap with butteraugli's
  `k_tile_norm=1.2` and compares against butteraugli's `effective_target=4` — a
  SCALE MISMATCH → td_median ~8 vs 4 → the loop cranks quant far past target.
  BOTH metrics over-refine (forced-Butteraugli 53712 > Vdp2 41079 on 1230.q1
  e9 d4), so it's structural, not a single-metric miscalibration. **Two REFUTED
  sub-hypotheses (don't re-chase)**: intensity_target is NOT the driver
  (`JXL_METRIC_INTENSITY_OVERRIDE` {80..10000} byte-identical — butteraugli-params
  is dead code on the default Vdp2 path; our butteraugli opsin MATCHES libjxl:
  log gamma + ×intensity_target + fixed kGlobalScale); libjxl does NOT scale its
  loop target for HDR. **Our NO-LOOP base BEATS/MATCHES cjxl e9 on 6/6 crops** (d4
  wins bytes AND VDP2), so the loop is pure harm. **FIX**:
  `is_hdr_pq_hlg(layout, color_encoding) AND resolved hdr_loss == Vdp2` →
  `enc.butteraugli_iters = 0` (api.rs encode_lossy + streaming) = reproduces
  `--no-butteraugli` EXACTLY, verified byte-identical on 18 cells; SDR untouched
  (hash-locks 48/48, Libjxl byte-lock 5/5, drift green; NOT a gate-registry gate).
  Explicit `with_hdr_loss(Butteraugli)` on HDR keeps the loop (escape hatch,
  documented caveat). Test `hdr_vdp2_chunk4_auto::default_hdr_path_skips_buttloop`
  (single- + multi-group, non-vacuous). Divergence LIBJXL_DIVERGENCES.md §B;
  `benchmarks/hdr_buttloop_blowup_2026-07-15.*`, `hdr_loop_rd_sweep_2026-07-15.tsv`.
  FUTURE (low EV): a VDP2-native block reducer + VDP2-scale target could re-enable
  an HDR loop, but its best case only matches the base that already wins.
- **HDR-lossy RD gap — CHARACTERIZED as a HARD diffuse RD-efficiency gap
  (2026-07-14, #74 task #11, ledger #29).** 25 scoreboard real losses: cjxl-rs
  spends +2..5 % bytes for HDR quality 3-metric-TIED (pq_butteraugli/VDP2-lite/
  CVVDP) at e5/e7 d2-4 on PQ 512² crops. **RULED OUT — the calibration-nudge
  hypothesis**: the distance knob is EXHAUSTED (`benchmarks/hdr_rd_sweep_1230q1_
  2026-07-14.log`) — sweeping OUR d4.0→5.5, at iso-vdp2-quality ours is still
  **+4.5 %** bytes vs cjxl; coarsening degrades vdp2/cvvdp faster than it saves
  bytes. cjxl's HDR RD curve genuinely dominates ours; this is NOT a quant offset
  a distance-nudge closes. (pq_bfly is a NOISY max-norm — non-monotonic across
  distance — use vdp2/cvvdp as arbiters.) **Section split** (`benchmarks/hdr_
  section_split_2026-07-14.tsv`, jxl-oxide `--with-offset`, 4 cells): LfGlobal
  +12..27 %, DC +3..7 %, AC +1..4 % — **95 % of the gap is in DC+AC COEFFICIENT
  coding (diffuse), only ~10 % LfGlobal signaling**. Our LfGlobal `context_tree`
  = 983 bits (~123 B) at 512² on both SDR and HDR
  (`benchmarks/hdr_lfglobal_dctree_2026-07-14.tsv`). **CORRECTION — the DC tree
  is ALREADY at libjxl parity; do NOT chase a "compact DC tree" lever**: at
  effort 4-7 the encoder uses `build_wp_fixed_dc_tree` (`dc_tree_learn.rs:2751`),
  our BYTE-FOR-BYTE port of libjxl's kWPFixedDC `MakeFixedTree` (same
  `WP_FIXED_DC_CUTOFFS` + same `min_gap = 8*(14-log_px)` size pruning). The tree
  DOES shrink with size (313 tokens at 512², 82 at 64²; e5==e7). The static
  313-token `CONTEXT_TREE_TOKENS` (`context_tree.rs:33`) is only the
  `write_context_tree` fallback these encodes never hit. So the LfGlobal +97 B
  vs cjxl is NOT a bloated-tree holdover — it is UNATTRIBUTED signaling (our
  `dc_entropy_code` DC ANS histograms = 222 B and/or the AC-metadata prefix), not
  separable from cjxl's tree-vs-entropy split without cjxl's sub-breakdown.
  `dc_tree_learning` goes the WRONG way (DC_TREE_VARIABLE at e8 COSTS +0.7-1.6 %).
  **VERDICT: NO clean lever** — DC tree at parity, LfGlobal ~10 % + unattributed,
  the 90 % is diffuse DC/AC coefficient coding. Only next-attempt: a DC/AC
  coefficient-coding RD study on PQ content (histogram clustering + context
  modeling + DC ANS efficiency) — a multi-week research item, not a chunk.
  **UPDATE 2026-07-15 (post e8/e9 fix, ledger #29+#34): the residual e5 gap is a
  distance-calibration OVERSHOOT, not a diffuse coding deficit.** With the
  buttloop-skip fix, e9 WINS (−3..−6 %), e7 ~parity, and only e5 remains (+3.2 %
  matched-distance). But at e5 d2 OURS is FINER quality than cjxl on 12/12 crops
  at the same distance (overshoot); at iso-VDP2-quality ours is RD-competitive
  (1493 −27 %, others ~parity), so the +3.2 % is largely TRADEOFF_QUALITY (same
  shape as ledger #31/#32 screenshots), which the 3-metric guard demotes from
  REAL_LOSS. The 1493 "+47 % AC" is the overshoot spending on finer AC, NOT coding
  inefficiency. The part-A iso-quality deficit (+4.5 %) is confined to AGGRESSIVE
  d4–5.5. **No clean RD lever remains**; a matched-distance lean-out would be a
  content-adaptive e5-HDR quant coarsening (dense HDR-scoped sweep, lateral RD
  move, no free bytes). `benchmarks/hdr_e5_overshoot_2026-07-15.*`.
- **Buttloop memory reduction — measured options (2026-06-23, #93 follow-up).**
  Two threads investigated at the user's request:
  1. **jxl↔butteraugli XYB buffer-sharing is NOT viable** (definitive,
     source-grounded — don't re-attempt). butteraugli's XYB
     (`opsin.rs::opsin_dynamics_image`) is a **spatially-adaptive** opsin: it
     blurs RGB at σ=1.2, derives a per-pixel sensitivity from the BLURRED
     neighborhood, applies it to the original RGB, and scales by
     `intensity_target`. jxl's encoder XYB (`vardct/xyb.rs::convert_rows_to_xyb`)
     is **pointwise** + intensity-scaled. Different transforms → butteraugli
     needs the linear RGB regardless (for the blur), so the encoder's XYB
     planes can't feed it. **Linear-RGB planar is already the shared interface**
     (`compare_linear_planar_into`); the GPU backend already uploads linear
     planes directly (W44-phase3-B4). The only redundant pure-copy is jxl's
     reference deinterleave (`linear_rgb` → `ref_r/g/b`), and eliminating it is
     a net loss with today's API (`new_linear` interleaved CLONES the source
     via `rgb.to_vec()`, vs `new_linear_planar`'s `source: None`). Net: no
     meaningful cross-crate copy win.
  2. **Strip-wise butteraugli is a real memory lever** (measured,
     `imazen/butteraugli` `benchmarks/strip_vs_full_mem_2026-06-23` via the new
     `strip_vs_full_mem` harness): one-shot strip vs full is **2.84–2.97×
     smaller RSS** (3.10→1.09 GiB @16 MP, 6.47→2.26 GiB @36 MP), **BIT-IDENTICAL
     score**, and ~equal-or-faster one-shot. The catch: the buttloop is
     **warm-ref** (precompute once, compare 2–4×) — full amortizes the
     precompute across iters, standalone strip re-walks it, which is why the
     buttloop-wired strip-tile was "measured slower" (W44-PHASE3-B7d). The
     unblock is a **warm-ref strip** (cache per-strip reference precompute,
     reuse across the 2–4 compares) — the unfinished true-tile refactor. For
     the memory-bound `modes_full` sweep this is the highest-leverage per-encode
     win; for latency-sensitive single encodes, weigh the warm-ref re-walk cost.
     heaptrack (`benchmarks/issue93_*`, 12 MP e8) confirms butteraugli's
     working set (precompute + per-compare opsin-blur/diffmap/malta) is ~40–50 %
     of the e8 peak — a strip path bounds all of it.

- **Encoder memory follow-ups (from the 2026-06-13 12 MP HDR cap fix).**
  Three measured-but-unfixed items, deprioritized vs the cap+over-count fix
  that shipped:
  1. `estimate_peak_memory_bytes` — RESOLVED 2026-06-14 by calibration, NOT
     a guessed constant. The old term-by-term model modelled only the
     dimension-driven planes (linear_rgb + XYB + quant_ac) and MISSED the
     entropy-coding/transient working set → ~4× under on lossy, ~14× under on
     lossless (it treated tree-learning as ~8 B/px; measured ~440). Replaced
     by `crate::heuristics::estimate_encode` (new module, zenwebp per-codec
     pattern): `EncodeEstimate { peak_memory_bytes_min / peak_memory_bytes
     (typical) / _max, time_ms, output_bytes }`, model `input + fixed +
     bpp(path, effort)·pixels` with effort STEP jumps (lossy buttloop e≥8,
     lossless tree-learning e≥7) + content mult (min 0.85 / max 1.8). Both
     configs' `estimate_peak_memory_bytes` delegate to `..._max`; new
     `estimate_encode(w,h,layout)` exposes the full breakdown. Constants
     calibrated from the MARGINAL working set (mem_probe `VmHWM` delta,
     12 MP-anchored — no extrapolation): lossy 75/87/300 B/px (e5/e7/e8+),
     lossless 88/135/440 B/px (e5/e6/e7+). Provenance
     `benchmarks/mem_peak_calibrate_libharness_2026-06-14.tsv`; harness
     `scripts/mem_peak_calibrate.py` + `examples/mem_probe.rs`. Bit depth
     barely moves it (8 vs 16-bit ≈ 75 vs 72 B/px — f32 internals dominate,
     only the input buffer carries bpp). Commits ntszwlux (module) +
     ltqvptqw (rewire) + 44a929b6 (refinement). The e8/e10 points, the RGBA
     alpha term, and the content-spread percentiles were settled by a
     focused 7-class × 1024² × e7/8/9/10 × rgb/rgba grid (112 cells, ~4 min,
     benchmarks/mem_peak_quick_2026-06-14.tsv + scripts/mem_peak_fit.py):
     lossy e8/e9/e10 are one flat band at 12 MP (lossy is sub-linear in
     size); lossless is ~size-independent, adds an e10 band (~620 B/px,
     +35 %) + a +230 B/px alpha term (lossy+alpha is noise). estimate_encode
     now takes has_alpha. No further sweep warranted — a ≥50-img/class run
     was tried and explicitly cut as overkill; the 7-class grid pins every
     band and MULT_MAX stays 1.8 as the conservative cap.
  2. e7 real-RSS gap vs cjxl — LARGELY ADDRESSED 2026-06-13. Root cause
     (heaptrack peak attribution): `compute_epf_sharpness` ran its 2-3
     candidates via `parallel_map`, each cloning base_recon + scratch
     (~432 MB/candidate at 12 MP) → ~1.3 GB held at once, the single
     biggest real-memory consumer. Fixed: sequential candidates + reused
     buffers + strip-parallel `compute_block_l2_errors` (byte-identical,
     hash-locks 48/48). 12 MP e7 RSS 2.07 → 1.55 GB (−27%, gap to cjxl
     1.23 GB roughly halved); e9 2.15 → 1.61 GB. Wall +7 % e7 / +3 % e9
     (sequential apply_epf loses candidate overlap; the residual gap to
     cjxl is the entropy-coder/token materialization, still unattributed).
  3. VDP2 / butteraugli ref-plane dedup — SHIPPED 2026-06-13 (byte-
     identical). The VDP2-lite metric is in jxl-encoder
     (`hdr_vdp2_lite.rs`), NOT zenmetrics (earlier note was wrong). Added
     `compare_vdp2_interleaved` (reads the ref straight from interleaved
     `linear_rgb` — bit-identical to the planar path, pinned by
     `vdp2_planar_and_interleaved_bit_identical`), so the VDP2 path no
     longer deinterleaves 3 planar reference planes; the butteraugli path
     now builds them only transiently for `set_reference` and drops them
     before the loop. Frees ~144 MB of buttloop-PHASE working set on both
     paths. NOTE: headline peak RSS barely moved (e9 1.61 → 1.59 GB, −22
     MB) — the encoder's peak is the EPF sharpness search (a different
     phase), not the buttloop, so removing buttloop-phase buffers doesn't
     lower the high-water mark. The win is reduced memory pressure during
     the loop + removed redundancy, not peak. Further PEAK reduction must
     target the EPF search (base_recon + recon clone + step0 buffers).
- **Allocation-count vs libjxl — TWO NAIVE FIXES RULED OUT 2026-06-13.**
  We do ~1.45 M allocs at 12 MP e9 d4 vs libjxl's 831 k (1.75×), but
  *temporary* allocs already match (104 k ≈ 105 k), so the excess is
  long-lived tiny-byte allocations — likely NOT on the wall-time critical
  path (un-profiled). Heaptrack alloc-COUNT attribution: entropy
  `AccumulatedAnsData` (merge/add_tokens/Histogram) ~65 %, `dot_detection`
  14 %, DC `find_best_split` 12 %. Two byte-identical "plug-in" fixes were
  tried and BOTH REGRESSED, do not re-try:
  (a) `value_freqs`/`lz77_freqs` `BTreeMap<u32,u32>` → `hashbrown::HashMap`:
  **+11 %** allocs. Rust's `BTreeMap` is a B-tree (~11 entries/node) so a
  small map = 1 node alloc; hashbrown resizes its buffer 3-4× as it grows.
  For "many small freshly-built maps" BTreeMap wins.
  (b) pre-reserving each accumulator `Histogram`'s counts to
  `ANS_MAX_ALPHABET_SIZE` (256): **+132 %** allocs. `AccumulatedAnsData::new`
  builds `num_contexts` histograms PER GROUP but most contexts are EMPTY in
  a given 256² group — lazy `Vec::new()` costs 0 allocs for an empty
  histogram; pre-reserving forces a 1 KB alloc on every empty one.
  The real lever is architectural — the sparse per-group accumulator is
  rebuilt per group; a pool/reuse (the existing `Histogram::clear`/
  `copy_from` infra retains capacity, but `BTreeMap::clear` frees nodes) or
  a sparse representation, NOT a data-structure swap. Gate any such work on
  a callgrind malloc-fraction profile first — the temporary-alloc parity
  says the allocator is probably not the bottleneck.
- **Lossless screenshots wall — ARC COMPLETE 2026-06-10** (#41 closing
  ledgers on the issue): B1 gather row staging, B2 batched traversal,
  lane-per-predictor, WP fusion, radix cmp (chunk 1, `a47fabc4`),
  estimate_cost LUT, capacity reserves all SHIPPED byte-identical; WP
  batching / inline-dedup-≥8MP / pair-sort / rayon-entry variants
  measured-REJECTED with committed data. **MSD radix bucketing (chunk 2)
  was NOT shipped by the cited `fdb8dae6`**: that commit contains the
  benchmark report but no tree-learn source change. The old statement
  "never benched" was wrong: `perf_radix2_msd_2026-06-10.{tsv,meta}`
  records five cells under load, not a quiet acceptance result. **CLOSED as
  superseded, 2026-09-08**: main's `packed_sort_walk` already performs
  two-byte prefix partitioning (`5119668d`) plus adaptive refinement and
  deterministic parallel scatter (`f8adc43f`), packing keys per partition.
  Its raw-property-retaining path preserves representative order. The old
  all-key-buffer patch `75882a9e` is preserved on
  `superseded/dev-msd-radix-bucketing`; see the smart-effort audit for proof.
  Do not reapply it or equate supersession with a measured slowdown. Day deltas: lossless e7 −8…−12 % on screens/docs
  (more on photos with hist-sub), e5 −9…−12 %, lossy e3/e4 ≈ −25 %
  (dump env-hook gates + classifier skip). Bench via
  `scripts/bench_lossless_ab.py` on
  `benchmarks/lossless_bench_set_2026-06-10.tsv` (43 picks, feed
  `bench_input`). Remaining symbols are pinned core work — see
  `perf_gather_profile_2026-06-10.meta` addenda + the #41 close-out.
- **Lossy-low hygiene rule (2026-06-10)**: DIAGNOSTIC dump env hooks go
  behind the `__env_var_diagnostics` cargo feature (compiled out of
  default builds entirely — six dump modules + the inline dump sites now
  are; dump-driver examples declare `required-features`). Inside the
  feature, keep the once-presence OnceLock gate so set-but-unused hooks
  stay cheap. BEHAVIOUR-override env hooks (gate fallbacks, dispatch
  disables, buttloop scales) stay runtime — the override test contract
  and A/B harnesses run against production builds. Pre-encode analysis
  passes MUST be gated/lazy on their consumers' bands (ZenanalyzeProxies
  precedent: 24 % of e3 CPU computed-and-discarded). New hooks that
  probe env or sweep pixels per block/image need a profile cell at
  lossy e3 before landing.
- **BestSplit side-costs rider — SHIPPED 2026-06-10** (byte-identical;
  six engine sites consume sweep-carried best_l/r_cost; permanent
  debug-asserts verify carried == recomputed at every site). Quiet-machine
  wall: lossless photos -1.3..-1.8 % at 1T (e7+e9), -0.8 % 8T; controls
  within noise (`benchmarks/perf_bestsplit_rider_2026-06-10.quiet.tsv`).
- **Dispatch chunks 2b/2d** (issue #43): 2d = fine_grained_step at e9 on
  ≥4 MP (Pareto sweep first); 2b = DCT64 distance-gate expansion on medium
  (measure picks first). 2a + 2c shipped.
- **imazen-26 re-baselining**: validate the 2c screenshot lift on the
  8000/8100 strata; longer-term re-baseline the screenshot-class gates
  (W44-105/107/108 thresholds were calibrated on gb82-sc's 10 images only).
  The k-means lossless set covers 3/5 web-screenshot viewports — add
  2880×1800 retina cells explicitly when validating screenshot gates.
- **JPEG lossy productization** (relative/inferred quality targeting + the
  quality-threshold router): build in `~/work/zen/zenjxl` with a scorer
  callback; jxl-encoder keeps only the PreserveJxl coeff path +
  `--jpeg-coarsen` + `coarsen_policy`. Harness to port:
  `benchmarks/jpeg_lossy_closed_loop_2026-05-28.py`.
- **Residual JPEG-transcode gap** +0.115 % vs cjxl-e7 (200-file): distributed
  micro-overhead, no single structural lever. Localize any future gap with
  `jxl-oxide info --with-offset` section diffs first.
- **Phase 8-zensim**: K_TILE_NORM refit (65 % → 85 %+ Pareto target);
  zensim-gpu GPU-native diffmap kernels (currently CPU-fallback).
- **cvvdp-cpu structural perf**: strip-pipeline + f16 (150 ms → 50 ms at 1024²)
  in the zenmetrics repo.
- Open issues: #64 (DC-tree hot-path: hist-sub chunk 1 SHIPPED, -20.7 %
  mean on lossless photos; remaining = the screenshots item above +
  MABSplit), #43 (dispatch 2b/2d), #41 (gather/collect/WP — option C
  list), #25 (k_ac_quant — follow-ons A/C only; default-flip AND the
  follow-on B smooth-photo proxy gate are both RULED OUT, see
  "Quantization / k_ac_quant" above), #45 (e10/e11 smart modes), #24
  (lossless e9 picker — re-baseline EV after hist-sub dropped e9 walls
  10-38 %).

### Reference findings (stable)

- **CfL on DC/LLF**: AC-only CfL is CORRECT — the decoder's
  `LowestFrequenciesFromDC` overwrites LLF after DequantLane, so
  coefficient-level CfL on LLF is discarded; full CfL scores SSIM2 ≈ -40.
- **EX-J1 Steiner ANS + EX-J2 per-context LZ77 distance contexts**: both
  wire-format-impossible (alias method spec-mandated; single distance context
  hardcoded in every decoder). Don't re-investigate; details in CODE-HISTORY.md.
- **Picker oracle sweeps (2026-04-30)**: TSVs archived at
  `/mnt/v/output/jxl-encoder/picker-oracle-2026-04-30/` (165k lossless +
  610k lossy rows); reproducible via `examples/{lossless,lossy}_pareto_calibrate`.
- **alpha_distance**: bit-exact MAE parity with cjxl `--responsive=0`; the gap
  vs cjxl-default is the unported Squeeze-on-extras path (multi-week), then
  ChannelCompact for extras, then the entropy-coder gap on alpha residuals.

## Build Commands

**CI target override (owner directive 2026-09-08): macOS Intel is disabled.**
Keep macOS ARM64, Windows ARM64, and i686 coverage. This project-specific
directive overrides the shared requirement to include a macOS Intel runner.

```bash
# Build
cargo build

# Test
cargo test

# Clippy
cargo clippy -- -D warnings

# Format
cargo fmt

# RD regression test (6 images x 2 distances, ~3 min debug)
just rd-regression

# Regenerate hash lock sidecar after intentional encoding changes
just update-hashes

# Compare quality vs cjxl (CSV-backed, CID22 images, Rust butteraugli + ssim2)
just quality-compare

# 6-panel visual comparison (ours/cjxl side by side, errors below, delta bottom-left)
just compare-visual source.png ours_decoded.png cjxl_decoded.png 4.0 [output_dir]
```

## Pre-Commit Checklist

Run before every commit:
```bash
cargo fmt && cargo clippy --workspace --all-targets -- -D warnings && cargo test
```
(`--all-targets` is load-bearing: test/example/bench targets carry their own
feature unification — the 2026-07 zenjpeg nightly break was only visible
there, and CI enforces the same flags.)

Run `just rd-regression` after any change to encoding, quantization, or entropy coding
to verify no quality/size regressions.

## Workspace Structure

```
jxl-encoder-rs/
├── jxl_encoder/             # Main encoder library
│   ├── src/
│   │   ├── api.rs             # Public API (LossyConfig, LosslessConfig, EncodeRequest)
│   │   ├── bit_writer.rs      # Bitstream writing
│   │   ├── entropy_coding/    # ANS, Huffman, HybridUint, LZ77, tokens
│   │   ├── headers/           # File and frame headers
│   │   ├── icc.rs             # ICC profile encoding
│   │   ├── image/             # Image buffer types
│   │   ├── modular/           # Modular (lossless) encoder + FrameEncoder
│   │   ├── vardct/            # VarDCT (lossy) encoder
│   │   │   ├── perceptual_loop.rs      # Metric-agnostic quantization loop (was butteraugli_loop.rs)
│   │   │   ├── perceptual_backend.rs   # PerceptualBackend trait + construct_backend dispatch
│   │   │   ├── cvvdp_backend.rs        # Gpu/CpuCvvdpBackend (feature cvvdp-loop)
│   │   │   ├── zensim_backend.rs       # Gpu/CpuZensimBackend (feature zensim-loop)
│   │   │   ├── cvvdp_targets.rs        # CVVDP per-distance JOD calibration table
│   │   │   └── zensim_targets.rs       # Zensim per-distance calibration table
│   │   └── error.rs           # Error types
└── jxl_encoder_cli/         # Command-line tool (cjxl-rs)
```

**Note**: `vardct/butteraugli_loop.rs` was renamed to `perceptual_loop.rs`
in the multi-metric refactor (2026-05-25). The historical Investigation
Notes below still reference the old name — those are dated records, not
live file paths.

## Porting Guidelines

### Reading libjxl Encoder Code

Key files to port from `libjxl/lib/jxl/`:
- `enc_bit_writer.cc/h` - BitWriter (DONE)
- `enc_ans.cc/h` - ANS entropy encoder
- `enc_huffman.cc/h` - Huffman encoder
- `enc_modular.cc/h` - Modular (lossless) encoder
- `enc_frame.cc/h` - Frame assembly
- `enc_group.cc/h` - Group encoding
- `enc_transforms.cc/h` - Color transforms
- `enc_ac_strategy.cc/h` - AC strategy for VarDCT
- `enc_xyb.cc/h` - XYB color space conversion

### Matching Patterns with jxl-rs Decoder

- Use similar module structure to jxl-rs decoder
- Match error types and Result patterns
- Reuse types from decoder where possible (headers, color encoding)
- BitWriter should be symmetric with BitReader

### Test Strategy

1. Unit tests for individual components
2. **Round-trip tests with jxl-rs** (PRIMARY): encode -> decode with jxl-rs crate
3. **Round-trip tests with djxl**: encode -> decode with libjxl CLI for reference compatibility
4. Round-trip tests with jxl-oxide: encode -> decode as secondary validation
5. Parity tests: compare byte output with libjxl reference
6. Use test images from `~/work/codec-corpus/`

**Corpus note (2026-06-10)**: `~/work/codec-corpus/imazen-26/` is the new
stratified 21-class corpus (6.6 GB, per-folder `MANIFEST.tsv` + unified
`CORPUS-MANIFEST.tsv` with dims/format/license/provenance). For
SCREENSHOT-class measurement prefer it over gb82-sc's 10 retro images:
`8000-lilith-mobile-screenshots/` (32 modern mobile captures, 1080×2520
class) + `8100-lilith-web-screenshots/<viewport>/` (370 web captures at 5
viewport sizes, 375×667 → 2880×1800). It also adds content classes no
prior bench covered: document scans (NPS/EPA/NOAA), patents, manuscripts,
plots, renders, textures, AI illustrations. Keep gb82-sc cells in benches
for continuity with the W44-era baselines; add imazen-26 strata for
coverage. Stratify by folder, don't random-sample the modal class.
For LOSSLESS perf benches use the pre-selected k-means set
`benchmarks/lossless_bench_set_2026-06-10.tsv` (43 picks / 13 core across
23 strata ≤16 MP: PNG classes + the JPEG photo classes pre-decoded to
stripped PNGs under `/mnt/v/input/jxl-encoder/lossless-bench-imazen26-png/`
— feed the `bench_input` column, never raw .jpg; provenance + tier rule +
caveats in its `.meta`; regenerate via
`scripts/select_lossless_bench_imazen26.py`).

**CRITICAL**: All roundtrip validation tests MUST include jxl-rs. Do not create tests
that only use jxl-oxide or only use djxl - always include jxl-rs as well.

**CRITICAL: multi-group variants are REQUIRED in every tested path** (user
directive 2026-06-11). Every lock/roundtrip surface that exercises an
encode path MUST include a >256px (multi-group) cell alongside any
single-group fixtures — the entire multi-group lossless path had ZERO
byte-lock coverage until 2026-06-11, which is exactly where #68's two e9
desyncs and the #69 LZ77/palette drops hid. Procedural PRNG fixtures keep
committed bytes at zero (see `hash_lock_features.rs`'s 512x512 cells:
lossless noise e7/e9, LZ77-firing tiled e8, palette blocky e7, lossy
VarDCT e5/e7, RGBA-with-alpha, bilevel gray). New paths get a multi-group
cell in the same commit that adds the path.

**CRITICAL: jxl-oxide linear output**: When using jxl-oxide for metric computation
(butteraugli, SSIM2), ALWAYS request linear output:
```rust
let mut image = jxl_oxide::JxlImage::builder().read(reader)?;
image.request_color_encoding(jxl_oxide::EnumColourEncoding::srgb_linear(
    jxl_oxide::RenderingIntent::Relative,
));
```
Without this, jxl-oxide applies sRGB gamma (because our file header signals Srgb
transfer function), producing sRGB f32 values. Feeding sRGB to butteraugli_linear()
or double-gamma-encoding for SSIM2 produces garbage metrics (butteraugli 49-60,
SSIM2 -30 to -50). This bug was silently present from the transfer function fix
(d8c34ff) until caught in a334b28.

### CRITICAL: No Synthetic-Only Quality Tests

**Synthetic images (gradients, solid colors, checkerboards) mask real bugs.**

The `raw_quant=1` bug is a perfect example:
- Synthetic tests: SSIM2 63-85 (PASSING)
- Real photos: SSIM2 23 (4x worse than libjxl)

**Rules:**
1. **Quality validation tests MUST use real photos** from `~/work/codec-corpus/`
2. Synthetic images are OK for unit tests (DCT correctness, bit-exactness)
3. Synthetic images are OK for decode-only tests (does it parse without error?)
4. **Quality thresholds MUST be validated on real photos**, not synthetic images
5. When a synthetic test passes but real photos fail, the synthetic test is LYING
6. **ANS/entropy tests MUST use real photos or complex real-world distributions**.
   Gradients and other synthetic content produce degenerate histograms that let ANS
   "cheat" — the omit_pos bug only manifested on CLIC photos with many symbols at
   the same logcount, never on gradients. Synthetic images for ANS are only OK for
   basic "does it parse" smoke tests, never for correctness validation.

**Mandatory quality test:**
```bash
cargo test test_save_broken_image -- --ignored --nocapture
# Must produce SSIM2 > 70 on real photo (currently broken due to raw_quant=1)
```

## CRITICAL: Patterns of Mistakes to Avoid

**MANDATORY READING before making any changes to this codebase.**

Analysis of 69 commits from Dec 28, 2025 - Jan 3, 2026 reveals systematic patterns of mistakes that have caused significant wasted effort and looping. These patterns MUST be avoided going forward.

### Mistake Pattern 1: False Positive Tests (HIGHEST SEVERITY)

**What happened (multiple times):**
- Commit 66a8934 (Jan 1): "test: add comprehensive VarDCT decoder validation tests"
- Commit 4e4f0ef (Jan 3): "docs: correct false claims about VarDCT working"
- Commit 83605ed (Jan 3): "fix: correct VarDCT tests to verify rendering, not just parsing"
- Commit bf6f0a2 (Jan 3): "fix: make all lossy VarDCT tests actually render frames"

**The mistake:** Tests called `JxlImage::builder().read()` which ONLY parses headers, never `render_frame()` which actually decodes pixels. Result: claimed "356 tests pass, VarDCT works!" when VarDCT was completely broken.

**Why this is severe:** False confidence led to documentation claims, commit messages, and wasted debugging time investigating wrong theories.

**Rules to prevent:**
1. **NEVER** declare success based on parsing alone - ALWAYS call `render_frame()` for image decoders
2. **NEVER** trust test counts - verify what tests actually test
3. **ALWAYS** manually verify claimed functionality before documenting it as working
4. Use `test_helpers.rs` standardized roundtrip functions that enforce full decode path
5. When adding validation, add it to ALL existing tests, not just new ones

**Detection:**
- If tests pass but manual testing fails, tests are false positives
- If commit message says "fix: make tests actually test X", previous tests were false positives
- If docs say something works but files don't decode, tests lied

### Mistake Pattern 2: Re-Investigating Already-Documented Bugs

**What happened:**
- Commit 8491735 (Jan 2): Fixed `TransformId=3` error for lossless Modular (missing num_dist field)
- Commit 9d4141d (Jan 3): INVESTIGATION.md documented `TransformId=3` error for VarDCT lossy: "8x8 lossy: FAILS (InvalidEnum TransformId=3)"
- Commit 8874f01 (Jan 3, same day): "Found" TransformId=3 error "again", wrote "Investigation continues for the TransformId error" as if discovering it for the first time

**The mistake:** Did not read existing docs or git history before "investigating." Re-discovered the exact same bug that was documented hours earlier.

**Why this is severe:** Wasted time on duplicate investigation. No progress made despite spending time.

**Rules to prevent:**
1. **BEFORE investigating a bug, read:**
   - `CLAUDE.md` (Known Bugs, Resolved Bugs sections)
   - `docs/CODE-HISTORY.md` (chronological bug history)
   - Recent git log (`git log --oneline --since="3 days ago" -30`)
   - `git log --grep="<error message>" --all`
2. **IF bug is already documented:**
   - Read what was already tried
   - Continue from where previous investigation left off
   - Update existing documentation, don't create duplicate sections
3. **NEVER** claim to have "found" a bug without checking if it's already known

**Detection:**
- If investigation notes say "Found bug X" but git history shows bug X documented earlier, it's duplicate work
- If commit message references an error that appears in earlier commits, check if it's already investigated

### Mistake Pattern 3: Creating Buggy Infrastructure to Prevent Bugs

**What happened:**
- Commit 9d4141d (Jan 3): Created `test_helpers.rs` to "prevent false positive loops"
  - Created `parse_encoding_mode()` that searches `for start_bit in 30..70`
  - This had a bug: found file header's `num_extra_channels=0` (bit 31) instead of frame header's `all_default` (bit 40)
  - Result: detected Modular when bitstream was actually VarDCT
- Commit 8874f01 (Jan 3, hours later): "fix: correct encoding mode detection in test_helpers"
  - Changed search range to `38..70` to skip file header
  - This "fixed" the bug in the solution that was supposed to prevent bugs

**The mistake:** Created test infrastructure without thoroughly testing it. The infrastructure itself had a false positive bug!

**Why this is severe:** Infrastructure bugs are worse than regular bugs because they give false confidence and affect all future tests. The solution to prevent mistakes became a source of mistakes.

**Rules to prevent:**
1. **Test the test infrastructure:**
   - When creating test helpers, test them against known-good and known-bad bitstreams
   - Create reference files with cjxl to validate parsing logic
   - Don't assume helper code is correct just because it's "simple"
2. **Validate with external truth:**
   - Use djxl, jxl-oxide, or jxl-rs to decode files and verify our parser agrees
   - Compare parser results against specification examples
3. **Don't use new infrastructure immediately:**
   - Test it standalone first
   - Verify it catches bugs it's supposed to catch
   - Verify it doesn't have false positives/negatives

**Detection:**
- If test infrastructure has bugs fixed shortly after creation, it wasn't tested properly
- If "fix:" commits appear for test helpers, those helpers were shipped broken

### Mistake Pattern 4: Documentation Claims Without Verification

**What happened:**
- Multiple commits claimed VarDCT "works" or "is complete"
- Commit 4e4f0ef explicitly titled: "docs: correct false claims about VarDCT working"
- Claims appeared in:
  - Status docs: "VarDCT: ✓ Complete"
  - Commit messages: "feat: complete VarDCT AC coefficient encoding pipeline"
  - Code comments

**The mistake:** Updated documentation to claim success based on tests passing, without manual verification that the feature actually works end-to-end.

**Why this is severe:** False documentation wastes everyone's time (including future self). Reading docs that say something works, then discovering it doesn't, destroys trust in all documentation.

**Rules to prevent:**
1. **NEVER claim something works without:**
   - Manual testing with reference decoder (djxl)
   - Visual inspection of decoded output for image codecs
   - Comparison with reference encoder output (cjxl)
   - Both jxl-rs AND jxl-oxide decoding successfully
2. **Use accurate status markers:**
   - ✓ Complete: Fully working, tested with multiple decoders, matches reference
   - ⚠ Partial: Some functionality works, but not all cases
   - ⚙ In Progress: Implementation exists but not tested
   - ✗ Broken: Implementation exists but known to fail
   - ❌ Not Started: No implementation
3. **When correcting false claims:**
   - Update ALL locations (docs, comments, commit messages can't be changed)
   - Document WHY the claim was false (what test was inadequate)
   - Document WHY the claim was false in CLAUDE.md

**Detection:**
- If commit says "correct false claims", previous documentation lied
- If docs say "complete" but bugs exist, documentation is premature
- If different docs contradict each other, at least one is wrong

### Mistake Pattern 5: Multiple Corrections of Same Issue

**What happened (same day, Jan 3):**
- Commit 4cef0e1: "fix: correct VarDCT modular substream encoding"
- Commit 07cfdaf: "fix: correct VarDCT modular substream encoding for jxl-oxide"
- Commit 44d8d58: "fix: correct modular frame header and prefix code encoding"

**The mistake:** Fixed part of the problem, committed, then discovered the fix was incomplete, fixed more, committed again. Multiple "fix: correct X" commits for the same X indicates incomplete understanding before first fix attempt.

**Why this is severe:** Each commit should be a complete fix for an issue. Multiple correction commits indicate:
- Didn't understand the full problem before attempting fix
- Didn't test the fix thoroughly before committing
- Possibly making changes without understanding (trial and error)

**Rules to prevent:**
1. **Before fixing a bug:**
   - Understand the FULL scope (trace all consumers of wrong data)
   - Write a failing test that reproduces the bug
   - Understand WHY the bug exists, not just WHERE
2. **After fixing a bug:**
   - Verify fix with multiple decoders (jxl-rs, jxl-oxide, djxl)
   - Test edge cases, not just the specific case that failed
   - Check if other code makes the same mistake
3. **Batch related fixes:**
   - If you discover "fix was incomplete" within hours/days, you didn't understand it
   - Better to spend more time understanding before committing partial fix

**Detection:**
- Multiple commits with "fix: correct X" for same X
- Commits saying "fix: improve X" shortly after "feat: add X"
- Commit message says "was inverted" or "was using wrong Y" (didn't verify before first commit)

### Mistake Pattern 6: Investigation Loop - Same Error, Different Names

**What happened:**
- Jan 2: `TransformId=3` error in lossless (missing num_dist) - FIXED
- Jan 3 (multiple commits):
  - "investigate: correct VarDCT bug analysis - ALL sizes fail"
  - "investigate: document VarDCT single-group bug"
  - "investigate: root cause analysis for VarDCT AC coefficient loss"
  - All finding variations of the same underlying issue: VarDCT bitstream is wrong

**The mistake:** Created multiple investigation documents, status files, and commit messages about what's fundamentally the same bug (VarDCT encoder produces invalid bitstream), just observed in different ways.

**Why this is severe:** Makes it impossible to track what's actually been tried. Investigation notes become noise instead of signal.

**Rules to prevent:**
1. **Use ONE place for investigation state:**
   - CLAUDE.md "Known Bugs" section is the single source of truth
   - Don't create STATUS.md, NOTES.md, INVESTIGATION.md, etc.
   - Use dated entries with clear status labels
2. **Link related errors:**
   - If seeing multiple symptoms (UnexpectedEof, InvalidEnum, byte corruption), they may be the same root cause
   - Document the connection: "This may be related to issue from YYYY-MM-DD"
3. **Update in place:**
   - If investigation reveals new info, UPDATE the existing section
   - Don't create "investigate: correct VarDCT bug analysis" - just update the analysis

**Detection:**
- Multiple files documenting same issue (scattered .md files all about the same bug)
- Multiple commits with "investigate:" prefix in same day for same component
- Commit message says "correct X analysis" meaning previous analysis was wrong

### Mistake Pattern 7: Not Reading Code Before Claiming Understanding

**What happened:**
- Commit a1b8fc4: "fix: use correct global_scale_float for quantization (was inverted)"
- Commit 1083e63: "fix: correct LZ77 channel boundaries and prediction function"
- Commit 3f0bace: "fix: use Huffman codes from build_and_store_huffman_tree"

**The mistake:** Code had fundamental errors that should have been caught by reading it before claiming it was complete:
- Used inverted quantization scale
- Used wrong prediction function despite documenting the right one
- Generated Huffman codes but didn't use the codes that were generated

**Why this is severe:** These are not edge case bugs - they're fundamental logic errors that make the code completely wrong. They should never have been committed in the first place.

**Rules to prevent:**
1. **Before committing implementation:**
   - Read through the code line by line
   - Verify variable names match their semantics (scale vs inverse_scale)
   - Check that documentation matches code
   - Verify all computed values are actually used
2. **For porting from reference:**
   - Read the reference implementation COMPLETELY
   - Don't assume "similar" code does the same thing
   - Verify matching inputs produce matching outputs (parity tests)
3. **Red flags to catch:**
   - Variable named X but used as inverse_X
   - Function returns value that's never used
   - Comment says "use X" but code uses Y

**Detection:**
- Commit message says "was inverted" or "was wrong" for basic logic
- "fix: use X" implies previous code computed X but didn't use it
- Bug found by reviewer/testing that should have been obvious from reading code

### Mistake Pattern 8: Bitstream Tracing Added Too Late

**What happened:**
- VarDCT implemented across multiple commits (Jan 1)
- Bitstream tracing added Jan 3 (commits 24421d7, 6c11635, 543f1dc)
- By this time, VarDCT already broken and being debugged

**The mistake:** Implemented complex bitstream encoding without the ability to inspect what was being written. Only added tracing after bugs were discovered and debugging was difficult.

**Why this is severe:** Debugging bitstream issues without seeing what's written is extremely difficult. Tracing should be built in from the start, not retrofitted.

**Rules to prevent:**
1. **Add tracing FIRST when implementing bitstream code:**
   - Before writing first `writer.write()`, add `trace_write!` infrastructure
   - Use the existing trace macros: `trace_write!`, `trace_section!`, `trace_note!`
   - Make tracing zero-cost with feature flag (already implemented)
2. **Never remove tracing:**
   - Keep `trace_write!` even after code works
   - This is debugging infrastructure for future issues
   - Zero cost when feature disabled
3. **Use tracing during development:**
   - Run tests with `--features trace-bitstream` to see what's written
   - Compare trace output with reference encoder
   - Verify bit positions match expected layout

**Detection:**
- If debugging commit adds tracing, tracing should have existed from the start
- If can't explain where bytes come from, need more tracing

## Proof-by-Tests Investigation Methodology (MANDATORY)

**Do not guess. Build a stack of invariant tests that accumulate until the bug is proven.**

The ANS omit_pos bug was found this way: Layer 1 (ANS symbol roundtrip) passed →
Layer 2 (histogram serialization roundtrip) failed → root cause pinpointed immediately.
Guessing would have taken days longer.

### Rules

1. **Layer your invariants from coarsest to finest:**
   - Layer 0: Does it compile? Do existing tests pass?
   - Layer 1: Does each component roundtrip in isolation? (encode → decode → compare)
   - Layer 2: Does serialization roundtrip? (write to bits → read back → compare)
   - Layer 3: Does the full pipeline produce valid output? (encode → external decoder)
   - Layer 4: Is the output correct? (quality metrics on real photos)

2. **Each layer MUST be a test that stays in the codebase:**
   - Not a one-off printf. A `#[cfg(debug_assertions)]` check or a `#[test]` function.
   - If you add a diagnostic check that finds a bug, keep it as a permanent invariant.
   - Gate verbose output behind `#[cfg(feature = "debug-tokens")]`, not behind nothing.

3. **When a layer passes, record that fact and move to the next layer:**
   - Don't re-investigate passing layers. The test proves they work.
   - Focus effort on the first failing layer — that's where the bug lives.

4. **Never skip to guessing before exhausting invariant layers:**
   - If you find yourself saying "maybe it's X", write a test that proves or disproves X.
   - If you can't write a test, you don't understand the problem well enough yet.

5. **Real data only for integration layers (3+):**
   - Synthetic data hides bugs (see: ANS omit_pos, raw_quant=1).
   - Use CLIC 2025 photos or `~/work/codec-corpus/` for any test above Layer 2.

## Invariant Preservation Across Sessions (MANDATORY)

**Every finding and proof-narrowing of invariants MUST be recorded in CLAUDE.md.**

Context compaction loses knowledge. The only way to preserve it is to write it down and commit it.

### Rules

1. **Commit findings immediately:**
   - When a layer passes, record it in CLAUDE.md "Investigation Notes" with the test name
   - When a layer fails, record what was ruled out
   - Include the commit hash where the test was added

2. **Format for tracking features under development:**
   ```markdown
   ### Feature: <name> (IN PROGRESS)

   #### Proven Layers
   - [x] Layer 1: Transform roundtrip (`test_dct_4x8_roundtrip`, commit abc123)
   - [x] Layer 1: Quant weights match libjxl (`test_dct4x8_quant_weights`, commit def456)
   - [ ] Layer 2: Tokenization roundtrip (IN PROGRESS)
   - [ ] Layer 3: External decoders
   - [ ] Layer 4: Quality on real photos

   #### Ruled Out
   - Transpose bug: verified output layout matches C++ (see test_dct4x8_layout)
   - DC extraction: spatial ordering confirmed correct (see test_dc_from_dct_4x8)

   #### Open Questions
   - Strategy selection threshold needs tuning after Layer 4
   ```

3. **After context compaction:**
   - FIRST action: read CLAUDE.md
   - Resume from the first unchecked layer
   - Do NOT re-investigate proven layers

4. **Commit atomically:**
   - Each layer proven = one commit with test + CLAUDE.md update
   - Message format: `test: prove Layer N for <feature> - <what was proven>`

5. **Clean up completed features:**
   - Move completed feature tracking from "Investigation Notes" to appropriate sections
   - Keep the record of what was proven (tests are the permanent proof)

## Investigation Documentation (MANDATORY)

**CLAUDE.md is the single source of truth for all debugging investigations.**

Do NOT create separate INVESTIGATION.md, STATUS.md, or similar files.
Active bugs go in "Known Bugs (ACTIVE)". Resolved bugs go in "Resolved Bugs".
Historical context lives in `docs/CODE-HISTORY.md`.

### Rules

1. **Keep CLAUDE.md up to date at ALL times** - Update immediately when you discover something
2. **Move resolved items promptly** - Keep "Known Bugs" lean, move fixes to "Resolved Bugs"
3. **Label findings by confidence level:**
   - `[PROVEN]` - Verified with evidence (include proof: test output, hex dump, etc.)
   - `[LIKELY]` - Strong evidence but not conclusive
   - `[SUSPICION]` - Educated guess, needs investigation
   - `[THREAD]` - Investigation path to explore
   - `[RULED OUT]` - Investigated and disproven (explain why)
   - `[RESOLVED]` - Issue was fixed (link to commit)

### Format

```markdown
### YYYY-MM-DD: Issue Title

**Status**: [ACTIVE|RESOLVED|BLOCKED]

**Summary**: Brief description of the problem.

**Findings**:
- [PROVEN] X causes Y (proof: `cargo test foo` output shows...)
- [SUSPICION] Could be related to Z
- [THREAD] Need to check if W affects this

**What's Been Tried**:
- Tried A - didn't work because...
- Tried B - partial success, revealed...

**Next Steps**:
1. Investigate X
2. Test Y with Z
```

### Why This Exists

Investigation loops have wasted weeks of effort. Proper documentation prevents:
- Re-discovering the same bug
- Re-trying failed approaches
- Losing context between sessions
- Multiple people investigating the same issue

## Bitstream Tracing (NEVER REMOVE)

**The `trace_write!`, `trace_section!`, `trace_note!`, and `trace_bytes!` macros are MANDATORY instrumentation. NEVER remove them.**

### Why This Exists

VarDCT debugging has consumed months of effort. These macros provide zero-cost tracing (compiled out without `--features trace-bitstream`) that shows exactly what's written to the bitstream.

### Rules

1. **NEVER remove trace macros** - They are critical debugging infrastructure
2. **ALWAYS add tracing when writing new bitstream code** - Every `writer.write()` should use `trace_write!`
3. **Use sections for structure** - `trace_section!(begin/end ...)` to show hierarchy
4. **Include semantic descriptions** - Explain what values mean, not just what they are

### Usage

```bash
# Enable tracing for debugging
cargo test --features trace-bitstream -- --nocapture 2>&1 | tee trace.log

# Normal build (zero cost - tracing compiled out)
cargo build
```

### Conversion Pattern

```rust
// WRONG - no tracing
writer.write(2, 0)?;

// CORRECT - with tracing
trace_write!(writer, 2, 0, "frame_type", "RegularFrame")?;
```

### Output Format

```
[bit_pos] SECTION.field: value (n_bits bits) = 0bXXXX // description
```

## Buffer Padding Rule

Always pad and align buffers to the working tile/block size upfront, with edge replication,
rather than adding bounds checks and scalar fallback paths throughout the processing code.
Wasting a few bytes of memory is cheaper than scattered branches and prevents entire classes
of off-by-one / OOB bugs. The adaptive_quant OOB bug (Jan 31, 2026) was caused by operating
on unpadded dimensions — the C++ reference pads first and never worries about it again.

## Notes

- The encoder produces little-endian bitstreams (LSB first within bytes)
- JXL signature is 0xFF 0x0A
- Group size is 256x256 pixels
- Block size is 8x8 for DCT

### SIMD Public API & Target Feature Boundaries (updated 0.5.0)

`jxl-encoder-simd` exposes a **token-free** public API: all supported root exports take ordinary arrays/slices (runtime-dispatched functions and `*_scalar` reference kernels), with zero `archmage` token re-exports and zero root `*_avx2` / `*_neon` / `*_wasm128` token-taking operations. Callers that establish an enclosing SIMD context inside `jxl-encoder` (`ac_strategy_search.rs`, `reconstruct.rs`) import `archmage` directly.

When a specific benchmark or hot-loop caller genuinely needs a direct feature-qualified entry point without runtime dispatch, expose a narrow token-free `#[archmage::attune(<tier>)]` hook (as in `#[doc(hidden)] pub mod bench_neon` for `benches/kernel_tiers.rs`) rather than leaking token parameters across crate boundaries. Keep `#[attune]` / `#[arcane]` / `#[rite]` token plumbing crate-internal.

### SIMD parity testing (Phase S1-S4, 2026-05-25)

Every kernel in `jxl-encoder-simd` MUST have a scalar-vs-dispatch parity test that
exercises (a) all relevant tail-loop boundary sizes and (b) the f32_edge_battery
input distribution. The canonical pattern lives in
[`jxl-encoder-simd/src/test_helpers.rs`](jxl-encoder-simd/src/test_helpers.rs).

Use the three-line wrapper:
```rust
let ref_out = my_kernel_scalar(&input);
run_dispatch_parity(|perm| {
    let act = my_kernel(&input);
    assert_f32_slice_bit_eq(&ref_out, &act, perm, "context");
});
```

For kernels that cannot be bit-exact (FMA association, reduction-tree order),
use `assert_f32_slice_close_ulps_abs` with a documented tolerance and absolute
floor. Known divergences are tracked at
[`docs/SIMD_PARITY_KNOWN_DIVERGENCES.md`](docs/SIMD_PARITY_KNOWN_DIVERGENCES.md);
any new `#[ignore]` MUST add an entry there.

Motivation: SA-G commit `7d383785` found CfL Newton SIMD diverged from libjxl
on real inputs because existing tests only checked scalar-vs-dispatch on 1-2
fixed cases. The test_helpers module forces coverage of tail-loop boundaries
at every SIMD width (f32x4, f32x8, f32x16) plus edge-value input distributions
(zeros, denormals, alternating sign, large/small magnitudes).

**Archmage annotation rules**:
- `#[arcane]`: Top-level SIMD entry points. Adds `#[target_feature]`.
- `#[rite]`: Inner helpers called from `#[arcane]`. Adds `#[target_feature]` + `#[inline]`.
  Requires a token parameter (macro derives features from token type).
- `#[inline(always)]`: Only for helpers WITHOUT a token parameter (pure scalar code that
  gets inlined into the `#[arcane]` caller). Works because inlining plain code INTO a
  `#[target_feature]` context is fine; the reverse is not.
- **Never call `#[arcane]` from `#[arcane]`** — use `#[rite]` for function-to-function calls
  within SIMD code.

### Enhanced Clustering Cost Model Discovery (Jan 31, 2026)

**Finding:** Enhanced clustering with pair merge refinement produces ~0.5% LARGER
files when using Huffman entropy coding. The fast clustering algorithm (k-means-like
without refinement) is already near-optimal for Huffman.

**Root Cause Analysis:**
1. Fast clustering uses histogram distance = `merged_data_cost - sum(individual_data_costs)`
2. This correctly measures the DATA cost increase from merging
3. For Huffman, header cost savings from merging are minimal (~1-2 bits per merge)
4. The pair merge refinement finds "beneficial" merges based on cost model, but
   the actual file is larger due to:
   - Context map encoding overhead
   - Suboptimal tree sharing across contexts with different distributions

**Cost Model Details:**
- Shannon entropy underestimates Huffman cost by 2-3% (integer code lengths)
- Implemented `compute_huffman_data_cost()` using actual `create_huffman_tree()`
- Header cost for Huffman: simple tree (1-4 symbols) ~4+n*8 bits, complex tree ~40+n*2.5 bits
- ANS header cost: ~5 bits per symbol for frequency table

**ANS:** Enhanced clustering is beneficial with ANS (larger header cost per symbol).
Enabled at effort >= 9 for VarDCT via `enhanced_clustering_vardct`.

### DC Tree Learning (Feb 4, 2026)

WP-based DC tree with AC metadata prefix subtree. Property 1 (stream_id) split at root
with dynamic splitval=num_dc_groups routes DC groups to WP subtree and AC metadata to
its own subtree. Works for any number of DC groups (fixed Apr 2026 — previously hardcoded
splitval=2 caused decode failures for images >2048px wide, imazen/jxl-encoder#3).

**Files**: `dc_tree_learn.rs` (tree building), `context_tree.rs` (bitstream writing)


### Modular parity + lossless status (Feb 2026) — archived

The "Modular Encoder Parity vs libjxl (Feb 6, 2026)" and "Lossless
Compression Status (Feb 16, 2026)" deep-status sections were archived to
[docs/CODE-HISTORY.md](docs/CODE-HISTORY.md) ("Archived from CLAUDE.md
2026-07-19" section).

## API Convergence TODOs

See `~/work/zendiff/API_COMPARISON.md` (local checkout) for full cross-codec comparison.

**Three-layer pattern: EncoderConfig → EncodeJob → Encoder (zencodec traits; older notes say EncodeRequest)**

**Semver:** avoid breaking changes (add instead of change, deprecate instead of delete, feature-gate); unavoidable breaks are queued under `QUEUED BREAKING CHANGES` in CHANGELOG.md and ship together in one approved leading-digit bump. Prefer one obvious way to do things — no duplicate entry points. Minimize API surface for forwards compatibility. Functionality lives on types (Config, Job, Decoder); the only free function is one crate-level onboarding one-shot.

**Builder convention**: `with_` prefix for consuming builder setters, bare-name for getters.

**Licensing**: AGPL v3 / Commercial dual license. Cargo.toml uses `license = "AGPL-3.0-or-later"`. README must include the standard licensing text (see codec-design README).

**Project standards**: `#![forbid(unsafe_code)]` with default features. no_std+alloc (minimum: wasm32). CI with codecov. README with badges and usage examples. As of Rust 1.92, almost everything is in `core::` (including `Error`) — don't assume `std` is needed. Use `wasmtimer` crate for timing on wasm. Fuzz targets required (decode, roundtrip, limits, streaming). Codecs must be safe for malicious input on real-time image proxies — no amplification, bound memory/CPU, periodic DoS/security audits.

- [x] Split `EncoderOptions` into `LossyConfig` / `LosslessConfig` (compile-time invalid state prevention)
- [x] Add `EncodeRequest<'a>` intermediate layer
- [x] One-shot via `request.encode()`/`encode_into()`/`encode_to()`
- [x] Add `PixelLayout` enum (replace method-name-based dispatch)
- [x] Rename `Error` → `EncodeError` (new `api::EncodeError`)
- [x] Change dimensions from `usize` to `u32` (in new API)
- [x] Add `Limits` struct (all fields `Option<u64>`, default None = no limit)
- [x] Add `ImageMetadata` struct for ICC/EXIF/XMP on request (type exists, not wired yet)
- [x] Add `Quality` enum with `Distance(f32)` and `Percent(u32)`
- [x] Add `&dyn Stop` cancellation (from `enough` crate)
- [x] Adopt `with_` prefix convention for all builder setters on Config/Request
- [x] Bare-name getters on both Config types (distance(), effort(), ans(), etc.)
- [x] Fluent encode shortcuts on Config types (encode(), encode_into())
- [x] Remove free functions (encode_lossless_rgb8 etc.) per "avoid free functions"
- [x] `PixelLayout::bytes_per_pixel()` public + const, `is_linear()`, `has_alpha()`
- [x] CLI updated to use new API (LosslessConfig/LossyConfig/PixelLayout)
- [x] Hide old `EncoderOptions` + `Encoder` API (#[doc(hidden)], no root re-exports)
- [x] Add streaming `LossyEncoder`/`LosslessEncoder` with `push_rows()`/`finish()`/`finish_into()`/`finish_to()`
- [x] `encode_to()`/`finish_to()` std-only (gated behind `feature = "std"`)
- [x] Add `At<>` error location tracking (from `whereat` crate)
- [x] Add `EncodeStats` for encode metrics
- [x] Memory estimation on both config types — shipped as `estimate_peak_memory_bytes()` + `estimate_encode()` delegating to `heuristics::estimate_encode` (calibrated 2026-06-14)
- [x] Wire `ImageMetadata` (ICC/EXIF/XMP) through to actual encoder output
  - ICC: embedded in codestream via PredictICC + Huffman entropy, lossy + lossless paths
  - EXIF/XMP: container format boxes (already working)
- [ ] Add probing: `ImageInfo::from_bytes(&[u8])` static probe with `PROBE_BYTES` constant
- [ ] Two-phase decoder: `build()` parses header → `info()` inspects → `decode()` continues without re-parsing
- [x] Support `Rgba8` and `Bgra8` for lossless encode (alpha preserved)
- [x] Support `Bgr8` and `Bgra8` pixel layouts (R↔B swap)
- [x] Lossy+alpha: encode alpha as modular extra channel alongside VarDCT RGB
- [ ] Support `Bgra8` for decode (future — no decoder yet)

## September 8: shared Rust native target calibration

The RD example's `--native-fit` and `--native-eval` modes reuse zensim-target's
`SeedCurve` and injected-backend search, with complete surface scoring and
independent jxl-rs decode. Scalar-only/neutral/active arms separate map cost from
allocation effects. [810-cell record](benchmarks/zensim_native_targeting_2026-09-08.md):
45/80 jointly witnessed targets, three-shot ±1 hits in all arms, but high-score
coverage bias and mixed independent RD mean no product qualification. This mode
is distinct from the older target harness. Its exact example features must be
checked explicitly; `--all-targets --features zensim-loop` alone excludes it.

This increment advances the CI zensim sibling pin to `f99b91eb`. The clean-source
exporter's exact closure passes locked workspace and exact-example Clippy, and
the pinned release binary reproduces every non-timing native experiment field.
The earlier `9f038d4d` binding commit had not advanced that pin; use this updated
closure when reproducing complete candidate serving.

September 8 finite-block continuation: the existing RD example now supports
`--native-interventions` with existing `__pre_quantized,__internal_recon_hook`
features. [Native intervention evidence](benchmarks/zensim_native_interventions_2026-09-08.md):
272 primary probes reproduce exactly; separate 272-probe multi-group coverage,
complete independent judges and libjxl 0.12 checks pass. Map mass/density have
mixed associations with native marginal response. Final quantizer identity
alone does not prove an inert encode because thresholds also depend on the
incoming field. Preserve decoded-pixel controls. This changes neither the
model nor encoder policy and establishes no qualified spatial RD win.


## Native PNG and coarse allocation intervention follow-up (2026-09-08)

The existing private targeting/intervention PNG path now uses zenpng 0.1.4,
with explicit opaque sRGB8 source admission and exact native PNG readback.
The old image/PIL IO path was not native end to end; the new v2 analyzer reads
raw buffers and native hash records, leaving PIL only in historical v1.
All 272 prior transform probes reproduce byte/pixel/q/score/map-exactly.
`--intervention-regions coarse4` groups whole transforms by anchor into 4×4
unions with exact padded-block and source-area coverage. No strategy is disabled.
The coarse / ±20% recipe has expected D direction 244/256 at 256 and 245/256
at 512, with stronger mass/response association but uneven gain-per-byte value.
Region size and amplitude changed together. No held-out RD win or qualification.

[Complete screen](benchmarks/zensim_coarse_interventions_2026-09-08.md): final
816 encodes and 1,632 independent judge values reproduce; 24 exact neutral
cells, 31 analyzer and 11 CLI refusal controls. Workspace and exact-example
Clippy pass locally and against the CI-pinned source closure. Original/final
packets preserve an initially omitted source-sidecar failure. New target
calibration identifies the native PNG era explicitly; old files are refused
across that config boundary. Public APIs and production encoding are unchanged.
Next test an actual coarse policy at matched quality/bytes through the existing
owner; do not repeat the completed mechanism screen or claim these oracle
intervention probes are a product controller.


## Coarse density allocation: actual output screen fails (2026-09-08)

The existing intervention example adds `--intervention-regions coarse-policy`.
Its pure private allocator sees only baseline complete attribution and original
raw q. All local globally rescaled raw fields in [2/3,3/2] are enumerated at exact
rational rounding breakpoints and encoded before map application; that is an
exhaustive declared integer-field comparator, not the separate global-scale /
distance controls or full-codec optimum. Zero-map identity and independent
Python policy/state recomputation pass. There is no new public API or library
encoder change. [Failed screen](benchmarks/zensim_coarse_allocation_2026-09-08.md).

D gains at budget in all eight 256 training cells, but photo 2010/d3 loses
0.021502 Butteraugli and screen 8206/d1 loses 0.143189 SSIM2, failing registered
noninferiority bars. Later same-family 512 engineering coverage adds losses;
it cannot overturn the original failure. No validation/terminal family used.
All 249 primary outputs and 498 judges reproduce exactly; 36 analyzer and 11
CLI refusals, scoped formatting, exact example and CI-pinned workspace/zensim/
example Clippy pass. Total work including reproduction/512 is 764 encodes,
24 maps and 1,528 judges. Do not promote this policy or rerun its finished screen.
Next distinguish model guidance from allocation-rule weaknesses under a new
registration; strengthen ordinary scalar quality control before product claims.


Delivery rebase note: remote JXL advanced to `c0aedb14` during this screen.
Its new high-bit-depth sensitivity tests are preserved byte-for-byte. Its
regenerated lockfile did not match the pinned sibling graph and failed a
locked build; Cargo offline resolution restored the previously validated lock.
The rebased release instrument is byte-identical to the measured binary, so no
scientific result changed. The incoming lock, exact source comparison and
rebase/build/check logs are retained in `REBASE_VERIFICATION.json` and the
artifact packet. No force push or remote-history replacement was used.

## Zensim delivered-pixel decoder repair (2026-09-08, after coarse policy)

The private RD/targeting harness now uses canonical zenjxl-decoder 0.4 U8 with
blue-noise dithering, through a separate dev dependency. The legacy jxl f32
helper remains only in `--decode-probe`. Dithering accounts for nearly all of
the previously measured 2.425-score-unit drift: 8,646,810 samples change by
one code, versus 178 residual one-code differences between undithered decoders.
All 336 historical/canonical hashes reproduce, and all 756 regenerated train
outputs have exact independent pixel hashes and f32-reported D scores.
Calibration CONFIG names this decoder era; older files refuse before encoding.
[Registration and validation](benchmarks/zensim_decode_contract_2026-09-08.md).
This repairs measurement consistency. The failed D model/allocation screen
remains failed; decoder parity is not a spatial or model qualification pass.

## Animation request contract — 2026-09-28

`EncodeRequest::encode_animation` is the shared entry for metadata, limits,
cancellation and color/sample signaling; configuration-only helpers delegate.
Previously lossless animation dropped ICC, lossy integer linear/custom-gamma
input followed the sRGB path, and lossy U16 alpha passed through an 8-bit mask.
The regressions in `tests/animation_contract.rs` failed on those old paths.
The full-range alpha samples now feed a matching-depth modular extra channel.

Generate the 24 native lossless fixtures with `JXL_ANIMATION_ARTIFACTS=<dir>`
and the `lossless_animation_preserves` test. Run
`scripts/check-animation-libjxl.py --djxl <v0.12-djxl> <dir>` for the independent
reference check. It requires libjxl 0.12 and verifies every RGB sample in three
presentations per file against the authored integer formula (17×13 and
511×259; 10/12/16 bits; sRGB/linear/PQ/HLG). The reference is validation-only.
Reference commit a7a9c787341cf703dede03c2009fa460cae5e5df passed all 24 files.

## Known Bugs: full-range gradient intermediate overflow (2026-10-29)

CI coverage at 11c6eb0c reproduced a debug overflow in the modular encoder's
private gradient helper during the existing F32 squeeze round-trip. Float
packing uses full-range i32 values, so an intermediate sum can overflow even
when the clamped answer fits. The existing predictor module already implements
the required wrapping intermediate arithmetic. The private encode helper now
delegates to it. The new boundary control compares all triples of seven
extrema against an i64 clamped oracle. The pre-fix boundary test fails; the
fixed boundary and unchanged native F32 squeeze round-trip pass, including
libjxl acceptance. The expert library suite passes (1717 passed, 29 existing
ignored), and strict workspace/all-target Clippy passes. No pixel assertion
or overflow check is disabled. Evidence: benchmarks/gradient_float_2026-10-29.md.


## Known bugs: Rust 1.100 strict lint maintenance (fixed 2026-11-13)

CI's stable compiler advanced to 1.100 and now flags duplicate attributes,
indexed loops and a needless boolean. The loops now iterate the same bounded
slices in the same order; all existing assertions, expected values, numerical
operations, calibration constants and ignore flags remain unchanged. The flat
ratio is finite (integer counts divided by total.max(1)), so the direct boolean
comparison preserves its behavior. `just ci-lint-check <frozen-manifest>` passes
both complete workspace/all-target feature graphs on Rust 1.100, including
zensim-loop. `just ci-iteration-regressions <frozen-manifest>` passes all 1669
library tests (29 existing ignores), the skewed ANS histogram regression and
three single-symbol ANS tests. This is CI maintenance, not a repair for the
outstanding PQ agreement or quality-ordering findings.


### 2026-11-18: optional ICC Linux x64 oracle provisioning

CI run 44276902750 reached the optional source-to-ICC tests on Linux x64,
but the setup action supplied the original-profile decoder oracle only on
Linux ARM. The sample tests failed explicitly on the missing environment
binding. The setup action now builds and exports that oracle on both Linux
architectures, retaining the checksum-pinned static cjxl/djxl on x64.
The cache key includes the oracle sources on both architectures.


### RESOLVED 2026-11-18: optional ICC quantization controls crossed CMS implementations

The skcms/static CI reference produces native error 0.005721271 where the
frozen LCMS control allowed 0.0057188603. Independent cjpeg coefficient
controls now run through the same pinned v0.12 tools as the tested streams.
The 0.005 floor and 2e-6 allowance remain unchanged; production bytes do not
change. Local LCMS and static reference controls pass. See
[the source-color contract](docs/SOURCE_COLOR_CONVERSION.md#november-18-runtime-matched-optional-icc-quantization-controls).

### Issue 144 CMYK core corrections, November 18

Required Black/CMYK pairing, profile-based integer source conversion, independent
Black precision and profile-independent identity deltas pass the retained source,
native, restored-fault and locked broad/lint checks. The seven approved legacy
fixture migrations preserve their numerical bars. The final region report names
uncovered internal geometry, allocator and CMS-failure guards explicitly.

Lossless CMYK animation and CMYK streaming retain measured unsupported stages;
floating CMY lossless storage and lossy conversion refusal have separate controls.
ReferenceOnly, explicit nonzero Add and further edge animation callers, plus
encoder platform CI, remain open. The isolated CMS pin has a green complete CI
run; registry publication of this encoder repair is not qualified. See
[the CMYK contract](docs/CMYK_SOURCE_CONTRACT.md).

### Issue 144 CMYK auxiliary domains, November 18

ReferenceOnly, nonzero Add and one-axis/vertical/corner CMYK controls pass with
all offered policies, both integer precisions and single/three-pass output.
Explicit Add uses nonlinear-sRGB native layers and primary U16 sRGB output;
Black replacement is independently exact. Hidden native references are modeled
from separately decoded regular frames, while the primary renders the actual
hidden-reference stream. The primary default F32 output has a measured blend
domain discrepancy (linear red 0.0585693233 versus normative 0.1157572791);
see [the decoder finding](docs/DECODER_FINDINGS.md). This limits the decoder
oracle, not the stored CMYK source/Black tests. Native CI remains a separate
verdict. [Coverage and limits](docs/CMYK_SOURCE_CONTRACT.md).

### RESOLVED November 18: JPEG prefix-only APP1 and parsed metadata admission

Prefix-only EXIF/XMP records stay opaque and cannot consume the first genuine
metadata slot. Shared pre-color and direct JBRD validation rejects mismatched
APP arrays, invalid classified prefixes and duplicate external EXIF/XMP
references (Part 2 clause 9.12). The before model panics on missing array
entries and loses exact duplicate-EXIF reconstruction. Ordinary repeated raw
metadata remains supported. Raw contents are not fully TIFF/XML-validated.

Fresh classifier/tracking/validator regions are 19/19, 16/16 and 38/38;
both new call sites are 3/3. Full rendering/exact reconstruction, restored
runtime faults, minimal/optional callers, unchanged locks, broad library and
strict workspace lint pass. These are selected affected-path controls, not
full JPEG validation. [Evidence and limits](docs/JPEG_RECONSTRUCTION_CONTRACT.md).

### RESOLVED November 18: grayscale JPEG SOF sampling preservation

The shared JPEG writer now retains absolute grayscale sampling factors. Before
streams reconstruct 0x11 instead of the input 0x22/0x21/0x12; pixels remain
valid. Raw, cancellable, parsed, bare, recompression, embedded gain-map and
CLI callers now pass independent fields plus complete rendering/reconstruction
controls. Selected helper/call coverage is 25/25 and 4/4 regions, with exact
body checks against retained instrumentation; this is not whole-JPEG coverage.
Library, unchanged locks, minimal JPEG and strict focused lint pass. Existing
expectations/ignores remain unchanged. [Evidence and limits](docs/JPEG_RECONSTRUCTION_CONTRACT.md).


### RESOLVED November 18: JPEG APP0 color interpretation and RGB sampling

Unrelated APP0 payloads no longer override Adobe or explicit RGB identifiers.
The independent libjpeg-turbo source control preserves every selected RGB8
sample; the original classifier and pinned v0.12 change displayed pixels.
Valid JFIF/Adobe precedence and identifier fallback retain their controls.
Non-unit RGB sampling now returns a typed error rather than losing factors;
pinned v0.12 returns an encoder error on the selected portable sources too.

Expanded native controls also exposed an independent Rust JPEG reconstruction
mapping error. The paired decoder pin e5cbff73 uses the frame YCbCr flag rather
than JBRD identifier shortcuts. API/bare/default/recompression/gain-map/CLI
routes, all offered policy bindings, complete primary/native samples and exact
contracted JPEG bytes pass. Selected classifier/admission regions are 36/37
and 8/8; the remaining defensive array-bound path is excluded by earlier
metadata validation. Normal broad/minimal/optional/lint checks pass with all
existing expectations unchanged. Remote CI is separate.
[Evidence, portable-source correction and limits](docs/JPEG_COLOR_SIGNAL_CONTRACT.md).


### RESOLVED issue 144 E4: selected wide reference properties

An actual emitted node-1/property-18 threshold distinguishes narrow subtraction
before absolute value from wide subtraction/absolute followed by final property
narrowing. The original finite-f32 stream passes crates.io jxl 0.8's shared
arithmetic but fails unmodified v0.12. All three encoder gather/emission sites
now use the wide operation already present in the pinned jxl-rs-derived decoder.
Exact source-word recovery is required in that decoder and native v0.12.
The affected caller inventory, selected tree witness, region gaps and retained
before/mutation controls are in docs/CONDITIONAL_MODULAR_CONTRACT.md. No gate,
public API, existing byte expectation or scientific bound changes.

### RESOLVED issue 144 E6: selected delta-palette predictor declaration

A recorded winning implicit delta at (2,1) distinguishes Gradient 132 from
Select 136. The old declaration 4 produces different quantized pixels in both
decoders. Changing only the declaration to 5 changes one bit, preserving the
indices and quantized result, and makes every decoded target sample exact.
The writer now declares its existing Gradient quantizer accurately. Unmodified
v0.12 selects Average4 for its own candidate; full native palette quantization
parity is not claimed.

Selected policy/entropy/legacy/request/stride/writer/streaming/animation and
actual CLI spellings pass complete primary/native target checks. Integer
RGB/RGBA 8/16 controls preserve exact alpha. A nonempty patch dictionary exercises
the single-group patched writer; multi-group patched frames are observed to
bypass this optional palette and reproduce the original lossless samples.
Exact changed-declaration regions 4/4 cover both Gradient and Zero. Unrelated
allocator/serializer exits remain outside the selected region evidence.
Existing byte expectations and ignores are unchanged. Full source, fault,
mode/caller and feature evidence is in CONDITIONAL_MODULAR_CONTRACT.md.

### RESOLVED issue 144 gain-map append API, November 18

Duplicate direct/compressed maps and malformed box boundaries now have a
verified Result-returning helper, with unchanged first-append pixels and
input bytes. The owner approved this breaking low-level signature through a
PR assigned to lilith; the typed helper retains its signature. Raw/typed
regions are 29/29 and 9/9; existing parser regions 53/57 retain three impossible
array-conversion error continuations and one 32-bit-only overflow refusal.
Restored runtime faults, locked library/compatibility/byte checks, doctests,
strict workspace lint and default-disabled append checks pass. The approved
signature is merged through PR145 at699ad7cd. Current-main integration passes
with exact overlay restoration (rc0/182s, peak RSS1.08GiB/min18922MiB).
[Contract](docs/GAIN_MAP_APPEND_CONTRACT.md).


### RESOLVED issue 144 internal 2× decoder reconstruction model

The diagnostic round trip now uses reflected decoder support, while iterative
encoder search retains v0.12 clamped support and its unchanged frozen scalar
arithmetic. Actual signed/positive decoded planes cover one-pixel axes, odd/even
outputs and nonconstant interiors/borders. Packed and padded visible model
words agree exactly and NaN-filled padding is unchanged. Restoring clamped
model support makes the runtime regression fail. Existing byte locks, library,
minimal/no-std builds and strict lint pass. This changes a reconstruction model,
not an encoding strategy or a measured quality/performance policy. Historical
floor-study numbers need remeasurement before comparison with this model.
[Actual planes, regions and gaps](docs/CONDITIONAL_MODULAR_CONTRACT.md).


### Issue 144 TC17: relative descriptor and explicit intensity normalization

`ColorEncoding::from_cicp(_,17,0,true)` preserves the relative DCI mapping
of native v0.12. The descriptor does not rescale pixels or set absolute nits.
The actual strict code 63375/48-nit control renders native relative 0.9165498;
code 65535 gives 1. Requesting 52.37 separately serializes 52.34375, which the
physical-light control accounts for explicitly. Selected default/minimal
qualification is recorded in [TC17_NORMALIZATION.md](docs/TC17_NORMALIZATION.md).
No transfer implementation, API signature or established expectation changes.


### Issue 144 H4 and H9/H10 final scope audit

H4's numeric/gamma/imaginary-primary corrections and H9/H10's metadata/model
requirements are on main. The owning documents now distinguish retained before
stages from completed caller qualification. Exact unexecuted regions remain
listed: unreachable derived-matrix alternatives, fallible writes/allocations
and separate decoder output limitations are not represented as covered.
Complete encoder CI44427177805 is green at `fa4da9fb`; selected CMYK physical
controls and the progressive-CMYK follow-up retain their own scopes. The latter
continues under V1. See docs/COLOR_METADATA_CONTRACT.md,
docs/EXTRA_METADATA_CONTRACT.md and docs/CMYK_SOURCE_CONTRACT.md.

### RESOLVED 2026-11-19: still/streaming auxiliary frame levels

Selected payloads now carry their actual emitted-sequence level requirement
through private VarDCT results and lossless still/streaming writer finalization.
All 17 offered large upsampled/reference, lossless-patch and LF bindings complete
with full primary/native rendering on their retained source. Current source
binding distinguishes the newer accepted LF/upsampling precondition; current
small/prepared, library, unchanged lock/drift, focused lint, no-default and
format gates pass. [Exact evidence and limits](docs/FRAME_LEVEL_CONTRACT.md).
The separately approved optional CLI request/controller repair remains open;
no new public API is included in this change.


### 2026-11-19: isolated decoder source pins and controller integration

The current 0.8 primary oracle selects the Imazen released-0.8 fork at
`3d48825c`; the native decoder sibling selects `74eba39b`. HLG near-unity and
global grayscale squeeze repairs retain separate native component and exact
stream evidence. The optional controller uses the current 0.4 decoder alias
and permits Level 10 format precision; request resource caps remain separate.
Released 0.3 compatibility tests remain pinned independently. Integration
qualification is recorded in [RATE_CONTROL_CONTRACT.md](docs/RATE_CONTROL_CONTRACT.md);
the approved public request/CLI change remains a separate PR requirement.


### 2026-11-19: configured pixel-output container policy

The stored container selection was not consumed by pixel finalizers. Shared
request/streaming/animation finalization now honors Always and Never, including
Level10 refusal and preserved embedded ICC. Default Auto bytes and existing
locks remain unchanged. The final minimal caller matrix and default library/
locks/lint pass; destination-wrapper/region checks and the approved controller
CLI integration remain separately in progress. Native CLI container0 is
automatic; our documented Never is deliberately stricter.
[Evidence and current limits](docs/FRAME_LEVEL_CONTRACT.md).


### 2026-11-19: request controller and early CLI branches

The approved default-off request setter preserves ordinary ingestion and output
finalization. The CLI uses that adapter instead of the former RGB-only bypass.
Actual before probes retain APNG, automatic JPEG transcode, JPEG coarsening and
lossless selection silently accepting the controller flag; each now refuses
its unsupported combination before writing the destination. The feature-disabled
fallback remains separate. Source/layout/precision/metadata/native/primary and
restored-fault controls pass. The full existing CLI continuation and trusted-limit
large-area runtime retain separate verdicts and must not be inferred from those
selected passes. Current evidence and remaining exception regions live in
[the controller contract](docs/RATE_CONTROL_CONTRACT.md). This API goes through
its assigned review PR; no release is authorized by this change.

## Known Bugs: native pixel 0.6 contract alignment (resolved 2026-12-06)

[RESOLVED] The native converter's former `<0.6` bound made its reexported
Orientation incompatible with a pixel 0.6 caller. Its extracted checked
ISO gain-map metadata also belonged to the old pixel cohort when consumed by
an aligned serializer. Native conversion now admits `>=0.6,<0.7` and uses the
paired zenmeta 0.1 metadata contract. Existing framework 0.3/0.2 and pixel
0.5/0.3 development controls remain separate; no enum cast, float metadata
bridge, channel-arity change or numerical encoder/RDO edit is required.
The existing native orientation and gain-map color contract targets remain
the qualification gates, including their exact stored/displayed samples,
ISO fractions/headroom/color checks and independent libjxl readers. The
consolidated test harnesses run these existing orientation and gain-map
fixtures with libjxl 0.13.
Root research/dev dependencies use the exact source revisions already listed
by CI, through git rather than adjacent mutable checkouts. Feature definitions
and historical oracle pins are unchanged.

The two consolidated modules pass all 19 selected tests on the 0.5.0
publication base. Strict Clippy passes the library and both harnesses.
At `a2052e1e`, the color harness failed strict Clippy because it loaded
`decoded_frames.rs` directly and through `decoded_extras.rs`. The bundled test
roots now import the helper from `decoded_extras`. The default-disabled CMYK
root only uses `decoded_extras`, so its redundant module is removed.
