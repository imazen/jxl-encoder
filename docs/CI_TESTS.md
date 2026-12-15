# CI test builds and harnesses

CI runs on explicit dispatch, reusable workflow calls, version tags, or the
`run-ci` label. The comment-trigger workflow is unchanged. Native coverage keeps
Linux x64/ARM64, Windows x64/ARM64, macOS ARM64, i686 through `cross`, and WASM.

Native runtime tests use a shared release feature closure, defined by
`CI_FEATURES` in `ci.yml`. `CI_WORKSPACE_FEATURES` adds the CLI's corresponding
feature switches without changing the encoder closure. In particular,
`tuning-override` is explicit because the tuning runner already enables it;
omitting it from package-only commands would rebuild the encoder. GPU backends,
alternative CMS implementations, and global reconstruction hooks remain opt-in.

Minimal configurations are checked rather than replaying full production
matrices. The three standalone disabled-feature contracts still execute:
`cmyk_default_disabled_contract`, `optional_icc_minimal_contract`, and
`rate_control_feature_contract`. The optional-ICC lane also runs the small CMS
unit tests. Nineteen `cargo test` invocations use release builds. One strict
x64 Clippy-job debug invocation preserves the library's two
`cfg(debug_assertions)` misuse guards. The coverage job also retains its
instrumented debug run; no converted integration invocation needs debug
assertions.

## Integration targets

The encoder registers 21 integration targets instead of 75. `autotests = false`
makes the existing top-level source files module inputs, preserving the paths
used by fixtures, mutation tools, and retained evidence. Fifty-eight former
targets are grouped into `contracts`, `alpha_contracts`, `geometry_contracts`,
and `color_contracts`; `it` retains its existing modules. For example:

```sh
cargo test --locked --release -p jxl-encoder --features __expert \
  --test geometry_contracts -- frame_header_contract::
```

The remaining isolated targets cover environment overrides, fixed-point/global
reconstruction switches, six single-install tuning processes, the fuzz harness,
Zensim environment hooks with their required features, and disabled-feature
contracts. Test bodies, assertions, thresholds, and ignore attributes are
unchanged by consolidation. Imports share stateless decoder/policy helpers once
per harness, avoiding duplicate modules under Clippy. Minimal Clippy also gates
read-only diagnostic counters on `std`, alongside their consumers.

`scripts/ci-test-harnesses.json` maps former target names to harnesses.
`run_selected_test_evidence.py` resolves these names before choosing the
instrumented crate, selects matching tests within the original module, and
retains the original source. Mutation command adapters recognize historical
exports that still have standalone targets.
Recipes with direct Cargo commands name the actual harness targets.

Run `python3 scripts/check_ci_test_targets.py` to check every workflow/recipe
`--test` against Cargo metadata and detect unregistered top-level test sources.
The format job runs this guard too. New tests must be added to a harness or
explicitly registered with a documented process-isolation requirement.

## Expert shards and parallelism

Four Ubuntu shards partition the expensive workloads:

| Shard | Work |
| --- | --- |
| core | Library, complete `it`, explicit modular observers, lossless oracle example |
| alpha | Alpha precision, large multipliers, progressive bands, animation alpha |
| geometry | Squeeze layouts/counts/groups, animation geometry, frame headers |
| color | Profiles/CMYK/JPEG, prepared LF/patch dictionaries, CLI and macro tests |

Placement uses per-target execution summaries from reference run 47163962681.
Its accumulated serial work assigned to these groups is respectively 722.65,
693.12, 1043.89, and 856.28 seconds. These are scheduling weights from the old
commands, including repeated feature runs, **not predictions of new wall time**.
The corpus-dependent geometry/color shards provision required inputs before
testing. Large resource and quality probes retain their explicit nightly gates.

Normal tests run with four libtest workers and two Rayon workers. Their artifact
directories use atomic `run-N` allocation or distinct filenames. The explicit
modular observers run one exact test per process, with at most two processes
active at once. The captures and overrides are process-global. Zensim binding
tests stay serial because they mutate process environment. The other isolated environment tests already share an in-binary
mutex. Progressive-alpha header validation finds the unique complete nine-cell
run instead of depending on which parallel test allocated `run-0`.

The core contracts job builds its three main test binaries together with the
release profile. Older checkouts without the observer runner use serial
libtest. The debug assertion checks use an unoptimized test profile. The hash locks
and progressive DC tests render their jxl-oxide oracle on the calling thread.
The decoder has stalled waiting for a frame on the shared two-worker Rayon pool.

The libjxl cache contains tools and both native decoder oracles. Its exact key
includes version, runner OS/architecture, the setup action hash, and CMake/oracle
source hashes. Cache hits bypass checkout/download/native compilation; version
and executable checks still run after restoration.
