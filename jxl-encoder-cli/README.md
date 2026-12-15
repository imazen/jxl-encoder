# cjxl-rs

[![MSRV](https://img.shields.io/badge/MSRV-1.93-52525b.svg)](https://github.com/imazen/jxl-encoder/blob/main/Cargo.toml)

Command-line JPEG XL encoder wrapping
[jxl-encoder](https://crates.io/crates/jxl-encoder). Pure Rust,
`#![forbid(unsafe_code)]`.

## Install

The crates.io package remains on `0.2.0` while the CLI migrates its PNG reader
to `zenpng`; install the current release from git:

```bash
cargo install --git https://github.com/imazen/jxl-encoder jxl-encoder-cli
```

## Usage

```bash
cjxl-rs input.png output.jxl -d 1.0       # lossy (visually lossless)
cjxl-rs input.png output.jxl -q 90        # quality 0-100 (fallback when -d is omitted)
cjxl-rs input.png output.jxl --lossless   # lossless modular (same as -d 0)
cjxl-rs --help                            # full flag reference
```

Reads PNG, APNG, and PNM/PAM/PFM input and overwrites existing outputs without
prompting.

### Faster lossless decoding for photographs

```bash
cjxl-rs photo.png photo.jxl --lossless -e 7 --faster-decoding 1 -g 0
```

Tier 1 keeps patch selection available while cutting decode cost (`-g 0` for
128 px groups, `-g 1` for 256 px groups; see
[faster-decode measurements](../benchmarks/faster_decode_imazen26_lossless_2026-11-22.md)).

### Optional rate controller (`rate-control` feature)

Build with `--features rate-control` to enable `--rate-control` and
`--rc-iterations N` (default 3) for single-frame lossy Full444 encoding; see the
[controller contract](../docs/RATE_CONTROL_CONTRACT.md).

## License

Dual-licensed:
[AGPL-3.0-only](https://github.com/imazen/jxl-encoder/blob/main/LICENSE-AGPL3)
or
[commercial](https://github.com/imazen/jxl-encoder/blob/main/LICENSE-COMMERCIAL)
(permissive commercial licenses from $1+ for startups at
[imazen.io/pricing](https://www.imazen.io/pricing)). Upstream code from
[libjxl/libjxl](https://github.com/libjxl/libjxl) is BSD-3-Clause.
