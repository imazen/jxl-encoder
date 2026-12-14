// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Test helpers to prevent false positives and verify what tests actually do.
//!
//! Path helper functions (`corpus_dir`, `djxl_path`, `cjxl_path`, `jxl_cli_path`,
//! `output_dir`, `output_dir_for`) are always available and read environment variables
//! with sensible defaults.
//!
//! Decode/roundtrip helpers require test dependencies and are only available
//! under `#[cfg(test)]`.
//!
//! IMPORTANT: Use jxl-rs as the PRIMARY decoder for all roundtrip tests.
//! jxl-oxide is only a secondary/fallback decoder.

/// Returns the path to the codec corpus directory, if available.
///
/// Uses `CODEC_CORPUS_DIR` env var, falling back to `/home/lilith/work/codec-corpus`.
/// Returns `None` if the directory does not exist (e.g., in CI).
pub fn try_corpus_dir() -> Option<std::path::PathBuf> {
    let dir = std::path::PathBuf::from(
        std::env::var("CODEC_CORPUS_DIR")
            .unwrap_or_else(|_| "/home/lilith/work/codec-corpus".into()),
    );
    dir.is_dir().then_some(dir)
}

/// Returns the path to the codec corpus directory.
///
/// Uses `CODEC_CORPUS_DIR` env var, falling back to `/home/lilith/work/codec-corpus`.
/// Panics if the directory does not exist.
pub fn corpus_dir() -> std::path::PathBuf {
    try_corpus_dir().unwrap_or_else(|| {
        panic!(
            "Codec corpus not found. Set CODEC_CORPUS_DIR env var or install codec-corpus crate."
        )
    })
}

/// Require the codec corpus directory; panic loudly if it isn't available.
///
/// Use at the top of any test that requires external corpus files. The
/// caller is expected to gate the *test itself* with
/// `#[cfg_attr(not(feature = "corpus-tests"), ignore = "...")]` (or the
/// equivalent at the harness level) so the skip decision is visible as a
/// `#[ignore]` attribute rather than a silent in-body return.
///
/// CLAUDE.md "NO GRACEFUL SKIPS IN TESTS": this macro intentionally does
/// NOT swallow missing-corpus into an `eprintln!("SKIPPED ..."); return;`.
/// If a corpus-using test runs (i.e. the `corpus-tests` feature is on)
/// and the corpus path can't be found, that's a CI configuration bug —
/// the test panics so the failure is loud.
#[doc(hidden)] // #76: instrumentation macro, not part of the supported API
#[macro_export]
macro_rules! skip_without_corpus {
    () => {
        // Resolves to the corpus dir or panics with a clear actionable
        // message. Kept under the same name for callsite churn-free
        // migration; consider renaming to `require_corpus!` in a follow-up.
        let _ = $crate::test_helpers::corpus_dir();
    };
}

/// Skip the current test if the given external binary is not available.
#[doc(hidden)] // #76: instrumentation macro, not part of the supported API
#[macro_export]
macro_rules! skip_without_binary {
    ($path:expr) => {
        if !std::path::Path::new(&$path).exists() {
            eprintln!("SKIPPED: {} not available", $path);
            return;
        }
    };
}

/// First candidate that actually RUNS (`--version` exits 0), cached per tool.
/// A binary can exist yet be dead — the 2026-08-26 failure class was the
/// historical libjxl build whose OpenEXR 2.5 shared libs left the system, so
/// existence checks pass while every invocation fails. Probing once per test
/// process makes the helper immune to any single build tree rotting.
/// Released libjxl version used by the current reference tests.
pub const REQUIRED_LIBJXL_VERSION: &str = "v0.13.0";

fn reference_version_matches(banner: &str) -> bool {
    banner.split_ascii_whitespace().nth(1) == Some(REQUIRED_LIBJXL_VERSION)
}

/// Require a caller-supplied native oracle linked to the same release as djxl.
#[cfg(all(
    test,
    any(all(feature = "__expert", feature = "std"), feature = "rate-control")
))]
pub(crate) fn native_libjxl_oracle(
    env_key: &str,
    kind: &str,
) -> (std::path::PathBuf, std::process::Output) {
    let path = std::path::PathBuf::from(
        std::env::var_os(env_key)
            .unwrap_or_else(|| panic!("set {env_key} to the pinned {kind} oracle")),
    );
    let version = REQUIRED_LIBJXL_VERSION[1..]
        .split('.')
        .fold(0_u32, |id, field| id * 1000 + field.parse::<u32>().unwrap());
    let output = std::process::Command::new(&path)
        .arg("--version")
        .output()
        .unwrap_or_else(|error| panic!("{env_key}={}: {error}", path.display()));
    let banner = std::str::from_utf8(&output.stdout).unwrap().trim();
    assert_eq!(
        banner,
        format!("libjxl {kind} oracle {version}"),
        "{env_key}={}",
        path.display()
    );
    assert!(
        output.status.success(),
        "{env_key}={}: {}",
        path.display(),
        output.status
    );
    (path, output)
}

/// Reports the `--version` line of a libjxl tool, or `None` if it will not run.
#[cfg(test)]
fn libjxl_tool_version(path: &str) -> Option<String> {
    libjxl_tool_probe(path).ok()
}

fn libjxl_tool_probe(path: &str) -> core::result::Result<String, String> {
    let out = std::process::Command::new(path)
        .arg("--version")
        .output()
        .map_err(|error| format!("spawn failed: {error}"))?;
    if !out.status.success() {
        return Err(format!(
            "version probe exited with {}; stdout={:?}; stderr={:?}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next().unwrap_or_default().trim().to_string();
    if line.is_empty() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Ok(err.lines().next().unwrap_or_default().trim().to_string());
    }
    Ok(line)
}

/// Resolve a libjxl tool, accepting ONLY [`REQUIRED_LIBJXL_VERSION`].
///
/// An explicit env override still wins, but is version-checked like any other
/// candidate: a wrong-version reference is worse than no reference, because it
/// produces a plausible number instead of an error. Panics with the versions it
/// actually found and how to build a correct one.
fn first_running(env_key: &str, candidates: &[&str]) -> String {
    let mut seen: Vec<String> = Vec::new();
    let mut check = |c: &str| -> Option<String> {
        match libjxl_tool_probe(c) {
            Ok(v) if reference_version_matches(&v) => Some(c.to_string()),
            Ok(v) => {
                seen.push(alloc::format!("{c}: {v}"));
                None
            }
            Err(error) => {
                seen.push(alloc::format!("{c}: {error}"));
                None
            }
        }
    };
    if let Ok(p) = std::env::var(env_key) {
        if let Some(found) = check(&p) {
            return found;
        }
        panic!(
            "{env_key}={p} is not libjxl {REQUIRED_LIBJXL_VERSION}.\n  {}\n\
             This encoder is validated against libjxl {REQUIRED_LIBJXL_VERSION} ONLY; a \
             different version measures the wrong thing (issue #102).",
            seen.join("\n  ")
        );
    }
    for c in candidates {
        if let Some(found) = check(c) {
            return found;
        }
    }
    panic!(
        "no libjxl {REQUIRED_LIBJXL_VERSION} binary found. Tried:\n  {}\n\
         On macOS this repo already ships one at .ci-libjxl/tools/ (gitignored) \
         and the justfile passes it via CJXL_PATH/DJXL_PATH — run through \
         `just` instead of cargo directly, or set {env_key} to it.\n  \
         Use the {REQUIRED_LIBJXL_VERSION} release archive or build cjxl/djxl from the release tag.\n  \
         then set {env_key} to it.",
        seen.join("\n  ")
    );
}

#[cfg(test)]
mod libjxl_version_guard_tests {
    use super::*;

    #[test]
    fn failed_version_probes_retain_actionable_diagnostics() {
        let missing = std::env::current_exe().unwrap().join("not-a-directory");
        let error = libjxl_tool_probe(missing.to_str().unwrap()).unwrap_err();
        assert!(error.starts_with("spawn failed:"), "{error}");
        let test_binary = std::env::current_exe().unwrap();
        let error = libjxl_tool_probe(test_binary.to_str().unwrap()).unwrap_err();
        assert!(error.contains("version probe exited with"), "{error}");
        assert!(
            error.contains("stdout=") && error.contains("stderr="),
            "{error}"
        );
    }

    /// A wrong-version reference binary must be REFUSED, not silently used.
    ///
    /// This is the guard for issue #102: the packaged `/usr/bin/cjxl` is
    /// v0.11.x, the old resolver took "the first candidate that runs", and a
    /// broken in-tree build made it fall through to that one. The result was a
    /// plausible-looking differential that measured a version difference and
    /// was read as a defect in our port.
    #[test]
    fn wrong_version_binary_is_refused() {
        for sys in ["/usr/bin/cjxl", "/usr/bin/djxl"] {
            let Some(v) = libjxl_tool_version(sys) else {
                continue; // not installed on this machine; nothing to guard against
            };
            assert!(
                !reference_version_matches(&v),
                "{sys} reports {v}, which IS the required version — this test \
                 assumes the packaged binary is the wrong one; re-point it"
            );
            let r = std::panic::catch_unwind(|| first_running("__JXL_NO_SUCH_ENV__", &[sys]));
            assert!(
                r.is_err(),
                "{sys} reports {v} but the resolver accepted it; a wrong-version \
                 reference must panic, not be used"
            );
        }
    }

    /// Whatever the resolver DOES return must be the required version.
    #[test]
    fn resolved_tools_are_the_required_version() {
        for (name, path) in [("cjxl", cjxl_path()), ("djxl", djxl_path())] {
            let v = libjxl_tool_version(&path)
                .unwrap_or_else(|| panic!("{name} resolved to {path}, which does not run"));
            assert!(
                reference_version_matches(&v),
                "{name} resolved to {path} reporting {v}, not {REQUIRED_LIBJXL_VERSION}"
            );
        }
    }
}

/// Returns the path to the djxl binary.
///
/// Uses `DJXL_PATH` env var, else the first candidate build that runs.
pub fn djxl_path() -> String {
    static P: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        first_running(
            "DJXL_PATH",
            &[
                // v0.13 out-of-tree build (see the panic message in
                // `first_running` for how to produce it) FIRST; the in-tree
                // build second. `/usr/bin` is deliberately absent: the
                // packaged binary is v0.11.x and must never be selected.
                "/home/lilith/tmp/libjxl-v013-build/tools/djxl",
                "/home/lilith/work/jxl-efforts/libjxl/build/tools/djxl",
                "/home/lilith/work/libjxl-build/tools/djxl",
            ],
        )
    })
    .clone()
}

/// Returns the path to the cjxl binary.
///
/// Uses `CJXL_PATH` env var, else the first candidate build that runs.
pub fn cjxl_path() -> String {
    static P: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        first_running(
            "CJXL_PATH",
            &[
                // v0.13 out-of-tree build first; in-tree build second.
                // `/usr/bin` is deliberately absent: the packaged binary is
                // v0.11.x and must never be selected (issue #102).
                "/home/lilith/tmp/libjxl-v013-build/tools/cjxl",
                "/home/lilith/work/jxl-efforts/libjxl/build/tools/cjxl",
                "/home/lilith/work/libjxl-build/tools/cjxl",
            ],
        )
    })
    .clone()
}

/// Returns the path to the jxl_cli binary (jxl-rs decoder).
///
/// Uses `JXL_CLI_PATH` env var, falling back to the jxl-rs build directory.
pub fn jxl_cli_path() -> String {
    std::env::var("JXL_CLI_PATH")
        .unwrap_or_else(|_| "/home/lilith/work/jxl-rs/target/release/jxl_cli".into())
}

/// Returns a test output directory, creating it if needed.
///
/// Uses `JXL_ENCODER_OUTPUT_DIR` env var as the base, falling back to
/// `/mnt/v/output/jxl-encoder-rs`. Appends the given subdir and creates
/// the full path.
///
/// Falls back to `$TMPDIR/jxl-encoder-rs/{subdir}` when the preferred
/// path is unavailable (CI, Docker, other machines).
pub fn output_dir(subdir: &str) -> std::path::PathBuf {
    let base = std::path::PathBuf::from(
        std::env::var("JXL_ENCODER_OUTPUT_DIR")
            .unwrap_or_else(|_| "/mnt/v/output/jxl-encoder-rs".into()),
    );
    let dir = base.join(subdir);
    if std::fs::create_dir_all(&dir).is_ok() {
        return dir;
    }
    let fallback = std::env::temp_dir().join(format!("jxl-encoder-rs/{subdir}"));
    let _ = std::fs::create_dir_all(&fallback);
    fallback
}

/// Returns an output directory for non-standard project subdirs.
///
/// Like `output_dir`, but uses the parent of `JXL_ENCODER_OUTPUT_DIR`
/// (or `/mnt/v/output`) as the base, then appends the given project/subdir.
/// Use for output paths like `/mnt/v/output/jpeg-reencoding/...` or
/// `/mnt/v/output/jxl-encoder/...`.
///
/// **WARNING** — `subdir` must be a *directory* component, not a file
/// basename. Calling this with a basename like `"test.jpg"` will create
/// the path as a *directory*, which is almost never what callers want.
/// Use [`output_file_for`] when you need an output **file** path.
pub fn output_dir_for(project: &str, subdir: &str) -> std::path::PathBuf {
    let base = match std::env::var("JXL_ENCODER_OUTPUT_DIR") {
        Ok(dir) => {
            // Go up one level from jxl-encoder-rs to the shared output root
            let p = std::path::PathBuf::from(dir);
            p.parent().unwrap_or(&p).to_path_buf()
        }
        Err(_) => std::path::PathBuf::from("/mnt/v/output"),
    };
    let dir = base.join(project).join(subdir);
    if std::fs::create_dir_all(&dir).is_ok() {
        return dir;
    }
    let fallback = std::env::temp_dir().join(format!("{project}/{subdir}"));
    let _ = std::fs::create_dir_all(&fallback);
    fallback
}

/// Returns an output **file path** under a project directory.
///
/// Resolves the project directory the same way as
/// [`output_dir_for`]`(project, "")` — i.e. `<base>/<project>/` where
/// `<base>` is the parent of `$JXL_ENCODER_OUTPUT_DIR` or
/// `/mnt/v/output`. Creates the project directory if it doesn't exist,
/// then joins `filename` onto it. Does NOT create the file.
///
/// This is the right helper for *test fixture file paths* — e.g.
/// `output_file_for("jpeg-reencoding", "test64_444.jpg")` returns
/// `<base>/jpeg-reencoding/test64_444.jpg`. Contrast with the (often
/// misused) [`output_dir_for`] which always treats its second arg as a
/// **directory** name.
///
/// Falls back to `$TMPDIR/<project>/<filename>` when the preferred
/// project directory cannot be created (CI, sandboxed environments,
/// other machines without `/mnt/v/`).
pub fn output_file_for(project: &str, filename: &str) -> std::path::PathBuf {
    output_dir_for(project, "").join(filename)
}

// --- Everything below requires test (dev) dependencies ---

#[cfg(test)]
use crate::error::Result;

/// Encoding mode in JXL
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodingMode {
    VarDct,  // encoding=0 (lossy)
    Modular, // encoding=1 (lossless)
}

/// Decoded image result from jxl-rs
#[cfg(test)]
pub struct DecodedImage {
    /// Width in pixels
    pub width: usize,
    /// Height in pixels
    pub height: usize,
    /// Number of color channels (3 for RGB, 4 for RGBA)
    pub channels: usize,
    /// Pixel data as interleaved f32 values [R, G, B, ...] row by row
    pub pixels: Vec<f32>,
}

#[cfg(test)]
impl DecodedImage {
    /// Get pixel value at (x, y) for channel c
    pub fn get(&self, x: usize, y: usize, c: usize) -> f32 {
        let idx = (y * self.width + x) * self.channels + c;
        self.pixels[idx]
    }

    /// Get RGB pixel as (r, g, b) scaled to 0-255
    pub fn get_rgb_u8(&self, x: usize, y: usize) -> (u8, u8, u8) {
        let r = (self.get(x, y, 0) * 255.0).clamp(0.0, 255.0) as u8;
        let g = (self.get(x, y, 1) * 255.0).clamp(0.0, 255.0) as u8;
        let b = (self.get(x, y, 2) * 255.0).clamp(0.0, 255.0) as u8;
        (r, g, b)
    }
}

/// Decode JXL data using jxl-rs (PRIMARY decoder for single-group images).
///
/// WARNING: jxl-rs has a multi-group VarDCT decoder bug (same as jxl-oxide).
/// For images >256x256, use decode_with_djxl() instead.
///
/// Returns decoded image with f32 pixel values.
#[cfg(test)]
pub fn decode_with_jxl_rs(data: &[u8]) -> Result<DecodedImage> {
    use jxl::api::states::Initialized;
    use jxl::api::{
        JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer, JxlPixelFormat,
        ProcessingResult,
    };
    use jxl::image::{Image, Rect};

    let options = JxlDecoderOptions::default();
    let mut decoder: JxlDecoder<Initialized> = JxlDecoder::new(options);
    let mut input = data;

    // Process until we have image info
    let mut decoder = loop {
        match decoder
            .process(&mut input)
            .map_err(|e| crate::error::Error::InvalidInput(format!("jxl-rs init error: {:?}", e)))?
        {
            ProcessingResult::Complete { result } => break result,
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                if input.is_empty() {
                    return Err(crate::error::Error::InvalidInput(
                        "jxl-rs: unexpected end of input during header parsing".to_string(),
                    ));
                }
                decoder = fallback;
            }
        }
    };

    // Get basic info
    let basic_info = decoder.basic_info().clone();
    let (width, height) = basic_info.size;

    // Request f32 format for color + extra channels
    let default_format = decoder.current_pixel_format();
    let num_channels = default_format.color_type.samples_per_pixel();
    let num_extra = default_format.extra_channel_format.len();

    let requested_format = JxlPixelFormat {
        color_type: default_format.color_type,
        color_data_format: Some(JxlDataFormat::f32()),
        extra_channel_format: default_format
            .extra_channel_format
            .iter()
            .map(|_| Some(JxlDataFormat::f32()))
            .collect(),
    };
    decoder.set_pixel_format(requested_format);

    // Process until we have frame info
    let mut decoder = loop {
        match decoder.process(&mut input).map_err(|e| {
            crate::error::Error::InvalidInput(format!("jxl-rs frame error: {:?}", e))
        })? {
            ProcessingResult::Complete { result } => break result,
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                if input.is_empty() {
                    return Err(crate::error::Error::InvalidInput(
                        "jxl-rs: unexpected end of input during frame parsing".to_string(),
                    ));
                }
                decoder = fallback;
            }
        }
    };

    // Create output buffers (color + optional extra channels like alpha)
    let mut color_buffer = Image::<f32>::new((width * num_channels, height)).map_err(|e| {
        crate::error::Error::InvalidInput(format!("jxl-rs buffer alloc error: {:?}", e))
    })?;

    let mut extra_buffers: Vec<Image<f32>> = (0..num_extra)
        .map(|_| {
            Image::<f32>::new((width, height)).map_err(|e| {
                crate::error::Error::InvalidInput(format!(
                    "jxl-rs extra buffer alloc error: {:?}",
                    e
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut buffers: Vec<_> = vec![JxlOutputBuffer::from_image_rect_mut(
        color_buffer
            .get_rect_mut(Rect {
                origin: (0, 0),
                size: (width * num_channels, height),
            })
            .into_raw(),
    )];
    for eb in &mut extra_buffers {
        buffers.push(JxlOutputBuffer::from_image_rect_mut(
            eb.get_rect_mut(Rect {
                origin: (0, 0),
                size: (width, height),
            })
            .into_raw(),
        ));
    }

    // Decode frame
    loop {
        match decoder.process(&mut input, &mut buffers).map_err(|e| {
            crate::error::Error::InvalidInput(format!("jxl-rs decode error: {:?}", e))
        })? {
            ProcessingResult::Complete { .. } => break,
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                if input.is_empty() {
                    return Err(crate::error::Error::InvalidInput(
                        "jxl-rs: unexpected end of input during decode".to_string(),
                    ));
                }
                decoder = fallback;
            }
        }
    }

    // Extract pixels: interleave color + extra channels
    let total_channels = num_channels + num_extra;
    let mut pixels = Vec::with_capacity(width * height * total_channels);
    for y in 0..height {
        let color_row = color_buffer.row(y);
        if num_extra == 0 {
            pixels.extend_from_slice(color_row);
        } else {
            // Interleave: for each pixel, emit color channels then extra channels
            let extra_rows: Vec<&[f32]> = extra_buffers.iter().map(|eb| eb.row(y)).collect();
            for x in 0..width {
                for c in 0..num_channels {
                    pixels.push(color_row[x * num_channels + c]);
                }
                for (ec, extra_row) in extra_rows.iter().enumerate() {
                    let _ = ec;
                    pixels.push(extra_row[x]);
                }
            }
        }
    }

    Ok(DecodedImage {
        width,
        height,
        channels: total_channels,
        pixels,
    })
}

/// Decode JXL data using djxl (libjxl reference decoder).
///
/// This is the GOLD STANDARD decoder. Use for multi-group VarDCT images
/// since both jxl-rs and jxl-oxide have multi-group decoder bugs.
///
/// Requires djxl binary (set `DJXL_PATH` env var or use default libjxl build path).
#[cfg(test)]
pub fn decode_with_djxl(data: &[u8]) -> Result<DecodedImage> {
    use std::process::Command;

    // Use unique temp file names: PID + thread ID + monotonic counter to avoid
    // race conditions when tests run in parallel threads within the same process.
    use core::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_dir = std::env::temp_dir();
    let temp_jxl = temp_dir
        .join(format!("decode_test_djxl_{id}.jxl"))
        .to_string_lossy()
        .into_owned();
    let temp_png = temp_dir
        .join(format!("decode_test_djxl_{id}.png"))
        .to_string_lossy()
        .into_owned();

    std::fs::write(&temp_jxl, data).map_err(|e| {
        crate::error::Error::InvalidInput(format!("Failed to write temp file: {:?}", e))
    })?;

    // Run djxl
    let djxl = djxl_path();
    let output = Command::new(&djxl)
        .args([&temp_jxl, &temp_png])
        .output()
        .map_err(|e| crate::error::Error::InvalidInput(format!("Failed to run djxl: {:?}", e)))?;

    if !output.status.success() {
        let _ = std::fs::remove_file(&temp_jxl);
        return Err(crate::error::Error::InvalidInput(format!(
            "djxl failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }

    // Load PNG with image crate
    let img = image::open(&temp_png).map_err(|e| {
        let _ = std::fs::remove_file(&temp_jxl);
        let _ = std::fs::remove_file(&temp_png);
        crate::error::Error::InvalidInput(format!("Failed to load decoded PNG: {:?}", e))
    })?;
    let rgb = img.to_rgb8();

    let width = rgb.width() as usize;
    let height = rgb.height() as usize;

    // Convert u8 to f32
    let pixels: Vec<f32> = rgb.as_raw().iter().map(|&v| v as f32 / 255.0).collect();

    // Debug: check the actual pixel values we're returning
    eprintln!(
        "DEBUG decode_with_djxl: {}x{}, first 9 u8 raw: {:?}",
        width,
        height,
        rgb.as_raw().iter().take(9).copied().collect::<Vec<_>>()
    );

    // Cleanup temp files
    let _ = std::fs::remove_file(&temp_jxl);
    let _ = std::fs::remove_file(&temp_png);

    Ok(DecodedImage {
        width,
        height,
        channels: 3,
        pixels,
    })
}

/// Decode JXL data using jxl-oxide (SECONDARY decoder).
///
/// The previous "multi-group VarDCT decoder bug" (UnexpectedEof when our encoder
/// produced an empty modular global section for a multi-group VarDCT alpha
/// extra channel or patches reference frame) is fixed in the imazen/jxl-oxide
/// fork pinned via the workspace `[patch.crates-io]`. jxl-rs is still the
/// primary roundtrip decoder per CLAUDE.md.
#[cfg(test)]
pub fn decode_with_jxl_oxide(data: &[u8]) -> Result<DecodedImage> {
    let mut image = jxl_oxide::JxlImage::builder()
        .read(std::io::Cursor::new(data))
        .map_err(|e| {
            crate::error::Error::InvalidInput(format!("jxl-oxide decode failed: {:?}", e))
        })?;

    // Request linear sRGB output so decoded pixels are in linear RGB space,
    // matching our encoder's internal representation.
    image.request_color_encoding(jxl_oxide::EnumColourEncoding::srgb_linear(
        jxl_oxide::RenderingIntent::Relative,
    ));

    let width = image.width() as usize;
    let height = image.height() as usize;
    let channels = image.pixel_format().channels();

    // Render to get actual pixels (linear f32)
    let render = image.render_frame(0).map_err(|e| {
        crate::error::Error::InvalidInput(format!("jxl-oxide render failed: {:?}", e))
    })?;

    // Get pixel data as f32 (interleaved)
    let framebuffer = render.image_all_channels();
    let buf = framebuffer.buf();

    // buf is already interleaved [R,G,B,R,G,B,...] for all pixels
    let pixels = buf.to_vec();

    Ok(DecodedImage {
        width,
        height,
        channels,
        pixels,
    })
}

/// Parse the encoding mode from a JXL bitstream.
/// Returns None if unable to parse (ambiguous or invalid).
#[cfg(test)]
pub fn parse_encoding_mode(data: &[u8]) -> Option<EncodingMode> {
    if data.len() < 10 {
        return None;
    }

    // Read bit at position (LSB-first)
    fn read_bit(data: &[u8], bit_pos: usize) -> Option<u8> {
        let byte_idx = bit_pos / 8;
        let bit_idx = bit_pos % 8;
        if byte_idx >= data.len() {
            return None;
        }
        Some((data[byte_idx] >> bit_idx) & 1)
    }

    // Frame header typically starts around bit 38-60 depending on size header
    // Look for all_default=0 followed by frame_type (2 bits) and encoding (1 bit)
    // Start at 38 to skip file header metadata (which can have spurious zeros)
    // The frame header position varies by file header size and the bit parsing
    // is fragile. Since VarDctEncoder always produces VarDCT (verified in source)
    // and the real test is that decoders work, we use a simpler heuristic:
    // Just check if the file decodes and trust the encoding type based on API used.
    //
    // For robustness, search byte-aligned positions for the frame header pattern.
    for start_byte in 4..25 {
        let start_bit = start_byte * 8;
        let all_default = read_bit(data, start_bit)?;
        if all_default == 0 {
            // all_default=0, so frame_type (2 bits) and encoding (1 bit) follow
            let frame_type_0 = read_bit(data, start_bit + 1)?;
            let frame_type_1 = read_bit(data, start_bit + 2)?;
            let encoding_bit = read_bit(data, start_bit + 3)?;
            // For a valid frame: frame_type should be 0 (regular frame)
            if frame_type_0 == 0 && frame_type_1 == 0 {
                return Some(match encoding_bit {
                    0 => EncodingMode::VarDct,
                    1 => EncodingMode::Modular,
                    _ => unreachable!(),
                });
            }
        }
    }

    None
}

/// Assert that encoded data uses the expected encoding mode.
/// Panics with a clear message if the mode doesn't match.
#[cfg(test)]
pub fn assert_encoding_mode(data: &[u8], expected: EncodingMode, test_name: &str) {
    let actual = parse_encoding_mode(data).unwrap_or_else(|| {
        panic!(
            "{}: Could not parse encoding mode from bitstream",
            test_name
        )
    });

    assert_eq!(
        actual, expected,
        "{}: Expected {:?} but got {:?}. This test is not testing what it claims!",
        test_name, expected, actual
    );
}

/// Standard roundtrip test for lossless encoding.
/// Encodes with Modular, verifies encoding mode, then decodes with jxl-rs (primary).
#[cfg(test)]
pub fn test_lossless_roundtrip(
    data: &[u8],
    width: usize,
    height: usize,
    test_name: &str,
) -> Result<()> {
    let encoded = crate::LosslessConfig::new()
        .encode(data, width as u32, height as u32, crate::PixelLayout::Rgb8)
        .map_err(|e| crate::error::Error::InvalidInput(format!("{e}")))?;

    // VERIFY we actually used Modular encoding
    assert_encoding_mode(&encoded, EncodingMode::Modular, test_name);

    // Decode with jxl-rs (PRIMARY decoder)
    let decoded = decode_with_jxl_rs(&encoded)?;
    assert_eq!(decoded.width, width, "{}: width mismatch", test_name);
    assert_eq!(decoded.height, height, "{}: height mismatch", test_name);

    Ok(())
}

/// Standard roundtrip test for lossy VarDCT encoding.
/// Encodes with VarDCT, verifies encoding mode, then decodes with jxl-rs (primary).
#[cfg(test)]
pub fn test_lossy_roundtrip(
    data: &[u8],
    width: usize,
    height: usize,
    distance: f32,
    test_name: &str,
) -> Result<()> {
    let encoded = crate::LossyConfig::new(distance)
        .encode(data, width as u32, height as u32, crate::PixelLayout::Rgb8)
        .map_err(|e| crate::error::Error::InvalidInput(format!("{e}")))?;

    // Save for debugging
    let debug_path = std::env::temp_dir().join(format!("{}.jxl", test_name));
    std::fs::write(&debug_path, &encoded).ok();
    eprintln!(
        "DEBUG: Saved {} bytes to {}",
        encoded.len(),
        debug_path.display()
    );

    // VERIFY we actually used VarDCT encoding
    assert_encoding_mode(&encoded, EncodingMode::VarDct, test_name);

    // Decode with jxl-rs (PRIMARY decoder)
    eprintln!("DEBUG: Decoding with jxl-rs (primary)...");
    let decoded = decode_with_jxl_rs(&encoded)?;
    assert_eq!(decoded.width, width, "{}: width mismatch", test_name);
    assert_eq!(decoded.height, height, "{}: height mismatch", test_name);

    Ok(())
}

/// Lossy roundtrip test with quality verification using SSIMULACRA2.
/// Returns SSIM2 score (higher is better, typically 50+ is acceptable).
#[cfg(test)]
pub fn test_lossy_roundtrip_with_quality(
    data: &[u8],
    width: usize,
    height: usize,
    distance: f32,
    test_name: &str,
) -> Result<f64> {
    let encoded = crate::LossyConfig::new(distance)
        .encode(data, width as u32, height as u32, crate::PixelLayout::Rgb8)
        .map_err(|e| crate::error::Error::InvalidInput(format!("{e}")))?;

    // Save for debugging
    let debug_path = std::env::temp_dir().join(format!("{}.jxl", test_name));
    std::fs::write(&debug_path, &encoded).ok();

    // VERIFY we actually used VarDCT encoding
    assert_encoding_mode(&encoded, EncodingMode::VarDct, test_name);

    // Decode with jxl-rs (PRIMARY decoder)
    let decoded = decode_with_jxl_rs(&encoded)?;
    assert_eq!(decoded.width, width, "{}: width mismatch", test_name);
    assert_eq!(decoded.height, height, "{}: height mismatch", test_name);

    // Calculate SSIMULACRA2 score
    let ssim2 = calculate_ssim2(data, &decoded, width, height);

    eprintln!(
        "{}: encoded {} bytes, SSIM2={:.2}",
        test_name,
        encoded.len(),
        ssim2
    );

    Ok(ssim2)
}

/// Calculate SSIMULACRA2 score between original RGB8 data and decoded image.
/// Returns score where 100 = identical, 90+ = imperceptible, <50 = significant degradation.
#[cfg(test)]
pub fn calculate_ssim2(
    original: &[u8],
    decoded: &DecodedImage,
    width: usize,
    height: usize,
) -> f64 {
    use imgref::ImgVec;

    // Convert original to [u8; 3] array format
    let original_rgb: Vec<[u8; 3]> = original.as_chunks::<3>().0.to_vec();

    // Convert decoded f32 back to u8 for comparison
    // (decoded is already in sRGB, just scale to 0-255)
    let decoded_rgb: Vec<[u8; 3]> = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let r = (decoded.get(x, y, 0) * 255.0).clamp(0.0, 255.0) as u8;
                let g = (decoded.get(x, y, 1) * 255.0).clamp(0.0, 255.0) as u8;
                let b = (decoded.get(x, y, 2) * 255.0).clamp(0.0, 255.0) as u8;
                [r, g, b]
            })
        })
        .collect();

    let src = ImgVec::new(original_rgb, width, height);
    let dst = ImgVec::new(decoded_rgb, width, height);

    // compute_ssimulacra2 handles sRGB->linear conversion internally
    compute_imgref_ssimulacra2(src.as_ref(), dst.as_ref()).unwrap_or(0.0)
}

/// Return a test output directory, creating it if possible.
///
/// Uses `JXL_ENCODER_OUTPUT_DIR` env var as base (default: `/mnt/v/output/jxl-encoder-rs`).
/// Falls back to `$TMPDIR/jxl-encoder-rs/{subdir}` when that path is unavailable
/// (CI, Docker, other machines).
pub fn test_output_dir(subdir: &str) -> std::path::PathBuf {
    output_dir(subdir)
}

/// Write test output to the best available directory. Never panics.
pub fn save_test_output(subdir: &str, filename: &str, data: &[u8]) {
    let dir = test_output_dir(subdir);
    let path = dir.join(filename);
    match std::fs::write(&path, data) {
        Ok(()) => eprintln!("Saved {} bytes to {}", data.len(), path.display()),
        Err(e) => eprintln!("Could not save to {} ({})", path.display(), e),
    }
}

/// Measure the encoded byte length of the file header alone, by
/// serializing a `FileHeader` matching the given encode parameters.
///
/// Used by `tests/it/hash_lock_features.rs` to split an encoded stream
/// into header/frame portions and hash them separately. Lives here (the
/// doc-hidden test-helper seam) since #76 made `crate::headers` +
/// `crate::bit_writer` `pub(crate)`: the it-suite compiles under default
/// features, so it cannot use the feature-gated `__internals` seam for
/// this. Mirrors the header the default `srgb()`/`gray()` encode paths
/// write. Not part of the public API.
pub fn measure_file_header_len(
    width: u32,
    height: u32,
    xyb_encoded: bool,
    has_alpha: bool,
    is_gray: bool,
    bit_depth_16: bool,
) -> usize {
    use crate::headers::color_encoding::{ColorEncoding, RenderingIntent};
    use crate::headers::extra_channels::ExtraChannelInfo;
    use crate::headers::file_header::{BitDepth, FileHeader, ImageMetadata};

    let bit_depth = if bit_depth_16 {
        BitDepth::uint16()
    } else {
        BitDepth::uint8()
    };

    let mut color_encoding = if is_gray {
        ColorEncoding::gray()
    } else {
        ColorEncoding::srgb()
    };
    if xyb_encoded {
        color_encoding.rendering_intent = RenderingIntent::Relative;
    }

    let extra_channels = if has_alpha {
        vec![ExtraChannelInfo::alpha()]
    } else {
        Vec::new()
    };

    let file_header = FileHeader {
        width,
        height,
        metadata: ImageMetadata {
            bit_depth,
            color_encoding,
            extra_channels,
            xyb_encoded,
            ..ImageMetadata::default()
        },
        upsampling_mode: None,
        upsampling_factor: 1,
        header_all_default_fast_paths: false,
        color_encoding_all_default_fast_path: !xyb_encoded,
    };

    let mut writer = crate::bit_writer::BitWriter::new();
    file_header
        .write(&mut writer)
        .expect("file header serialization cannot fail in-memory");
    writer.zero_pad_to_byte();
    writer.finish_with_padding().len()
}

/// `measure_file_header_len` for a FLOAT-sample header (#109 F0).
///
/// The integer variant models only `uint8`/`uint16`, so using it to split a
/// float-input codestream would compute a header length for a header that was
/// never written — the hash would then cover the wrong byte boundary and still
/// look like a stable lock. Float `BitDepth` serializes differently (the
/// `float_sample` flag plus an exponent field), so it needs its own measure.
pub fn measure_file_header_len_float(
    width: u32,
    height: u32,
    xyb_encoded: bool,
    has_alpha: bool,
    is_gray: bool,
    bits_per_sample: u32,
    exponent_bits: u32,
) -> usize {
    use crate::headers::color_encoding::{ColorEncoding, RenderingIntent};
    use crate::headers::extra_channels::ExtraChannelInfo;
    use crate::headers::file_header::{BitDepth, FileHeader, ImageMetadata};

    let mut color_encoding = if is_gray {
        ColorEncoding::gray()
    } else {
        ColorEncoding::srgb()
    };
    if xyb_encoded {
        color_encoding.rendering_intent = RenderingIntent::Relative;
    }

    let extra_channels = if has_alpha {
        vec![ExtraChannelInfo::alpha()]
    } else {
        Vec::new()
    };

    let file_header = FileHeader {
        width,
        height,
        metadata: ImageMetadata {
            bit_depth: BitDepth {
                bits_per_sample,
                exponent_bits,
                float_sample: true,
            },
            color_encoding,
            extra_channels,
            xyb_encoded,
            ..ImageMetadata::default()
        },
        upsampling_mode: None,
        upsampling_factor: 1,
        header_all_default_fast_paths: false,
        color_encoding_all_default_fast_path: !xyb_encoded,
    };

    let mut writer = crate::bit_writer::BitWriter::new();
    file_header
        .write(&mut writer)
        .expect("file header serialization cannot fail in-memory");
    writer.zero_pad_to_byte();
    writer.finish_with_padding().len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_encoding_mode() {
        // This test verifies the parser itself works correctly
        // We'll generate known bitstreams and verify parsing

        // For now, just ensure it doesn't panic on various inputs
        let _ = parse_encoding_mode(&[]);
        let _ = parse_encoding_mode(&[0xFF, 0x0A]);
        let _ = parse_encoding_mode(&[0; 100]);
    }
}

/// Compute SSIMULACRA2 for the repository's legacy `imgref` test images.
///
/// fast-ssim2 0.10 takes explicit self-describing pixel views. This preserves
/// the old harness convention: integer samples are encoded sRGB and float
/// samples are linear RGB.
#[cfg(test)]
pub fn compute_imgref_ssimulacra2<
    S: zenpixels_convert::PixelElement,
    D: zenpixels_convert::PixelElement,
>(
    source: imgref::ImgRef<'_, S>,
    distorted: imgref::ImgRef<'_, D>,
) -> Result<f64, fast_ssim2::Ssimulacra2Error> {
    fn view<'a, T: zenpixels_convert::PixelElement>(
        img: imgref::ImgRef<'a, T>,
    ) -> Result<fast_ssim2::PixelView<'a>, fast_ssim2::Ssimulacra2Error> {
        let color = if T::LAYOUT.sample().is_float() {
            zenpixels_convert::ColorSpace::LINEAR_SRGB
        } else {
            zenpixels_convert::ColorSpace::SRGB
        };
        fast_ssim2::PixelView::from_imgref(img, color).map_err(|_| {
            fast_ssim2::Ssimulacra2Error::InvalidConfiguration("invalid imgref image geometry")
        })
    }

    let source = view(source)?;
    let distorted = view(distorted)?;
    fast_ssim2::compute_ssimulacra2(&source, &distorted)
}

/// Compare two encoded-sRGB `f32` RGB rasters with SSIMULACRA2.
///
/// This preserves the explicit-transfer contract of the pre-0.10 frame API;
/// linear float rasters should use [`compute_imgref_ssimulacra2`] instead.
#[cfg(test)]
pub fn compute_encoded_rgbf32_ssimulacra2(
    source: &[[f32; 3]],
    distorted: &[[f32; 3]],
    width: usize,
    height: usize,
) -> Result<f64, fast_ssim2::Ssimulacra2Error> {
    let w = u32::try_from(width)
        .map_err(|_| fast_ssim2::Ssimulacra2Error::InvalidConfiguration("width overflow"))?;
    let h = u32::try_from(height)
        .map_err(|_| fast_ssim2::Ssimulacra2Error::InvalidConfiguration("height overflow"))?;
    let expected =
        width
            .checked_mul(height)
            .ok_or(fast_ssim2::Ssimulacra2Error::InvalidConfiguration(
                "dimensions overflow",
            ))?;
    if source.len() < expected || distorted.len() < expected {
        return Err(fast_ssim2::Ssimulacra2Error::InvalidConfiguration(
            "sRGB f32 raster shorter than width * height",
        ));
    }
    let stride = width.checked_mul(core::mem::size_of::<[f32; 3]>()).ok_or(
        fast_ssim2::Ssimulacra2Error::InvalidConfiguration("stride overflow"),
    )?;
    let format = zenpixels_convert::PixelFormat::new(
        zenpixels_convert::SampleLayout::RGBF32,
        zenpixels_convert::ColorSpace::SRGB,
    )
    .expect("valid encoded sRGB f32 format");
    let source = fast_ssim2::PixelView::new(
        bytemuck::cast_slice(&source[..expected]),
        w,
        h,
        stride,
        &format,
    )
    .map_err(|_| fast_ssim2::Ssimulacra2Error::InvalidConfiguration("invalid source raster"))?;
    let distorted = fast_ssim2::PixelView::new(
        bytemuck::cast_slice(&distorted[..expected]),
        w,
        h,
        stride,
        &format,
    )
    .map_err(|_| fast_ssim2::Ssimulacra2Error::InvalidConfiguration("invalid distorted raster"))?;
    fast_ssim2::compute_ssimulacra2(&source, &distorted)
}
