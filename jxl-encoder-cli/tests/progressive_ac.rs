//! CLI progressive spellings preserve the final color coefficients.
use std::{
    path::{Path, PathBuf},
    process::Command,
};
#[path = "../../jxl-encoder/tests/support/decoded_extras.rs"]
mod decoded_extras;
#[path = "../../jxl-encoder/tests/support/pfm.rs"]
mod pfm;

fn fresh_directory() -> PathBuf {
    let root = jxl_encoder::test_helpers::output_dir("cli-progressive-ac");
    std::fs::create_dir_all(&root).unwrap();
    (0..)
        .find_map(|i| {
            let path = root.join(format!("run-{i}"));
            match std::fs::create_dir(&path) {
                Ok(()) => Some(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(e) => panic!("{e}"),
            }
        })
        .unwrap()
}
fn render(path: &Path, width: usize, height: usize) -> [Vec<u32>; 2] {
    let bytes = std::fs::read(path).unwrap();
    let (primary, extras) = decoded_extras::decode_current_planes(&bytes, "CLI progressive");
    assert!(extras.is_empty());
    assert_eq!(primary.len(), width * height * 3);
    let output = path.with_extension("pfm");
    let result = Command::new(jxl_encoder::test_helpers::djxl_path())
        .arg(path)
        .arg(&output)
        .arg("--num_threads=1")
        .output()
        .unwrap();
    std::fs::write(path.with_extension("decode.log"), &result.stderr).unwrap();
    assert!(result.status.success());
    let reference = pfm::read_pfm_samples(&output, (width, height));
    assert_eq!(reference.len(), primary.len());
    assert!(primary.iter().chain(&reference).all(|v| v.is_finite()));
    [primary, reference].map(|v| v.into_iter().map(f32::to_bits).collect())
}
#[test]
fn cli_progressive_spellings_preserve_final_pixels() {
    let root = fresh_directory();
    let fixture =
        image::load_from_memory(include_bytes!("../../jxl-encoder/tests/images/frymire.png"))
            .unwrap()
            .to_rgb8();
    for (width, height) in [(64, 64), (259, 133)] {
        let input = root.join(format!("input-{width}x{height}.png"));
        image::imageops::crop_imm(&fixture, 0, 0, width, height)
            .to_image()
            .save(&input)
            .unwrap();
        for policy in [
            "libjxl",
            "libjxl-exact",
            "libjxl-strict",
            "lean-faster",
            "zenjxl",
            "aggressive",
        ] {
            for experimental in [false, true] {
                for stream in [false, true] {
                    let case = root.join(format!(
                        "{width}x{height}-{policy}-experimental{experimental}-stream{stream}"
                    ));
                    std::fs::create_dir(&case).unwrap();
                    let mut baseline = None;
                    for progressive in ["single", "qprogressive", "progressive"] {
                        let output = case.join(format!("{progressive}.jxl"));
                        let mut command = Command::new(env!("CARGO_BIN_EXE_cjxl-rs"));
                        command.arg(&input).arg(&output).args([
                            "--quiet",
                            "--effort",
                            "4",
                            "--distance",
                            "1",
                            "--force-strategy",
                            "3",
                            "--strategy",
                            policy,
                        ]);
                        if experimental {
                            command.arg("--experimental");
                        }
                        if stream {
                            command.args(["--streaming-input", "--streaming-output"]);
                        }
                        if progressive != "single" {
                            command.arg(format!("--{progressive}"));
                        }
                        std::fs::write(
                            output.with_extension("command.txt"),
                            format!("{command:?}\n"),
                        )
                        .unwrap();
                        command.env(
                            "LLVM_PROFILE_FILE",
                            case.join(format!("{progressive}-%p.profraw")),
                        );
                        let result = command.output().unwrap();
                        std::fs::write(output.with_extension("encode.log"), &result.stderr)
                            .unwrap();
                        assert!(
                            result.status.success(),
                            "{}: {}",
                            output.display(),
                            String::from_utf8_lossy(&result.stderr)
                        );
                        let actual = render(&output, width as usize, height as usize);
                        if let Some(expected) = &baseline {
                            assert_eq!(&actual, expected, "{}", output.display());
                        } else {
                            baseline = Some(actual);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(feature = "rate-control")]
#[test]
fn cli_progressive_rate_control_preserves_final_pixels() {
    let root = fresh_directory();
    let fixture =
        image::load_from_memory(include_bytes!("../../jxl-encoder/tests/images/frymire.png"))
            .unwrap()
            .to_rgb8();
    for (width, height) in [(64, 64), (259, 133)] {
        let input = root.join(format!("input-{width}x{height}.png"));
        image::imageops::crop_imm(&fixture, 0, 0, width, height)
            .to_image()
            .save(&input)
            .unwrap();
        let case = root.join(format!("{width}x{height}-rate-control"));
        std::fs::create_dir(&case).unwrap();
        let mut baseline = None;
        for progressive in ["single", "qprogressive", "progressive"] {
            let output = case.join(format!("{progressive}.jxl"));
            let mut command = Command::new(env!("CARGO_BIN_EXE_cjxl-rs"));
            command.arg(&input).arg(&output).args([
                "--quiet",
                "--effort",
                "4",
                "--distance",
                "1",
                "--force-strategy",
                "3",
                "--rate-control",
                "--rc-iterations",
                "1",
            ]);
            if progressive != "single" {
                command.arg(format!("--{progressive}"));
            }
            command.env(
                "LLVM_PROFILE_FILE",
                case.join(format!("{progressive}-%p.profraw")),
            );
            std::fs::write(
                output.with_extension("command.txt"),
                format!("{command:?}\n"),
            )
            .unwrap();
            let result = command.output().unwrap();
            std::fs::write(output.with_extension("encode.log"), &result.stderr).unwrap();
            assert!(
                result.status.success(),
                "{}: {}",
                output.display(),
                String::from_utf8_lossy(&result.stderr)
            );
            let actual = render(&output, width as usize, height as usize);
            if let Some(expected) = &baseline {
                assert_eq!(&actual, expected, "{}", output.display());
            } else {
                baseline = Some(actual);
            }
        }
    }
}

#[test]
fn cli_rejects_new_progressive_flags_on_lossless_and_zero_distance() {
    let root = fresh_directory();
    let fixture =
        image::load_from_memory(include_bytes!("../../jxl-encoder/tests/images/frymire.png"))
            .unwrap()
            .to_rgb8();
    let input = root.join("input-64x64.png");
    image::imageops::crop_imm(&fixture, 0, 0, 64, 64)
        .to_image()
        .save(&input)
        .unwrap();

    let invalid_cases: &[(&str, &[&str])] = &[
        (
            "spectral-lossless",
            &["--spectral-progressive", "--lossless"],
        ),
        ("spectral-d0", &["--spectral-progressive", "-d", "0"]),
        ("salience-d0", &["--salience-progressive", "-d", "0"]),
        ("salience-toc-d0", &["--salience-group-order", "-d", "0"]),
        (
            "salience-frac-d0",
            &["--salience-progressive-fraction", "0.3", "-d", "0"],
        ),
    ];
    for (name, flags) in invalid_cases {
        let out = root.join(format!("{name}.jxl"));
        let res = Command::new(env!("CARGO_BIN_EXE_cjxl-rs"))
            .arg(&input)
            .arg(&out)
            .arg("--quiet")
            .args(*flags)
            .output()
            .unwrap();
        assert!(
            !res.status.success(),
            "expected CLI rejection for {name} ({flags:?}), succeeded unexpectedly"
        );
        assert!(
            !out.exists(),
            "rejected CLI invocation {name} must not create output file"
        );
    }

    #[cfg(feature = "jpeg-reencoding")]
    {
        let jpg_in = root.join("input-64x64.jpg");
        // Minimal JPEG SOI+EOI payload triggers the implicit lossless JPEG transcode route.
        std::fs::write(&jpg_in, [0xFFu8, 0xD8, 0xFF, 0xD9]).unwrap();
        for (name, flags) in [
            ("jpeg-spectral", &["--spectral-progressive"][..]),
            ("jpeg-salience", &["--salience-progressive"][..]),
            ("jpeg-salience-toc", &["--salience-group-order"][..]),
        ] {
            let out = root.join(format!("{name}.jxl"));
            let res = Command::new(env!("CARGO_BIN_EXE_cjxl-rs"))
                .arg(&jpg_in)
                .arg(&out)
                .arg("--quiet")
                .args(flags)
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&res.stderr);
            assert!(
                !res.status.success(),
                "expected CLI rejection for JPEG transcode {name} ({flags:?})"
            );
            assert!(
                stderr.contains("lossless JPEG transcoding is unsupported"),
                "expected explicit JPEG-transcode rejection for {name}, got: {stderr}"
            );
            assert!(
                !out.exists(),
                "rejected JPEG transcode {name} created output"
            );
        }
    }
}

#[cfg(feature = "adaptive-rdo")]
#[test]
fn cli_adaptive_rdo_bands_learned_polish_is_schedule_invariant() {
    let root = fresh_directory();
    let fixture =
        image::load_from_memory(include_bytes!("../../jxl-encoder/tests/images/frymire.png"))
            .unwrap()
            .to_rgb8();
    let (w, h) = (160u32, 128u32);
    let input = root.join("input-160x128.png");
    image::imageops::crop_imm(&fixture, 0, 0, w, h)
        .to_image()
        .save(&input)
        .unwrap();

    let mut baseline = None;
    for (name, extra) in [
        ("single", &[][..]),
        ("spectral", &["--spectral-progressive"][..]),
        ("salience-toc", &["--salience-group-order"][..]),
    ] {
        let output = root.join(format!("polish-{name}.jxl"));
        let res = Command::new(env!("CARGO_BIN_EXE_cjxl-rs"))
            .arg(&input)
            .arg(&output)
            .args(["--quiet", "-e", "12", "-d", "3.0", "--adaptive-rdo"])
            .args(extra)
            .env("IMAZEN_JXLRDO_ADAPTIVE_DC", "bands-learned-polish-v1")
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "bands-learned-polish-v1 {name} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let actual = render(&output, w as usize, h as usize);
        if let Some(expected) = &baseline {
            assert_eq!(
                &actual, expected,
                "bands-learned-polish-v1 {name} diverged from single-pass final pixels"
            );
        } else {
            baseline = Some(actual);
        }
    }
}
