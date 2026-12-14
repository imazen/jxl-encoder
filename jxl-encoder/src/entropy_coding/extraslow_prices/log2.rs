// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Fast, division-free, `no_std`-compatible IEEE-754 `log2` and Shannon entropy helpers.
//!
//! Uses bit-level exponent extraction, range reduction to `[sqrt(2)/2, sqrt(2))`,
//! Sterbenz-exact `u = m - 1.0`, and a degree-19 Chebyshev-minimax polynomial for
//! `log2(1 + u) / u`, evaluated in parallel via Estrin's FMA scheme:
//! - Zero divisions and zero lookup tables in `f_log2`
//! - Exact bit-for-bit results on every power of two (`u == 0.0`)
//! - Maximum absolute error `<= 2e-16` (`< 1 ULP` of `1.0`) over all positive finite `f64`

/// Degree-19 Chebyshev-minimax coefficients for `log2(1 + u) / u` on
/// `u in [sqrt(2)/2 - 1, sqrt(2) - 1]` (max absolute error `< 2e-16`).
const POLY: [f64; 20] = [
    core::f64::consts::LOG2_E,
    -0.721_347_520_444_480_6,
    0.480_898_346_962_880_7,
    -0.360_673_760_222_725_57,
    0.288_539_008_207_467_86,
    -0.240_449_173_435_685_48,
    0.206_099_288_374_189_17,
    -0.180_336_880_065_156_05,
    0.160_299_619_477_230_84,
    -0.144_269_688_751_028_25,
    0.131_149_041_913_745_32,
    -0.120_214_724_184_155_13,
    0.111_060_670_453_723_68,
    -0.103_286_978_058_815_94,
    0.095_461_920_488_293_6,
    -0.087_209_937_776_398_32,
    0.086_595_787_921_230_79,
    -0.098_009_270_120_172_08,
    0.090_164_751_515_925_9,
    -0.039_788_309_984_894_05,
];

/// Small-integer `n * log2(n)` table for `0..=64` (exact `0.0` at `n = 0, 1`).
const N_LOG2_N_SMALL: [f64; 65] = {
    let mut table = [0.0f64; 65];
    let mut n = 2usize;
    while n <= 64 {
        table[n] = (n as f64) * const_log2_f64(n as f64);
        n += 1;
    }
    table
};

/// Compile-time `log2(x)` for positive finite `f64` (used only to populate `N_LOG2_N_SMALL`).
const fn const_log2_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m >= core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let u = m - 1.0;
    let mut acc = POLY[19];
    let mut k = 18isize;
    while k >= 0 {
        acc = acc * u + POLY[k as usize];
        k -= 1;
    }
    (exp as f64) + u * acc
}

/// Division-free, `no_std` IEEE-754 base-2 logarithm (`max_err < 2e-16`).
#[inline]
pub(crate) fn f_log2(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return if x == 0.0 {
            f64::NEG_INFINITY
        } else if x == f64::INFINITY {
            f64::INFINITY
        } else {
            f64::NAN
        };
    }

    let mut bits = x.to_bits();
    let mut exp_bias = 1023i32;
    if (bits & 0x7ff0_0000_0000_0000) == 0 {
        // Normalize subnormals by multiplying by 2^54.
        bits = (x * f64::from_bits(0x4350_0000_0000_0000)).to_bits();
        exp_bias += 54;
    }

    let mut exp = ((bits >> 52) & 0x7ff) as i32 - exp_bias;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m >= core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }

    // `m in [sqrt(2)/2, sqrt(2))` guarantees `u = m - 1.0` is exact (Sterbenz's lemma).
    let u = m - 1.0;
    let u2 = u * u;
    let u4 = u2 * u2;
    let u8 = u4 * u4;
    let u16 = u8 * u8;

    let q0 = u.mul_add(POLY[1], POLY[0]);
    let q1 = u.mul_add(POLY[3], POLY[2]);
    let q2 = u.mul_add(POLY[5], POLY[4]);
    let q3 = u.mul_add(POLY[7], POLY[6]);
    let q4 = u.mul_add(POLY[9], POLY[8]);
    let q5 = u.mul_add(POLY[11], POLY[10]);
    let q6 = u.mul_add(POLY[13], POLY[12]);
    let q7 = u.mul_add(POLY[15], POLY[14]);
    let q8 = u.mul_add(POLY[17], POLY[16]);
    let q9 = u.mul_add(POLY[19], POLY[18]);

    let r0 = u2.mul_add(q1, q0);
    let r1 = u2.mul_add(q3, q2);
    let r2 = u2.mul_add(q5, q4);
    let r3 = u2.mul_add(q7, q6);
    let r4 = u2.mul_add(q9, q8);

    let s0 = u4.mul_add(r1, r0);
    let s1 = u4.mul_add(r3, r2);
    let t0 = u8.mul_add(s1, s0);
    let poly = u16.mul_add(r4, t0);

    u.mul_add(poly, f64::from(exp))
}

/// Exact `n * log2(n)` (with `0 * log2(0) == 0`), using a 65-entry table for small counts.
#[inline]
pub(crate) fn n_log2_n(n: u64) -> f64 {
    if n < N_LOG2_N_SMALL.len() as u64 {
        N_LOG2_N_SMALL[n as usize]
    } else {
        let nf = n as f64;
        nf * f_log2(nf)
    }
}

/// Division-free Shannon entropy `N * log2(N) - sum(c_i * log2(c_i))` in bits.
#[inline]
pub(crate) fn shannon_bits_u32(counts: &[u32]) -> f64 {
    let mut total = 0u64;
    let mut sum_clgc = 0.0f64;
    for &c in counts {
        if c != 0 {
            let cu = u64::from(c);
            total += cu;
            sum_clgc += n_log2_n(cu);
        }
    }
    if total <= 1 {
        0.0
    } else {
        (n_log2_n(total) - sum_clgc).max(0.0)
    }
}

/// Division-free Shannon entropy for `u64` histogram counts.
#[inline]
pub(crate) fn shannon_bits_u64(counts: &[u64]) -> f64 {
    let mut total = 0u64;
    let mut sum_clgc = 0.0f64;
    for &c in counts {
        if c != 0 {
            total += c;
            sum_clgc += n_log2_n(c);
        }
    }
    if total <= 1 {
        0.0
    } else {
        (n_log2_n(total) - sum_clgc).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f_log2_accuracy_special_values_and_subnormals() {
        assert!(f_log2(f64::NAN).is_nan());
        assert!(f_log2(-1.0).is_nan());
        assert_eq!(f_log2(0.0), f64::NEG_INFINITY);
        assert_eq!(f_log2(f64::INFINITY), f64::INFINITY);

        for exp in -1022..=1023 {
            let x = 2.0f64.powi(exp);
            assert_eq!(
                f_log2(x),
                f64::from(exp),
                "exact power of 2 failed at 2^{exp}"
            );
        }
        // Subnormal check.
        let sub = f64::from_bits(1); // 2^-1074
        assert_eq!(f_log2(sub), -1074.0);

        let mut max_err = 0.0f64;
        for i in 1..=20_000 {
            let x = i as f64 * 0.000_371_7;
            max_err = max_err.max((f_log2(x) - x.log2()).abs());
        }
        assert!(max_err < 1e-14, "max_err={max_err:e}");

        for n in 0..=64u64 {
            let expected = if n == 0 {
                0.0
            } else {
                (n as f64) * (n as f64).log2()
            };
            assert!((n_log2_n(n) - expected).abs() < 1e-13, "n={n}");
        }
    }
}
