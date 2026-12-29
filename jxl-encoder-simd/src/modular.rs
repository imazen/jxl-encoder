// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! SIMD-accelerated modular kernels: forward Haar Squeeze (`fwd_h_squeeze_row`,
//! `fwd_v_squeeze_row`) and deadzone quantization (`quantize_deadzone_i32`).
//!
//! Uses unified `archmage::attune` / `attuned!` + `magetypes::simd::generic`
//! across AVX2 (V3), NEON, WASM128, and scalar with bit-exact parity.

use archmage::prelude::*;

/// Threshold below which `f32` reciprocal + 1-step exact remainder correction
/// is guaranteed bit-exact for integer division (`|num| <= 2^22`).
const FAST_DIV_MAX: i32 = 1 << 22;

/// Maximum magnitude for safe SIMD `i32` arithmetic in `smooth_tendency`:
/// `4*top - 3*next - av ± 6` stays within `±FAST_DIV_MAX` when inputs satisfy
/// `|v| <= SQUEEZE_SIMD_MAX`.
const SQUEEZE_SIMD_MAX: i32 = (FAST_DIV_MAX >> 3) - 1;

/// Maximum documented input magnitude for Squeeze kernels (`|v| < 2^28`).
const SQUEEZE_INPUT_LIMIT: u32 = 1 << 28;

/// Rounded average matching libjxl's `AVERAGE` macro:
/// `(x + y + (x > y ? 1 : 0)) >> 1`.
#[inline(always)]
fn average_scalar(x: i32, y: i32) -> i32 {
    ((x as i64 + y as i64 + i64::from(x > y)) >> 1) as i32
}

/// Scalar `smooth_tendency` matching JXL spec / `squeeze.rs` using `i64`
/// intermediates so inputs up to `|v| < 2^28` never overflow.
#[inline(always)]
fn smooth_tendency_scalar(b: i32, a: i32, n: i32) -> i32 {
    let b = b as i64;
    let a = a as i64;
    let n = n as i64;
    let mut diff = 0i64;
    if b >= a && a >= n {
        diff = (4 * b - 3 * n - a + 6) / 12;
        if diff - (diff & 1) > 2 * (b - a) {
            diff = 2 * (b - a) + 1;
        }
        if diff + (diff & 1) > 2 * (a - n) {
            diff = 2 * (a - n);
        }
    } else if b <= a && a <= n {
        diff = (4 * b - 3 * n - a - 6) / 12;
        if diff + (diff & 1) < 2 * (b - a) {
            diff = 2 * (b - a) - 1;
        }
        if diff - (diff & 1) < 2 * (a - n) {
            diff = 2 * (a - n);
        }
    }
    diff as i32
}

// ============================================================================
// Forward Vertical Squeeze Row
// ============================================================================

/// Scalar forward vertical squeeze for one pair of rows `(row_a, row_b)`.
///
/// Computes `avg[x] = average(row_a[x], row_b[x])` and
/// `res[x] = (row_a[x] - row_b[x]) - smooth_tendency(top, avg[x], next_avg)`
/// for `0..width`.
///
/// Input samples must satisfy `|v| < 2^28` (`±268_435_456`) so `a - b` and
/// `smooth_tendency` never overflow `i32`.
///
/// - `row_top`: `Some(prev_odd_row)` for `y > 0`, `None` for `y == 0` (uses `avg[x]`).
/// - `row_next_a`, `row_next_b`:
///   - Both `Some`: `next_avg = average(row_next_a[x], row_next_b[x])` (`y + 1 < res_h`).
///   - `Some(tail), None`: `next_avg = tail[x]` (last pair with odd height).
///   - `None, None`: `next_avg = avg[x]` (last pair with even height).
pub fn fwd_v_squeeze_row_scalar(
    row_top: Option<&[i32]>,
    row_a: &[i32],
    row_b: &[i32],
    row_next_a: Option<&[i32]>,
    row_next_b: Option<&[i32]>,
    avg: &mut [i32],
    res: &mut [i32],
) {
    let w = avg.len();
    debug_assert_eq!(res.len(), w);
    debug_assert!(row_a.len() >= w && row_b.len() >= w);
    for x in 0..w {
        let a = row_a[x];
        let b = row_b[x];
        debug_assert!(
            a.unsigned_abs() < SQUEEZE_INPUT_LIMIT && b.unsigned_abs() < SQUEEZE_INPUT_LIMIT,
            "fwd_v_squeeze_row input out of |v| < 2^28 range: a={a}, b={b}"
        );
        let av = average_scalar(a, b);
        avg[x] = av;
        let next_avg = match (row_next_a, row_next_b) {
            (Some(c), Some(d)) => average_scalar(c[x], d[x]),
            (Some(tail), None) => tail[x],
            _ => av,
        };
        let top = match row_top {
            Some(t) => t[x],
            None => av,
        };
        let tendency = smooth_tendency_scalar(top, av, next_avg);
        res[x] = a.wrapping_sub(b).wrapping_sub(tendency);
    }
}

/// Vectorized forward vertical squeeze for one row pair across V3 / NEON / WASM128 / scalar.
#[attune(_*_t, define(i32x8, f32x8))]
fn fwd_v_squeeze_row_impl(
    token: Token,
    row_top: Option<&[i32]>,
    row_a: &[i32],
    row_b: &[i32],
    row_next_a: Option<&[i32]>,
    row_next_b: Option<&[i32]>,
    avg: &mut [i32],
    res: &mut [i32],
) {
    let w = avg.len();
    let one = i32x8::splat_t(token, 1);
    let zero = i32x8::zero_t(token);
    let three = i32x8::splat_t(token, 3);
    let four = i32x8::splat_t(token, 4);
    let six = i32x8::splat_t(token, 6);
    let twelve = i32x8::splat_t(token, 12);
    let inv12 = f32x8::splat_t(token, 1.0_f32 / 12.0_f32);
    let safe_in = i32x8::splat_t(token, SQUEEZE_SIMD_MAX);

    let chunks = w / 8;
    for chunk in 0..chunks {
        let base = chunk * 8;
        let a = i32x8::from_slice_t(token, &row_a[base..]);
        let b = i32x8::from_slice_t(token, &row_b[base..]);
        if a.abs().simd_gt(safe_in).any_true() || b.abs().simd_gt(safe_in).any_true() {
            fwd_v_squeeze_row_scalar(
                row_top.map(|r| &r[base..base + 8]),
                &row_a[base..base + 8],
                &row_b[base..base + 8],
                row_next_a.map(|r| &r[base..base + 8]),
                row_next_b.map(|r| &r[base..base + 8]),
                &mut avg[base..base + 8],
                &mut res[base..base + 8],
            );
            continue;
        }

        // av = (a + b + (a > b)) >> 1
        let a_gt_b = a.simd_gt(b) & one;
        let av = (a + b + a_gt_b).shr_arithmetic_const::<1>();
        let avg_arr: &mut [i32; 8] = (&mut avg[base..base + 8]).try_into().unwrap();
        av.store(avg_arr);

        let next_avg = match (row_next_a, row_next_b) {
            (Some(c_row), Some(d_row)) => {
                let c = i32x8::from_slice_t(token, &c_row[base..]);
                let d = i32x8::from_slice_t(token, &d_row[base..]);
                if c.abs().simd_gt(safe_in).any_true() || d.abs().simd_gt(safe_in).any_true() {
                    fwd_v_squeeze_row_scalar(
                        row_top.map(|r| &r[base..base + 8]),
                        &row_a[base..base + 8],
                        &row_b[base..base + 8],
                        row_next_a.map(|r| &r[base..base + 8]),
                        row_next_b.map(|r| &r[base..base + 8]),
                        &mut avg[base..base + 8],
                        &mut res[base..base + 8],
                    );
                    continue;
                }
                let c_gt_d = c.simd_gt(d) & one;
                (c + d + c_gt_d).shr_arithmetic_const::<1>()
            }
            (Some(tail), None) => i32x8::from_slice_t(token, &tail[base..]),
            _ => av,
        };
        let top = match row_top {
            Some(t) => i32x8::from_slice_t(token, &t[base..]),
            None => av,
        };

        // smooth_tendency(top, av, next_avg)
        let dec_mask = top.simd_ge(av) & av.simd_ge(next_avg);
        let inc_mask = top.simd_le(av) & av.simd_le(next_avg);
        let active_mask = dec_mask | inc_mask;

        let diff_ab = a - b;
        if !active_mask.any_true() {
            let res_arr: &mut [i32; 8] = (&mut res[base..base + 8]).try_into().unwrap();
            diff_ab.store(res_arr);
            continue;
        }

        if top.abs().simd_gt(safe_in).any_true() || next_avg.abs().simd_gt(safe_in).any_true() {
            for i in 0..8 {
                let x = base + i;
                let t = row_top.map_or(avg[x], |r| r[x]);
                let na = match (row_next_a, row_next_b) {
                    (Some(c), Some(d)) => average_scalar(c[x], d[x]),
                    (Some(tail), None) => tail[x],
                    _ => avg[x],
                };
                res[x] = row_a[x]
                    .wrapping_sub(row_b[x])
                    .wrapping_sub(smooth_tendency_scalar(t, avg[x], na));
            }
            continue;
        }

        // Core numerator: 4*top - 3*next_avg - av ± 6 (guaranteed within ±FAST_DIV_MAX)
        let base_num = four * top - three * next_avg - av;
        let num_dec = base_num + six;
        let num_inc = -(base_num - six);

        // Decreasing branch: diff = num_dec / 12 (>= 0)
        let mut q_dec = (num_dec.max(zero).to_f32x8() * inv12).to_i32();
        let rem_dec = num_dec - q_dec * twelve;
        q_dec = q_dec + (rem_dec.simd_ge(twelve) & one) - (rem_dec.simd_lt(zero) & one);
        let two_ba = (top - av).shl_const::<1>();
        let two_an = (av - next_avg).shl_const::<1>();
        let q_dec_even = q_dec - (q_dec & one);
        let q_dec = i32x8::blend(q_dec_even.simd_gt(two_ba), two_ba + one, q_dec);
        let q_dec_even2 = q_dec + (q_dec & one);
        let q_dec = i32x8::blend(q_dec_even2.simd_gt(two_an), two_an, q_dec);

        // Increasing branch: diff = -(num_inc / 12) (<= 0)
        let mut q_inc_abs = (num_inc.max(zero).to_f32x8() * inv12).to_i32();
        let rem_inc = num_inc - q_inc_abs * twelve;
        q_inc_abs = q_inc_abs + (rem_inc.simd_ge(twelve) & one) - (rem_inc.simd_lt(zero) & one);
        let q_inc = zero - q_inc_abs;
        let q_inc_p = q_inc + (q_inc & one);
        let q_inc = i32x8::blend(q_inc_p.simd_lt(two_ba), two_ba - one, q_inc);
        let q_inc_m = q_inc - (q_inc & one);
        let q_inc = i32x8::blend(q_inc_m.simd_lt(two_an), two_an, q_inc);

        let tendency = i32x8::blend(dec_mask, q_dec, i32x8::blend(inc_mask, q_inc, zero));
        let out_res = diff_ab - tendency;
        let res_arr: &mut [i32; 8] = (&mut res[base..base + 8]).try_into().unwrap();
        out_res.store(res_arr);
    }

    // Scalar tail
    let tail_start = chunks * 8;
    if tail_start < w {
        fwd_v_squeeze_row_scalar(
            row_top.map(|r| &r[tail_start..]),
            &row_a[tail_start..],
            &row_b[tail_start..],
            row_next_a.map(|r| &r[tail_start..]),
            row_next_b.map(|r| &r[tail_start..]),
            &mut avg[tail_start..],
            &mut res[tail_start..],
        );
    }
}

/// Dispatching forward vertical squeeze for one pair of rows `(row_a, row_b)`.
///
/// Input samples must satisfy `|v| < 2^28` (`±268_435_456`).
#[inline]
pub fn fwd_v_squeeze_row(
    row_top: Option<&[i32]>,
    row_a: &[i32],
    row_b: &[i32],
    row_next_a: Option<&[i32]>,
    row_next_b: Option<&[i32]>,
    avg: &mut [i32],
    res: &mut [i32],
) {
    attuned!(fwd_v_squeeze_row_impl(
        row_top, row_a, row_b, row_next_a, row_next_b, avg, res
    ));
}

// ============================================================================
// Forward Horizontal Squeeze Row
// ============================================================================

/// Scalar forward horizontal squeeze for one row `src` of width `w`.
///
/// `avg` has length `w.div_ceil(2)`, `res` has length `w - avg.len()`.
/// Input samples must satisfy `|v| < 2^28` (`±268_435_456`).
pub fn fwd_h_squeeze_row_scalar(src: &[i32], avg: &mut [i32], res: &mut [i32]) {
    let w = src.len();
    let avg_w = w.div_ceil(2);
    let res_w = w - avg_w;
    debug_assert_eq!(avg.len(), avg_w);
    debug_assert_eq!(res.len(), res_w);

    for x in 0..res_w {
        let a = src[x * 2];
        let b = src[x * 2 + 1];
        debug_assert!(
            a.unsigned_abs() < SQUEEZE_INPUT_LIMIT && b.unsigned_abs() < SQUEEZE_INPUT_LIMIT,
            "fwd_h_squeeze_row input out of |v| < 2^28 range: a={a}, b={b}"
        );
        avg[x] = average_scalar(a, b);
    }
    if w & 1 != 0 {
        avg[avg_w - 1] = src[(avg_w - 1) * 2];
    }
    for x in 0..res_w {
        let a = src[x * 2];
        let b = src[x * 2 + 1];
        let av = avg[x];
        let next_avg = if x + 1 < avg_w { avg[x + 1] } else { av };
        let left = if x > 0 { src[x * 2 - 1] } else { av };
        let tendency = smooth_tendency_scalar(left, av, next_avg);
        res[x] = a.wrapping_sub(b).wrapping_sub(tendency);
    }
}

/// Vectorized forward horizontal squeeze for one row across V3 / NEON / WASM128 / scalar.
#[attune(_*_t, define(i32x8, f32x8))]
fn fwd_h_squeeze_row_impl(token: Token, src: &[i32], avg: &mut [i32], res: &mut [i32]) {
    let w = src.len();
    let avg_w = w.div_ceil(2);
    let res_w = w - avg_w;
    debug_assert_eq!(avg.len(), avg_w);
    debug_assert_eq!(res.len(), res_w);

    if res_w < 10 {
        fwd_h_squeeze_row_scalar(src, avg, res);
        return;
    }

    let one = i32x8::splat_t(token, 1);
    let zero = i32x8::zero_t(token);
    let three = i32x8::splat_t(token, 3);
    let four = i32x8::splat_t(token, 4);
    let six = i32x8::splat_t(token, 6);
    let twelve = i32x8::splat_t(token, 12);
    let inv12 = f32x8::splat_t(token, 1.0_f32 / 12.0_f32);
    let safe_in = i32x8::splat_t(token, SQUEEZE_SIMD_MAX);

    // Pass 1: compute all averages (deinterleave 8 pairs = 16 samples at a time)
    let avg_chunks = res_w / 8;
    for chunk in 0..avg_chunks {
        let x = chunk * 8;
        let s = &src[x * 2..x * 2 + 16];
        let a = i32x8::from_array_t(token, [s[0], s[2], s[4], s[6], s[8], s[10], s[12], s[14]]);
        let b = i32x8::from_array_t(token, [s[1], s[3], s[5], s[7], s[9], s[11], s[13], s[15]]);
        if a.abs().simd_gt(safe_in).any_true() || b.abs().simd_gt(safe_in).any_true() {
            for i in 0..8 {
                let xi = x + i;
                avg[xi] = average_scalar(src[xi * 2], src[xi * 2 + 1]);
            }
            continue;
        }
        let av = (a + b + (a.simd_gt(b) & one)).shr_arithmetic_const::<1>();
        let out: &mut [i32; 8] = (&mut avg[x..x + 8]).try_into().unwrap();
        av.store(out);
    }
    for x in (avg_chunks * 8)..res_w {
        avg[x] = average_scalar(src[x * 2], src[x * 2 + 1]);
    }
    if w & 1 != 0 {
        avg[avg_w - 1] = src[(avg_w - 1) * 2];
    }

    // Pass 2: compute residuals.
    // Handle x = 0 scalar (left = av).
    {
        let a = src[0];
        let b = src[1];
        let av = avg[0];
        let next_avg = if 1 < avg_w { avg[1] } else { av };
        res[0] = (a - b) - smooth_tendency_scalar(av, av, next_avg);
    }

    // Interior SIMD loop: x in 1..simd_end where x + 8 <= res_w and x + 8 < avg_w (so avg[x+1..x+9] is in bounds).
    let simd_limit = res_w.min(avg_w.saturating_sub(1));
    let mut x = 1usize;
    while x + 8 <= simd_limit {
        let s = &src[x * 2 - 1..x * 2 + 16]; // len 17: s[0]=left0, s[1]=a0, s[2]=b0=left1, ...
        let left = i32x8::from_array_t(token, [s[0], s[2], s[4], s[6], s[8], s[10], s[12], s[14]]);
        let a = i32x8::from_array_t(token, [s[1], s[3], s[5], s[7], s[9], s[11], s[13], s[15]]);
        let b = i32x8::from_array_t(token, [s[2], s[4], s[6], s[8], s[10], s[12], s[14], s[16]]);
        let av = i32x8::from_slice_t(token, &avg[x..]);
        let next_avg = i32x8::from_slice_t(token, &avg[x + 1..]);

        let dec_mask = left.simd_ge(av) & av.simd_ge(next_avg);
        let inc_mask = left.simd_le(av) & av.simd_le(next_avg);
        let active_mask = dec_mask | inc_mask;

        if a.abs().simd_gt(safe_in).any_true()
            || b.abs().simd_gt(safe_in).any_true()
            || left.abs().simd_gt(safe_in).any_true()
            || av.abs().simd_gt(safe_in).any_true()
            || next_avg.abs().simd_gt(safe_in).any_true()
        {
            for i in 0..8 {
                let xi = x + i;
                res[xi] =
                    src[xi * 2]
                        .wrapping_sub(src[xi * 2 + 1])
                        .wrapping_sub(smooth_tendency_scalar(
                            src[xi * 2 - 1],
                            avg[xi],
                            avg[xi + 1],
                        ));
            }
            x += 8;
            continue;
        }

        let diff_ab = a - b;

        if !active_mask.any_true() {
            let res_arr: &mut [i32; 8] = (&mut res[x..x + 8]).try_into().unwrap();
            diff_ab.store(res_arr);
            x += 8;
            continue;
        }

        let base_num = four * left - three * next_avg - av;
        let num_dec = base_num + six;
        let num_inc = -(base_num - six);

        let mut q_dec = (num_dec.max(zero).to_f32x8() * inv12).to_i32();
        let rem_dec = num_dec - q_dec * twelve;
        q_dec = q_dec + (rem_dec.simd_ge(twelve) & one) - (rem_dec.simd_lt(zero) & one);
        let two_ba = (left - av).shl_const::<1>();
        let two_an = (av - next_avg).shl_const::<1>();
        let q_dec_even = q_dec - (q_dec & one);
        let q_dec = i32x8::blend(q_dec_even.simd_gt(two_ba), two_ba + one, q_dec);
        let q_dec_even2 = q_dec + (q_dec & one);
        let q_dec = i32x8::blend(q_dec_even2.simd_gt(two_an), two_an, q_dec);

        let mut q_inc_abs = (num_inc.max(zero).to_f32x8() * inv12).to_i32();
        let rem_inc = num_inc - q_inc_abs * twelve;
        q_inc_abs = q_inc_abs + (rem_inc.simd_ge(twelve) & one) - (rem_inc.simd_lt(zero) & one);
        let q_inc = zero - q_inc_abs;
        let q_inc_p = q_inc + (q_inc & one);
        let q_inc = i32x8::blend(q_inc_p.simd_lt(two_ba), two_ba - one, q_inc);
        let q_inc_m = q_inc - (q_inc & one);
        let q_inc = i32x8::blend(q_inc_m.simd_lt(two_an), two_an, q_inc);

        let tendency = i32x8::blend(dec_mask, q_dec, i32x8::blend(inc_mask, q_inc, zero));
        let out_res = diff_ab - tendency;
        let res_arr: &mut [i32; 8] = (&mut res[x..x + 8]).try_into().unwrap();
        out_res.store(res_arr);
        x += 8;
    }

    // Scalar tail
    while x < res_w {
        let a = src[x * 2];
        let b = src[x * 2 + 1];
        let av = avg[x];
        let next_avg = if x + 1 < avg_w { avg[x + 1] } else { av };
        let left = src[x * 2 - 1];
        res[x] = (a - b) - smooth_tendency_scalar(left, av, next_avg);
        x += 1;
    }
}

/// Dispatching forward horizontal squeeze for one row.
#[inline]
pub fn fwd_h_squeeze_row(src: &[i32], avg: &mut [i32], res: &mut [i32]) {
    attuned!(fwd_h_squeeze_row_impl(src, avg, res));
}

// ============================================================================
// Deadzone Quantization (in-place to multiples of q)
// ============================================================================

/// Scalar deadzone quantization of `data` in-place to exact multiples of `q`.
///
/// For each element `v`:
/// - If `|v| < deadzone_thresh`: set to `0`.
/// - Otherwise: `k = (|v| + round_add) / q`, `v = sign(v) * k * q`.
///
/// When `deadzone_thresh == (q + 1) / 2` and `round_add == q / 2`, this is
/// identical to libjxl's `QuantizeChannel` nearest-multiple rounding.
pub fn quantize_deadzone_i32_scalar(
    data: &mut [i32],
    q: i32,
    deadzone_thresh: i32,
    round_add: i32,
) {
    if q <= 1 {
        return;
    }
    for val in data.iter_mut() {
        let v = *val;
        let ax = v.unsigned_abs();
        if ax < deadzone_thresh.max(0) as u32 {
            *val = 0;
        } else {
            let radd = round_add.max(0) as u64;
            let q64 = q as u64;
            let k = (ax as u64 + radd) / q64;
            let mag = k.saturating_mul(q64);
            *val = if v < 0 {
                let limit = (i32::MIN as i64).unsigned_abs();
                let clamped = mag.min(limit - (limit % q64));
                (-(clamped as i64)) as i32
            } else {
                let limit = i32::MAX as u64;
                let clamped = mag.min(limit - (limit % q64));
                clamped as i32
            };
        }
    }
}

/// Vectorized deadzone quantization across V3 / NEON / WASM128 / scalar.
#[attune(_*_t, define(i32x8, f32x8))]
fn quantize_deadzone_i32_impl(
    token: Token,
    data: &mut [i32],
    q: i32,
    deadzone_thresh: i32,
    round_add: i32,
) {
    if q <= 1 {
        return;
    }
    if deadzone_thresh < 0 || !(0..FAST_DIV_MAX).contains(&round_add) || q >= FAST_DIV_MAX {
        quantize_deadzone_i32_scalar(data, q, deadzone_thresh, round_add);
        return;
    }
    let zero = i32x8::zero_t(token);
    let one = i32x8::splat_t(token, 1);
    let q_v = i32x8::splat_t(token, q);
    let dz_v = i32x8::splat_t(token, deadzone_thresh);
    let radd_v = i32x8::splat_t(token, round_add);
    let inv_q = f32x8::splat_t(token, 1.0_f32 / (q as f32));
    // Check `ax > FAST_DIV_MAX - round_add` BEFORE `ax + radd_v` so large inputs
    // like `i32::MAX` can never wrap negative and bypass the scalar fallback.
    let safe_ax_lim = i32x8::splat_t(token, FAST_DIV_MAX - round_add);
    let min_v = i32x8::splat_t(token, i32::MIN);

    let (chunks, tail) = i32x8::partition_slice_mut_t(token, data);
    for chunk in chunks {
        let v = i32x8::load_t(token, chunk);
        let ax = v.abs();
        if ax.simd_gt(safe_ax_lim).any_true() || v.simd_eq(min_v).any_true() {
            quantize_deadzone_i32_scalar(chunk, q, deadzone_thresh, round_add);
            continue;
        }
        let num = ax + radd_v;
        let mut k = (num.to_f32x8() * inv_q).to_i32();
        let rem = num - k * q_v;
        k = k + (rem.simd_ge(q_v) & one) - (rem.simd_lt(zero) & one);
        let keep = ax.simd_ge(dz_v);
        let mag = i32x8::blend(keep, k * q_v, zero);
        let out = i32x8::blend(v.simd_lt(zero), zero - mag, mag);
        out.store(chunk);
    }
    if !tail.is_empty() {
        quantize_deadzone_i32_scalar(tail, q, deadzone_thresh, round_add);
    }
}

/// Dispatching deadzone quantization of `data` in-place to exact multiples of `q`.
#[inline]
pub fn quantize_deadzone_i32(data: &mut [i32], q: i32, deadzone_thresh: i32, round_add: i32) {
    if q <= 1 {
        return;
    }
    attuned!(quantize_deadzone_i32_impl(
        data,
        q,
        deadzone_thresh,
        round_add
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn pseudo_data(len: usize, seed: u64, range: i32) -> Vec<i32> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = ((x >> 33) as i32) % (2 * range + 1);
                v - range
            })
            .collect()
    }

    #[test]
    fn fwd_h_squeeze_row_matches_scalar_exact() {
        for &w in &[
            1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127, 256, 257, 513,
        ] {
            for &range in &[255, 65535, 500_000, 10_000_000, 200_000_000] {
                let src = pseudo_data(w, (w as u64) * 31 + range as u64, range);
                let avg_w = w.div_ceil(2);
                let res_w = w - avg_w;
                let mut avg_ref = vec![0i32; avg_w];
                let mut res_ref = vec![0i32; res_w];
                let mut avg_got = vec![0i32; avg_w];
                let mut res_got = vec![0i32; res_w];
                fwd_h_squeeze_row_scalar(&src, &mut avg_ref, &mut res_ref);
                fwd_h_squeeze_row(&src, &mut avg_got, &mut res_got);
                assert_eq!(avg_got, avg_ref, "avg mismatch w={w} range={range}");
                assert_eq!(res_got, res_ref, "res mismatch w={w} range={range}");
            }
        }
    }

    #[test]
    fn fwd_v_squeeze_row_matches_scalar_exact() {
        for &w in &[1, 2, 7, 8, 15, 16, 33, 129, 256] {
            for &range in &[255, 65535, 500_000, 10_000_000, 200_000_000] {
                let top = pseudo_data(w, 101 + w as u64, range);
                let a = pseudo_data(w, 202 + w as u64, range);
                let b = pseudo_data(w, 303 + w as u64, range);
                let c = pseudo_data(w, 404 + w as u64, range);
                let d = pseudo_data(w, 505 + w as u64, range);
                for top_opt in [None, Some(top.as_slice())] {
                    for next_opt in [
                        (None, None),
                        (Some(c.as_slice()), None),
                        (Some(c.as_slice()), Some(d.as_slice())),
                    ] {
                        let mut avg_ref = vec![0i32; w];
                        let mut res_ref = vec![0i32; w];
                        let mut avg_got = vec![0i32; w];
                        let mut res_got = vec![0i32; w];
                        fwd_v_squeeze_row_scalar(
                            top_opt,
                            &a,
                            &b,
                            next_opt.0,
                            next_opt.1,
                            &mut avg_ref,
                            &mut res_ref,
                        );
                        fwd_v_squeeze_row(
                            top_opt,
                            &a,
                            &b,
                            next_opt.0,
                            next_opt.1,
                            &mut avg_got,
                            &mut res_got,
                        );
                        assert_eq!(avg_got, avg_ref, "v avg mismatch w={w} range={range}");
                        assert_eq!(res_got, res_ref, "v res mismatch w={w} range={range}");
                    }
                }
            }
        }
    }

    #[test]
    fn quantize_deadzone_matches_scalar_exact() {
        for &len in &[0, 1, 7, 8, 9, 31, 64, 259] {
            for &q in &[1, 2, 3, 7, 13, 64, 245, 1024, 4096] {
                for &dz_num in &[50, 65, 80] {
                    let dz = ((q as f32 * dz_num as f32 / 100.0) as i32).max(1);
                    let radd = q / 2;
                    let mut ref_buf = pseudo_data(len, (len * 17 + q as usize) as u64, 100_000);
                    let mut got_buf = ref_buf.clone();
                    quantize_deadzone_i32_scalar(&mut ref_buf, q, dz, radd);
                    quantize_deadzone_i32(&mut got_buf, q, dz, radd);
                    assert_eq!(got_buf, ref_buf, "quant mismatch len={len} q={q} dz={dz}");
                }
            }
        }
        // Extreme i32 boundary parity (including i32::MIN, i32::MAX, near-FAST_DIV_MAX).
        let extreme = vec![
            i32::MIN,
            i32::MIN + 1,
            i32::MIN + 99,
            -(1 << 28),
            -(FAST_DIV_MAX + 5),
            -FAST_DIV_MAX,
            0,
            FAST_DIV_MAX - 1,
            FAST_DIV_MAX,
            FAST_DIV_MAX + 5,
            1 << 28,
            i32::MAX - 99,
            i32::MAX - 1,
            i32::MAX,
            42,
            -42,
        ];
        for &q in &[2, 3, 7, 100, 4096] {
            let mut ref_buf = extreme.clone();
            let mut got_buf = extreme.clone();
            quantize_deadzone_i32_scalar(&mut ref_buf, q, q / 2, q / 2);
            quantize_deadzone_i32(&mut got_buf, q, q / 2, q / 2);
            assert_eq!(got_buf, ref_buf, "extreme quant mismatch q={q}");
        }
    }
}
