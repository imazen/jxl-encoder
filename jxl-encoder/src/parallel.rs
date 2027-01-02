// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Parallel execution abstraction.
//!
//! When the `parallel` feature is enabled, uses rayon for parallel iteration.
//! Otherwise falls back to sequential iteration. This module provides a single
//! abstraction (`parallel_map`, `parallel_chunks_mut`, etc.) so callers don't
//! need `#[cfg]` blocks — and routes all rayon calls through a single
//! non-generic `join_context_dyn` / `install_dyn` entry point so LLVM does not
//! monomorphize `rayon_core::join::join_context`, `rayon_core::registry::in_worker`,
//! and `rayon::iter::plumbing::bridge_producer_consumer` for every call site.

use crate::error::Result;
#[cfg(feature = "parallel")]
use core::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "parallel")]
use std::sync::{Mutex, PoisonError};

/// Single non-generic entry point into `rayon::join_context`.
///
/// Every parallel helper in this crate divides work using this single
/// monomorphization rather than instantiating per-closure copies of rayon's
/// work-stealing bridge and collector machinery.
#[cfg(feature = "parallel")]
#[inline(never)]
fn join_context_dyn(a: &mut (dyn FnMut(bool) + Send), b: &mut (dyn FnMut(bool) + Send)) {
    rayon::join_context(|ctx| a(ctx.migrated()), |ctx| b(ctx.migrated()));
}

/// Single non-generic two-way join with sequential fallback when only one
/// thread is available. Callers pass their closures once (avoiding compiling
/// duplicate sequential + parallel copies of every closure body).
#[cfg(feature = "parallel")]
#[inline(never)]
fn join_once_dyn(a: &mut (dyn FnMut() + Send), b: &mut (dyn FnMut() + Send)) {
    if effective_threads() <= 1 {
        a();
        b();
    } else {
        join_context_dyn(&mut |_| a(), &mut |_| b());
    }
}

/// Single non-generic entry point into `rayon::ThreadPool::install`.
#[cfg(feature = "parallel")]
#[inline(never)]
fn install_dyn(pool: &rayon::ThreadPool, f: &mut (dyn FnMut() + Send)) {
    pool.install(f);
}

/// Run `f` inside `pool` without monomorphizing `rayon::ThreadPool::install`
/// per closure.
#[cfg(feature = "parallel")]
pub(crate) fn install_in_pool<T, F>(pool: &rayon::ThreadPool, f: F) -> T
where
    T: Send,
    F: FnOnce() -> T + Send,
{
    let mut f = Some(f);
    let mut out = None;
    let mut run = || {
        if let Some(func) = f.take() {
            out = Some(func());
        }
    };
    install_dyn(pool, &mut run);
    out.unwrap()
}

/// Worker-pool width the `parallel` feature will actually use — 1 when
/// the feature is off. Perf-dispatch signal (e.g. the dedup dispatch
/// trades a parallel sort pass against sequential root-learn rows);
/// do NOT branch output-affecting logic on it, with ONE sanctioned
/// exception: the owner-approved `SectionedTrees::Auto` policy
/// (`modular::frame::auto_tree_mode`, 2026-08-19) deliberately keys the
/// lossless e<=7 tree mode on the configured encode width.
#[cfg(feature = "parallel")]
pub fn effective_threads() -> usize {
    rayon::current_num_threads().max(1)
}
#[cfg(not(feature = "parallel"))]
pub fn effective_threads() -> usize {
    1
}

/// Non-generic first-error latch shared across `parallel_map_result*`
/// monomorphizations so `Mutex`/`PoisonError` machinery is emitted once.
#[cfg(feature = "parallel")]
struct FirstError {
    failed: AtomicBool,
    err: Mutex<Option<(usize, crate::error::Error)>>,
}

#[cfg(feature = "parallel")]
impl FirstError {
    #[inline(never)]
    fn new() -> Self {
        Self {
            failed: AtomicBool::new(false),
            err: Mutex::new(None),
        }
    }

    #[inline(never)]
    fn record(&self, start: usize, e: crate::error::Error) {
        self.failed.store(true, Ordering::Relaxed);
        let mut guard = self.err.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.as_ref().is_none_or(|(prev, _)| start < *prev) {
            *guard = Some((start, e));
        }
    }

    #[inline(never)]
    fn into_error(self) -> Option<crate::error::Error> {
        self.err
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
            .map(|(_, e)| e)
    }
}

#[cfg(feature = "parallel")]
type ChunkMapFn<'a, T> = &'a (dyn Fn(usize, usize) -> Vec<T> + Sync);
#[cfg(feature = "parallel")]
type ResultChunkFn<'a, T> = &'a (dyn Fn(usize, usize, &AtomicBool) -> Result<Vec<T>> + Sync);
#[cfg(feature = "parallel")]
type Chunks3Fn<'a, T> = &'a (dyn Fn(usize, &mut [T], &mut [T], &mut [T]) + Sync);
#[cfg(feature = "parallel")]
type ZipChunksFn<'a, A, B> = &'a (dyn Fn(usize, &mut [A], &[B]) + Sync);
#[cfg(feature = "parallel")]
type ZipChunksMutFn<'a, A, B> = &'a (dyn Fn(usize, &mut [A], &mut [B]) + Sync);

#[cfg(feature = "parallel")]
#[inline(never)]
fn par_collect_chunks<T: Send>(
    start: usize,
    end: usize,
    min_len: usize,
    splits: usize,
    threads: usize,
    f: ChunkMapFn<'_, T>,
) -> Vec<Vec<T>> {
    let len = end - start;
    if len <= min_len || splits == 0 {
        return alloc::vec![f(start, end)];
    }
    let mid = start + len / 2;
    let next_splits = splits / 2;
    let mut left_chunks = Vec::new();
    let mut right_chunks = Vec::new();
    {
        let l_slot = &mut left_chunks;
        let r_slot = &mut right_chunks;
        let mut left = |migrated: bool| {
            let s = if migrated { threads } else { next_splits };
            *l_slot = par_collect_chunks(start, mid, min_len, s, threads, f);
        };
        let mut right = |migrated: bool| {
            let s = if migrated { threads } else { next_splits };
            *r_slot = par_collect_chunks(mid, end, min_len, s, threads, f);
        };
        join_context_dyn(&mut left, &mut right);
    }
    left_chunks.append(&mut right_chunks);
    left_chunks
}

#[cfg(feature = "parallel")]
#[inline(never)]
fn collect_chunks_dyn<T: Send>(n: usize, min_len: usize, f: ChunkMapFn<'_, T>) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    let threads = effective_threads();
    if n <= min_len || threads <= 1 {
        return f(0, n);
    }
    let mut chunks = par_collect_chunks(0, n, min_len, threads, threads, f);
    if chunks.len() == 1 {
        return chunks.pop().unwrap();
    }
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for chunk in &mut chunks {
        out.append(chunk);
    }
    out
}

#[cfg(feature = "parallel")]
#[inline(never)]
fn collect_result_chunks_dyn<T: Send>(n: usize, f: ResultChunkFn<'_, T>) -> Result<Vec<T>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let first_err = FirstError::new();
    let out = collect_chunks_dyn(n, 1, &|start, end| {
        if first_err.failed.load(Ordering::Relaxed) {
            return Vec::new();
        }
        match f(start, end, &first_err.failed) {
            Ok(v) => v,
            Err(e) => {
                first_err.record(start, e);
                Vec::new()
            }
        }
    });
    if let Some(e) = first_err.into_error() {
        return Err(e);
    }
    Ok(out)
}

/// Map `f` over `0..n`, collecting results in index order.
///
/// Uses rayon work-stealing when the `parallel` feature is enabled,
/// otherwise uses sequential `(0..n).map(f).collect()`.
#[cfg(feature = "parallel")]
pub fn parallel_map<T, F>(n: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Send + Sync,
{
    collect_chunks_dyn(n, 1, &|start, end| {
        let mut out = Vec::with_capacity(end - start);
        for i in start..end {
            out.push(f(i));
        }
        out
    })
}

/// Map `f` over `0..n`, collecting results in index order (sequential fallback).
#[cfg(not(feature = "parallel"))]
pub fn parallel_map<T, F>(n: usize, f: F) -> Vec<T>
where
    F: Fn(usize) -> T,
{
    (0..n).map(f).collect()
}

/// Map `f` over `0..n` with an explicit upper bound `max_parallel` on concurrent workers.
///
/// Runs sequentially when `max_parallel <= 1 || n <= 1` (or when `parallel` is disabled),
/// uses the ambient rayon pool with zero overhead when `max_parallel >= current_num_threads()`,
/// and otherwise runs inside a bounded `max_parallel`-thread rayon pool to cap peak memory.
#[cfg(feature = "parallel")]
#[cfg(all(
    feature = "std",
    feature = "ssim2-loop",
    feature = "__internal_recon_hook"
))]
pub fn parallel_map_bounded<T, F>(n: usize, max_parallel: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Send + Sync,
{
    if max_parallel <= 1 || n <= 1 {
        return collect_chunks_dyn(n, n.max(1), &|start, end| {
            let mut out = Vec::with_capacity(end - start);
            for i in start..end {
                out.push(f(i));
            }
            out
        });
    }
    if max_parallel >= rayon::current_num_threads() {
        return parallel_map(n, f);
    }
    if let Ok(pool) = rayon::ThreadPoolBuilder::new()
        .num_threads(max_parallel)
        .build()
    {
        install_in_pool(&pool, || parallel_map(n, f))
    } else {
        collect_chunks_dyn(n, n.max(1), &|start, end| {
            let mut out = Vec::with_capacity(end - start);
            for i in start..end {
                out.push(f(i));
            }
            out
        })
    }
}

/// Sequential fallback for [`parallel_map_bounded`].
#[cfg(not(feature = "parallel"))]
#[cfg(all(
    feature = "std",
    feature = "ssim2-loop",
    feature = "__internal_recon_hook"
))]
pub fn parallel_map_bounded<T, F>(n: usize, _max_parallel: usize, f: F) -> Vec<T>
where
    F: Fn(usize) -> T,
{
    (0..n).map(f).collect()
}

/// Like [`parallel_map`], but `f` also receives a `&mut` scratch value built
/// by `init`. Scratch is created once per work-stealing leaf chunk rather
/// than once per item, so hot loops can reuse heap buffers instead of
/// allocating inside the closure.
///
/// `init` may be invoked more than once per worker — treat the scratch as
/// reusable storage, not per-worker identity. `f` must not rely on scratch
/// contents persisting meaningfully across items beyond capacity reuse (the
/// values it contains after an item are whatever the previous item left).
#[cfg(feature = "parallel")]
pub fn parallel_map_with_scratch<T, S, I, F>(n: usize, init: I, f: F) -> Vec<T>
where
    T: Send,
    S: Send,
    I: Fn() -> S + Send + Sync,
    F: Fn(&mut S, usize) -> T + Send + Sync,
{
    collect_chunks_dyn(n, 1, &|start, end| {
        let mut scratch = init();
        let mut out = Vec::with_capacity(end - start);
        for i in start..end {
            out.push(f(&mut scratch, i));
        }
        out
    })
}

/// Sequential fallback for [`parallel_map_with_scratch`]: one scratch value
/// reused across all items.
#[cfg(not(feature = "parallel"))]
pub fn parallel_map_with_scratch<T, S, I, F>(n: usize, init: I, f: F) -> Vec<T>
where
    I: Fn() -> S,
    F: Fn(&mut S, usize) -> T,
{
    let mut scratch = init();
    (0..n).map(|i| f(&mut scratch, i)).collect()
}

#[cfg(feature = "parallel")]
#[inline(never)]
fn par_chunks_mut_rec<T: Send>(
    buf: &mut [T],
    chunk: usize,
    base_idx: usize,
    n_chunks: usize,
    splits: usize,
    threads: usize,
    f: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    if n_chunks <= 1 || splits == 0 {
        for (local_i, c) in buf.chunks_mut(chunk).enumerate() {
            f(base_idx + local_i, c);
        }
        return;
    }
    let mid = n_chunks / 2;
    let (left_buf, right_buf) = buf.split_at_mut(mid * chunk);
    let next_splits = splits / 2;
    let mut left = |migrated: bool| {
        let s = if migrated { threads } else { next_splits };
        par_chunks_mut_rec(left_buf, chunk, base_idx, mid, s, threads, f);
    };
    let mut right = |migrated: bool| {
        let s = if migrated { threads } else { next_splits };
        par_chunks_mut_rec(
            right_buf,
            chunk,
            base_idx + mid,
            n_chunks - mid,
            s,
            threads,
            f,
        );
    };
    join_context_dyn(&mut left, &mut right);
}

#[cfg(feature = "parallel")]
#[inline(never)]
fn parallel_chunks_mut_dyn<T: Send>(
    buf: &mut [T],
    chunk: usize,
    f: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    assert!(chunk > 0, "chunk size must be non-zero");
    let n_chunks = buf.len().div_ceil(chunk);
    let threads = effective_threads();
    let splits = if threads <= 1 { 0 } else { threads };
    par_chunks_mut_rec(buf, chunk, 0, n_chunks, splits, threads, f);
}

/// Apply `f` to each disjoint `chunk`-element mutable partition of `buf`.
/// `f` receives `(chunk_index, &mut [T])`; the last chunk may be short.
/// Parallel via work-stealing when enabled, sequential otherwise.
#[cfg(feature = "parallel")]
pub fn parallel_chunks_mut<T, F>(buf: &mut [T], chunk: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Send + Sync,
{
    parallel_chunks_mut_dyn(buf, chunk, &f);
}

/// Sequential fallback for [`parallel_chunks_mut`].
#[cfg(not(feature = "parallel"))]
pub fn parallel_chunks_mut<T, F>(buf: &mut [T], chunk: usize, f: F)
where
    F: Fn(usize, &mut [T]),
{
    buf.chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c));
}

#[cfg(feature = "parallel")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn par_chunks3_mut_rec<T: Send>(
    b0: &mut [T],
    b1: &mut [T],
    b2: &mut [T],
    chunk: usize,
    base_idx: usize,
    n_chunks: usize,
    splits: usize,
    threads: usize,
    f: Chunks3Fn<'_, T>,
) {
    if n_chunks <= 1 || splits == 0 {
        for (local_i, ((c0, c1), c2)) in b0
            .chunks_mut(chunk)
            .zip(b1.chunks_mut(chunk))
            .zip(b2.chunks_mut(chunk))
            .take(n_chunks)
            .enumerate()
        {
            f(base_idx + local_i, c0, c1, c2);
        }
        return;
    }
    let mid = n_chunks / 2;
    let split = mid * chunk;
    let (l0, r0) = b0.split_at_mut(split);
    let (l1, r1) = b1.split_at_mut(split);
    let (l2, r2) = b2.split_at_mut(split);
    let next_splits = splits / 2;
    let mut left = |migrated: bool| {
        let s = if migrated { threads } else { next_splits };
        par_chunks3_mut_rec(l0, l1, l2, chunk, base_idx, mid, s, threads, f);
    };
    let mut right = |migrated: bool| {
        let s = if migrated { threads } else { next_splits };
        par_chunks3_mut_rec(
            r0,
            r1,
            r2,
            chunk,
            base_idx + mid,
            n_chunks - mid,
            s,
            threads,
            f,
        );
    };
    join_context_dyn(&mut left, &mut right);
}

#[cfg(feature = "parallel")]
#[inline(never)]
fn parallel_chunks3_mut_dyn<T: Send>(
    b0: &mut [T],
    b1: &mut [T],
    b2: &mut [T],
    chunk: usize,
    f: Chunks3Fn<'_, T>,
) {
    assert!(chunk > 0, "chunk size must be non-zero");
    let n_chunks = b0
        .len()
        .div_ceil(chunk)
        .min(b1.len().div_ceil(chunk))
        .min(b2.len().div_ceil(chunk));
    let threads = effective_threads();
    let splits = if threads <= 1 { 0 } else { threads };
    par_chunks3_mut_rec(b0, b1, b2, chunk, 0, n_chunks, splits, threads, f);
}

/// Apply `f` to matching `chunk`-element mutable partitions of three slices
/// (`b0`, `b1`, `b2`) without collecting intermediate slice vectors.
#[cfg(feature = "parallel")]
pub(crate) fn parallel_chunks3_mut<T, F>(
    b0: &mut [T],
    b1: &mut [T],
    b2: &mut [T],
    chunk: usize,
    f: F,
) where
    T: Send,
    F: Fn(usize, &mut [T], &mut [T], &mut [T]) + Send + Sync,
{
    parallel_chunks3_mut_dyn(b0, b1, b2, chunk, &f);
}

/// Sequential fallback for [`parallel_chunks3_mut`].
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub(crate) fn parallel_chunks3_mut<T, F>(
    b0: &mut [T],
    b1: &mut [T],
    b2: &mut [T],
    chunk: usize,
    f: F,
) where
    F: Fn(usize, &mut [T], &mut [T], &mut [T]),
{
    for (i, ((c0, c1), c2)) in b0
        .chunks_mut(chunk)
        .zip(b1.chunks_mut(chunk))
        .zip(b2.chunks_mut(chunk))
        .enumerate()
    {
        f(i, c0, c1, c2);
    }
}

#[cfg(feature = "parallel")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn par_zip_chunks_mut_rec<A: Send, B: Sync>(
    a: &mut [A],
    chunk_a: usize,
    b: &[B],
    chunk_b: usize,
    base_idx: usize,
    n_chunks: usize,
    splits: usize,
    threads: usize,
    f: ZipChunksFn<'_, A, B>,
) {
    if n_chunks <= 1 || splits == 0 {
        for (local_i, (ca, cb)) in a
            .chunks_mut(chunk_a)
            .zip(b.chunks(chunk_b))
            .take(n_chunks)
            .enumerate()
        {
            f(base_idx + local_i, ca, cb);
        }
        return;
    }
    let mid = n_chunks / 2;
    let (la, ra) = a.split_at_mut(mid * chunk_a);
    let (lb, rb) = b.split_at(mid * chunk_b);
    let next_splits = splits / 2;
    let mut left = |migrated: bool| {
        let s = if migrated { threads } else { next_splits };
        par_zip_chunks_mut_rec(la, chunk_a, lb, chunk_b, base_idx, mid, s, threads, f);
    };
    let mut right = |migrated: bool| {
        let s = if migrated { threads } else { next_splits };
        par_zip_chunks_mut_rec(
            ra,
            chunk_a,
            rb,
            chunk_b,
            base_idx + mid,
            n_chunks - mid,
            s,
            threads,
            f,
        );
    };
    join_context_dyn(&mut left, &mut right);
}

#[cfg(feature = "parallel")]
#[inline(never)]
fn parallel_zip_chunks_mut_dyn<A: Send, B: Sync>(
    a: &mut [A],
    chunk_a: usize,
    b: &[B],
    chunk_b: usize,
    f: ZipChunksFn<'_, A, B>,
) {
    assert!(chunk_a > 0 && chunk_b > 0, "chunk size must be non-zero");
    let n_chunks = a.len().div_ceil(chunk_a).min(b.len().div_ceil(chunk_b));
    let threads = effective_threads();
    let splits = if threads <= 1 { 0 } else { threads };
    par_zip_chunks_mut_rec(a, chunk_a, b, chunk_b, 0, n_chunks, splits, threads, f);
}

/// Apply `f` to zipped mutable chunks of `a` and immutable chunks of `b`.
#[cfg(feature = "parallel")]
pub(crate) fn parallel_zip_chunks_mut<A, B, F>(
    a: &mut [A],
    chunk_a: usize,
    b: &[B],
    chunk_b: usize,
    f: F,
) where
    A: Send,
    B: Sync,
    F: Fn(usize, &mut [A], &[B]) + Send + Sync,
{
    parallel_zip_chunks_mut_dyn(a, chunk_a, b, chunk_b, &f);
}

#[cfg(feature = "parallel")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn par_zip_chunks_mut_mut_rec<A: Send, B: Send>(
    a: &mut [A],
    chunk_a: usize,
    b: &mut [B],
    chunk_b: usize,
    base_idx: usize,
    n_chunks: usize,
    splits: usize,
    threads: usize,
    f: ZipChunksMutFn<'_, A, B>,
) {
    if n_chunks <= 1 || splits == 0 {
        for (local_i, (ca, cb)) in a
            .chunks_mut(chunk_a)
            .zip(b.chunks_mut(chunk_b))
            .take(n_chunks)
            .enumerate()
        {
            f(base_idx + local_i, ca, cb);
        }
        return;
    }
    let mid = n_chunks / 2;
    let (la, ra) = a.split_at_mut(mid * chunk_a);
    let (lb, rb) = b.split_at_mut(mid * chunk_b);
    let next_splits = splits / 2;
    let mut left = |migrated: bool| {
        let s = if migrated { threads } else { next_splits };
        par_zip_chunks_mut_mut_rec(la, chunk_a, lb, chunk_b, base_idx, mid, s, threads, f);
    };
    let mut right = |migrated: bool| {
        let s = if migrated { threads } else { next_splits };
        par_zip_chunks_mut_mut_rec(
            ra,
            chunk_a,
            rb,
            chunk_b,
            base_idx + mid,
            n_chunks - mid,
            s,
            threads,
            f,
        );
    };
    join_context_dyn(&mut left, &mut right);
}

#[cfg(feature = "parallel")]
#[inline(never)]
fn parallel_zip_chunks_mut_mut_dyn<A: Send, B: Send>(
    a: &mut [A],
    chunk_a: usize,
    b: &mut [B],
    chunk_b: usize,
    f: ZipChunksMutFn<'_, A, B>,
) {
    assert!(chunk_a > 0 && chunk_b > 0, "chunk size must be non-zero");
    let n_chunks = a.len().div_ceil(chunk_a).min(b.len().div_ceil(chunk_b));
    let threads = effective_threads();
    let splits = if threads <= 1 { 0 } else { threads };
    par_zip_chunks_mut_mut_rec(a, chunk_a, b, chunk_b, 0, n_chunks, splits, threads, f);
}

/// Apply `f` to zipped mutable chunks of `a` and `b`.
#[cfg(feature = "parallel")]
pub(crate) fn parallel_zip_chunks_mut_mut<A, B, F>(
    a: &mut [A],
    chunk_a: usize,
    b: &mut [B],
    chunk_b: usize,
    f: F,
) where
    A: Send,
    B: Send,
    F: Fn(usize, &mut [A], &mut [B]) + Send + Sync,
{
    parallel_zip_chunks_mut_mut_dyn(a, chunk_a, b, chunk_b, &f);
}

#[cfg(feature = "parallel")]
#[inline(never)]
fn par_slice_mut_chunks_rec<T: Send>(
    slice: &mut [T],
    splits: usize,
    threads: usize,
    f: &(dyn Fn(&mut [T]) + Sync),
) {
    if slice.len() <= 1 || splits == 0 {
        f(slice);
        return;
    }
    let mid = slice.len() / 2;
    let (left_slice, right_slice) = slice.split_at_mut(mid);
    let next_splits = splits / 2;
    let mut left = |migrated: bool| {
        let s = if migrated { threads } else { next_splits };
        par_slice_mut_chunks_rec(left_slice, s, threads, f);
    };
    let mut right = |migrated: bool| {
        let s = if migrated { threads } else { next_splits };
        par_slice_mut_chunks_rec(right_slice, s, threads, f);
    };
    join_context_dyn(&mut left, &mut right);
}

#[cfg(feature = "parallel")]
#[inline(never)]
fn parallel_slice_mut_chunks_dyn<T: Send>(slice: &mut [T], f: &(dyn Fn(&mut [T]) + Sync)) {
    if slice.is_empty() {
        return;
    }
    let threads = effective_threads();
    let splits = if threads <= 1 { 0 } else { threads };
    par_slice_mut_chunks_rec(slice, splits, threads, f);
}

/// Partition `slice` into work-stealing mutable sub-slices and invoke `f` on
/// each leaf sub-slice. Callers can allocate per-leaf scratch inside `f` to
/// reuse across all items in the sub-slice.
#[cfg(feature = "parallel")]
pub(crate) fn parallel_slice_mut_chunks<T, F>(slice: &mut [T], f: F)
where
    T: Send,
    F: Fn(&mut [T]) + Send + Sync,
{
    parallel_slice_mut_chunks_dyn(slice, &f);
}

/// Sequential fallback for [`parallel_slice_mut_chunks`].
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub(crate) fn parallel_slice_mut_chunks<T, F>(slice: &mut [T], f: F)
where
    F: Fn(&mut [T]),
{
    if !slice.is_empty() {
        f(slice);
    }
}

/// Map `f` over `0..n`, collecting results in index order. Falls back to
/// serial execution when `n < min_parallel_n`, even with `parallel` enabled.
///
/// W44-89: small-image guard helper. Initially added to gate the AC-group
/// parallel xform fan-out on small inputs (W44-88 had reported a
/// `terminal.png` 1.75 MP regression at e3). Paired interleaved A/B
/// benchmark (`benchmarks/parallel_xform_guard_AB_2026-05-19.tsv`) showed
/// the regression is NOT reproducible on stable measurements — parallel
/// xform reliably beats serial at 35 AC groups (1.72× speedup, 15.8 ms
/// saved). Helper kept for future use if a real small-input regression
/// appears in another hot loop; not currently wired into any call site.
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn parallel_map_min<T, F>(n: usize, min_parallel_n: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Send + Sync,
{
    let min_len = if n < min_parallel_n { n.max(1) } else { 1 };
    collect_chunks_dyn(n, min_len, &|start, end| {
        let mut out = Vec::with_capacity(end - start);
        for i in start..end {
            out.push(f(i));
        }
        out
    })
}

/// Sequential fallback for [`parallel_map_min`].
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn parallel_map_min<T, F>(n: usize, _min_parallel_n: usize, f: F) -> Vec<T>
where
    F: Fn(usize) -> T,
{
    (0..n).map(f).collect()
}

/// Map `f` over `0..n`, collecting results in index order, but force rayon
/// to keep at least `min_chunk` consecutive items per task. Useful when
/// per-item work is small (~1-50 μs) so the rayon scheduling overhead
/// (~1-3 μs per task) becomes a significant fraction of total work — by
/// keeping `min_chunk` items batched per task, the per-task overhead is
/// amortized over more useful work.
///
/// W44-phase3-B3-RAYON-1: introduced for a B2-ranked perf hypothesis — batch
/// the DC tree per-property fan-out in
/// [`crate::vardct::dc_tree_learn::find_best_split_variable`] /
/// `_incremental` to amortize rayon scheduling overhead. The hypothesis was
/// FALSIFIED by measurement (4-cell × 7-iter paired bench
/// `benchmarks/w44_phase3_b3_rayon_1_dc_tree_batch_2026-05-23.tsv`): at 8
/// threads, 14 fine-grained tasks already saturate the worker pool in two
/// waves (~7 per wave), while 2 chunked tasks of 7 leave 6 workers idle —
/// the parallelism loss (8-12 pp) overwhelms the per-task overhead recovery
/// (~3 pp). All 4 test cells regressed 4-11 % wall at 8 threads. The helper
/// is kept as future scaffolding (matching the W44-89 `parallel_map_min`
/// pattern — helper added, never wired, retained for future investigations
/// where the trade-off goes the other way; see the Section F row
/// "W44-phase3-B3-RAYON-1 RULED OUT" in `docs/LIBJXL_DIVERGENCES.md`).
///
/// `min_chunk = 0` and `min_chunk = 1` behave the same as `parallel_map`
/// (rayon's default is min length 1).
#[cfg(feature = "parallel")]
#[allow(dead_code)]
pub fn parallel_map_chunked<T, F>(n: usize, min_chunk: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Send + Sync,
{
    collect_chunks_dyn(n, min_chunk.max(1), &|start, end| {
        let mut out = Vec::with_capacity(end - start);
        for i in start..end {
            out.push(f(i));
        }
        out
    })
}

/// Sequential fallback for [`parallel_map_chunked`].
#[cfg(not(feature = "parallel"))]
#[allow(dead_code)]
pub fn parallel_map_chunked<T, F>(n: usize, _min_chunk: usize, f: F) -> Vec<T>
where
    F: Fn(usize) -> T,
{
    (0..n).map(f).collect()
}

/// Map `f` over `0..n` where `f` returns `Result<T>`, collecting results in index order.
///
/// Returns the first error encountered, or all results.
#[cfg(feature = "parallel")]
pub fn parallel_map_result<T, F>(n: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Send + Sync,
{
    collect_result_chunks_dyn(n, &|start, end, failed| {
        let mut out = Vec::with_capacity(end - start);
        for i in start..end {
            if failed.load(Ordering::Relaxed) {
                return Ok(out);
            }
            match f(i) {
                Ok(v) => out.push(v),
                Err(e) => {
                    failed.store(true, Ordering::Relaxed);
                    return Err(e);
                }
            }
        }
        Ok(out)
    })
}

/// Map `f` over `0..n` where `f` returns `Result<T>` (sequential fallback).
#[cfg(not(feature = "parallel"))]
pub fn parallel_map_result<T, F>(n: usize, f: F) -> Result<Vec<T>>
where
    F: Fn(usize) -> Result<T>,
{
    (0..n).map(f).collect()
}

/// Partition `0..n` into work-stealing ranges and invoke `f(start, end, failed)`
/// once per leaf range, returning the per-leaf results in range order.
#[cfg(feature = "parallel")]
pub(crate) fn parallel_map_result_chunks<T, F>(n: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize, usize, &AtomicBool) -> Result<T> + Send + Sync,
{
    collect_result_chunks_dyn(n, &|start, end, failed| {
        Ok(alloc::vec![f(start, end, failed)?])
    })
}

/// Run two closures in parallel, returning both results. Falls through to
/// sequential execution when the `parallel` feature is disabled.
#[cfg(feature = "parallel")]
pub fn parallel_join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    let mut a = Some(a);
    let mut b = Some(b);
    let mut ra = None;
    let mut rb = None;
    let mut fa = || {
        if let Some(f) = a.take() {
            ra = Some(f());
        }
    };
    let mut fb = || {
        if let Some(f) = b.take() {
            rb = Some(f());
        }
    };
    join_once_dyn(&mut fa, &mut fb);
    (ra.unwrap(), rb.unwrap())
}

/// Sequential fallback for [`parallel_join`].
#[cfg(not(feature = "parallel"))]
pub fn parallel_join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA,
    B: FnOnce() -> RB,
{
    (a(), b())
}

/// Run three closures in parallel without nested generic `rayon::join`
/// monomorphizations.
#[cfg(feature = "parallel")]
pub(crate) fn parallel_join3<A, B, C>(a: A, b: B, c: C)
where
    A: FnOnce() + Send,
    B: FnOnce() + Send,
    C: FnOnce() + Send,
{
    let (((), ()), ()) = parallel_join(|| parallel_join(a, b), c);
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use super::*;

    fn with_pool(threads: usize, f: impl FnOnce() + Send) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("build test pool");
        install_in_pool(&pool, f);
    }

    #[test]
    fn parallel_map_and_scratch_order_and_sizes() {
        for threads in [1, 4] {
            with_pool(threads, || {
                for n in [0, 1, 2, 7, 14, 15, 64, 513] {
                    let got = parallel_map(n, |i| i * 3 + 1);
                    let expected: Vec<usize> = (0..n).map(|i| i * 3 + 1).collect();
                    assert_eq!(got, expected, "threads={threads} n={n}");

                    let got_s = parallel_map_with_scratch(
                        n,
                        || Vec::<usize>::with_capacity(4),
                        |s, i| {
                            s.clear();
                            s.push(i);
                            s[0] * 5 + 2
                        },
                    );
                    let expected_s: Vec<usize> = (0..n).map(|i| i * 5 + 2).collect();
                    assert_eq!(got_s, expected_s, "scratch threads={threads} n={n}");
                }
            });
        }
    }

    #[test]
    fn parallel_map_result_ok_and_err() {
        for threads in [1, 4] {
            with_pool(threads, || {
                let ok = parallel_map_result(100, |i| Ok(i + 10)).unwrap();
                assert_eq!(ok, (10..110).collect::<Vec<_>>());

                let err = parallel_map_result(100, |i| {
                    if i == 37 {
                        Err(crate::error::Error::Cancelled.into())
                    } else {
                        Ok(i)
                    }
                });
                assert!(err.is_err(), "threads={threads} must propagate error");
            });
        }
    }

    #[test]
    fn parallel_chunks_and_zip_and_join3() {
        for threads in [1, 4] {
            with_pool(threads, || {
                let mut buf = vec![0usize; 103];
                parallel_chunks_mut(&mut buf, 16, |ci, chunk| {
                    for (j, slot) in chunk.iter_mut().enumerate() {
                        *slot = ci * 100 + j;
                    }
                });
                for (idx, &v) in buf.iter().enumerate() {
                    assert_eq!(v, (idx / 16) * 100 + (idx % 16));
                }

                let mut a = vec![0u32; 70];
                let mut b = vec![0u32; 70];
                let mut c = vec![0u32; 70];
                parallel_chunks3_mut(&mut a, &mut b, &mut c, 12, |ci, ca, cb, cc| {
                    for j in 0..ca.len() {
                        ca[j] = (ci * 12 + j) as u32;
                        cb[j] = ca[j] + 1000;
                        cc[j] = ca[j] + 2000;
                    }
                });
                for i in 0..70 {
                    assert_eq!(a[i], i as u32);
                    assert_eq!(b[i], i as u32 + 1000);
                    assert_eq!(c[i], i as u32 + 2000);
                }

                let src: Vec<u8> = (0..150u8).collect();
                let mut dst = vec![0u32; 100];
                parallel_zip_chunks_mut(&mut dst, 6, &src, 9, |ci, d, s| {
                    for (j, (o, inp)) in d.chunks_mut(2).zip(s.chunks(3)).enumerate() {
                        o[0] = (ci * 3 + j) as u32;
                        o[1] = inp[0] as u32 + inp[1] as u32 + inp[2] as u32;
                    }
                });
                for px in 0..50 {
                    assert_eq!(dst[px * 2], px as u32);
                    let base = (px * 3) as u32;
                    assert_eq!(dst[px * 2 + 1], base + (base + 1) + (base + 2));
                }

                let mut x = vec![0u32; 45];
                let mut y = vec![0u64; 9];
                parallel_zip_chunks_mut_mut(&mut x, 5, &mut y, 1, |ci, xs, ys| {
                    let mut sum = 0u64;
                    for (j, slot) in xs.iter_mut().enumerate() {
                        *slot = (ci * 5 + j) as u32;
                        sum += *slot as u64;
                    }
                    ys[0] = sum;
                });
                for ci in 0..9 {
                    let expected: u64 = (0..5).map(|j| (ci * 5 + j) as u64).sum();
                    assert_eq!(y[ci], expected);
                }

                let mut vals: Vec<usize> = (0..33).collect();
                parallel_slice_mut_chunks(&mut vals, |sub| {
                    for v in sub {
                        *v *= 2;
                    }
                });
                assert_eq!(vals, (0..33).map(|i| i * 2).collect::<Vec<_>>());

                let (mut j0, mut j1, mut j2) = (0, 0, 0);
                parallel_join3(|| j0 = 11, || j1 = 22, || j2 = 33);
                assert_eq!((j0, j1, j2), (11, 22, 33));
            });
        }
    }
}
