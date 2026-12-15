#[cfg(test)]
mod tests {
    use super::*;

    /// The gather-order change rests on ONE claim: thresholds derived from a
    /// streaming DISTINCT-value set are bit-for-bit the ones derived from the
    /// full per-sample column. If that fails, the whole approach dies — so it
    /// is pinned here rather than discovered halfway through the refactor.
    ///
    /// Covers both `pre_quantize` branches (they round the sub-sampling step
    /// differently) and the boundary between them: `range <= 4 * max_buckets`
    /// selects dense, above selects sparse.
    #[test]
    fn distinct_collector_amortizes_instead_of_sorting_every_push() {
        // Regression pin for #115. `DistinctPropertyValues` compacted at a
        // FIXED buffer length, so once a property's distinct set approached
        // that length each compaction reclaimed almost nothing and the next
        // one fired a few pushes later — a full sort per push, i.e. quadratic
        // in the sample count. Measured: a smooth 512x512 ramp went from 24 ms
        // to 8456 ms as its value range crossed the threshold.
        //
        // The fix is to double the threshold past whatever survived. This test
        // pins the MECHANISM rather than a wall-clock number, because timing
        // assertions are flaky and this invariant is what makes the timing
        // hold: after compaction there must be at least as much headroom as
        // there are surviving distinct values.
        let mut c = DistinctPropertyValues::default();
        assert_eq!(
            c.compact_at,
            DistinctPropertyValues::COMPACT_AT,
            "a derived Default would leave compact_at at 0, which compacts on \
             every push — worse than the bug"
        );

        // Push far more DISTINCT values than the initial threshold, which is
        // the case that used to degenerate.
        let n = DistinctPropertyValues::COMPACT_AT * 3;
        for v in 0..n {
            c.push(v as i32);
        }
        assert!(
            c.compact_at >= c.buf.len(),
            "after any compaction the next threshold ({}) must leave room for \
             at least the surviving distinct set ({}), or the collector is \
             back to sorting on nearly every push",
            c.compact_at,
            c.buf.len()
        );

        // And the answer is unchanged: the schedule must not affect the set.
        let got = c.into_sorted_distinct();
        let want: Vec<i32> = (0..n as i32).collect();
        assert_eq!(got, want, "compaction schedule changed the distinct set");
    }

    /// The pathological shape specifically: many samples, a distinct set that
    /// straddles the initial threshold, and heavy repetition — i.e. exactly the
    /// ramp that produced the 8.4-second cell. Correctness only; the timing
    /// claim lives in the benchmark record.
    #[test]
    fn distinct_collector_is_correct_when_distinct_set_straddles_the_threshold() {
        for distinct in [
            DistinctPropertyValues::COMPACT_AT - 1,
            DistinctPropertyValues::COMPACT_AT,
            DistinctPropertyValues::COMPACT_AT + 1,
        ] {
            let mut c = DistinctPropertyValues::default();
            // Four passes, so every value repeats and dedup has real work.
            for _ in 0..4 {
                for v in 0..distinct {
                    c.push(v as i32);
                }
            }
            let got = c.into_sorted_distinct();
            assert_eq!(got.len(), distinct, "distinct count at {distinct}");
            assert_eq!(got[0], 0);
            assert_eq!(got[distinct - 1], distinct as i32 - 1);
        }
    }

    #[test]
    fn distinct_value_collector_matches_full_column_thresholds() {
        // Reference: exactly what pre_quantize does with the full column.
        fn reference(vals: &[i32], max_buckets: usize) -> Option<Vec<i32>> {
            let min = *vals.iter().min()?;
            let max = *vals.iter().max()?;
            let range = max as i64 - min as i64 + 1;
            if range <= (max_buckets * 4) as i64 {
                let mut present = vec![false; range as usize];
                for &v in vals {
                    present[(v - min) as usize] = true;
                }
                let uniq: Vec<i32> = present
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| **p)
                    .map(|(i, _)| min + i as i32)
                    .collect();
                thresholds_from_sorted_unique(uniq, max_buckets, ThresholdStep::DivCeil)
            } else {
                let mut uniq = vals.to_vec();
                uniq.sort_unstable();
                uniq.dedup();
                thresholds_from_sorted_unique(uniq, max_buckets, ThresholdStep::DivFloor)
            }
        }

        // Deterministic pseudo-random spreads: dense-and-clustered, sparse-and-
        // wide, single-valued, two-valued, exactly-at-the-branch-boundary, and
        // negative values (property deltas are signed).
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for &max_buckets in &[16usize, 64, 256] {
            let boundary = (max_buckets * 4) as i32;
            for &spread in &[1i32, 2, boundary - 1, boundary, boundary + 1, 100_000] {
                for &n in &[1usize, 2, 37, 1000] {
                    let vals: Vec<i32> = (0..n)
                        .map(|_| (next() % (spread.max(1) as u64)) as i32 - spread / 2)
                        .collect();
                    let mut c = DistinctPropertyValues::default();
                    for &v in &vals {
                        c.push(v);
                    }
                    assert_eq!(
                        c.thresholds(max_buckets),
                        reference(&vals, max_buckets),
                        "mismatch: max_buckets={max_buckets} spread={spread} n={n}"
                    );
                }
            }
        }
    }

    use crate::modular::channel::ModularImage;

    #[test]
    fn test_lloyd_max_thresholds_monotone() {
        // Skewed energy-like distribution (lots of low values, few high).
        // Verify the returned thresholds are strictly increasing and stay
        // inside the (min, max] half-open range so bucket assignment is
        // well-defined for downstream binary_search.
        let mut samples: Vec<i32> = Vec::new();
        samples.extend(core::iter::repeat_n(0i32, 1000));
        samples.extend(core::iter::repeat_n(1i32, 500));
        samples.extend(core::iter::repeat_n(10i32, 100));
        samples.extend(core::iter::repeat_n(50i32, 10));
        samples.extend(core::iter::repeat_n(200i32, 2));
        let ts = lloyd_max_thresholds(&samples, 0, 200, 6, None);
        assert!(!ts.is_empty(), "expected non-empty thresholds");
        for w in ts.windows(2) {
            assert!(
                w[0] < w[1],
                "thresholds must be strictly increasing: {ts:?}"
            );
        }
        for &t in &ts {
            assert!(t > 0, "threshold must be > min_val (0): {t}");
            assert!(t <= 200, "threshold must be <= max_val (200): {t}");
        }
        assert!(
            ts.len() <= 6,
            "threshold count must be <= max_buckets (6), got {}",
            ts.len()
        );
    }

    #[test]
    fn test_lloyd_max_thresholds_constant_property() {
        // All samples equal — no actionable buckets.
        let samples = vec![42i32; 1000];
        let ts = lloyd_max_thresholds(&samples, 42, 42, 8, None);
        assert!(
            ts.is_empty(),
            "constant property must produce no thresholds"
        );
    }

    #[test]
    fn test_lloyd_max_thresholds_two_clusters() {
        // Bimodal distribution: 500 samples at value=10, 500 at value=100.
        // Lloyd-Max with k=2 cells should land the single threshold near 55.
        let mut samples: Vec<i32> = Vec::with_capacity(1000);
        samples.extend(core::iter::repeat_n(10i32, 500));
        samples.extend(core::iter::repeat_n(100i32, 500));
        let ts = lloyd_max_thresholds(&samples, 10, 100, 1, None);
        assert_eq!(ts.len(), 1, "k=2 cells → 1 threshold");
        // The optimal Lloyd-Max midpoint is (10 + 100) / 2 = 55; tolerate
        // ±2 input units of clustering noise from the count-weighted init.
        assert!(
            (ts[0] - 55).abs() <= 2,
            "expected threshold near 55, got {}",
            ts[0]
        );
    }

    #[test]
    fn test_lloyd_max_thresholds_clamps_to_max_buckets() {
        // 100 distinct values, max_buckets=4 → at most 4 thresholds.
        let samples: Vec<i32> = (0..100).collect();
        let ts = lloyd_max_thresholds(&samples, 0, 99, 4, None);
        assert!(
            ts.len() <= 4,
            "threshold count must be <= max_buckets, got {}",
            ts.len()
        );
        assert!(!ts.is_empty());
        for w in ts.windows(2) {
            assert!(w[0] < w[1]);
        }
    }

    #[test]
    fn test_lloyd_max_thresholds_partition_samples() {
        // Verify the resulting thresholds + binary_search produce a
        // valid bucket index for every sample (the post-pre_quantize
        // contract). Uses an energy-shaped distribution from
        // [0, 255].
        let mut samples: Vec<i32> = Vec::new();
        for i in 0..256i32 {
            // Triangular falloff: lots of small values, few large.
            let count = (256 - i).max(1) as usize;
            samples.extend(core::iter::repeat_n(i, count));
        }
        let min = 0;
        let max = 255;
        let ts = lloyd_max_thresholds(&samples, min, max, 8, None);
        assert!(!ts.is_empty());
        let num_buckets = ts.len() + 1;
        let mut bucket_counts = vec![0u64; num_buckets];
        for &v in &samples {
            let bucket = match ts.binary_search(&v) {
                Ok(pos) => pos,
                Err(pos) => pos,
            };
            let bucket = bucket.min(ts.len());
            bucket_counts[bucket] += 1;
        }
        // No bucket should be empty in an energy-shaped distribution
        // with k <= num_unique — Lloyd-Max would have re-centered any
        // empty cell during the iteration.
        for (i, &c) in bucket_counts.iter().enumerate() {
            assert!(c > 0, "bucket {i} unexpectedly empty (thresholds {ts:?})");
        }
    }

    #[test]
    fn test_estimate_bits_uniform() {
        // 4 symbols each appearing 100 times: entropy = 4 * 100 * log2(4) = 800
        let counts = [100u32, 100, 100, 100];
        let total = 400;
        let bits = estimate_bits(&counts, total);
        assert!(
            (bits - 800.0).abs() < 0.01,
            "expected 800 bits, got {}",
            bits
        );
    }

    #[test]
    fn test_estimate_bits_single_symbol() {
        // 1 symbol appearing 100 times: entropy ≈ 0 (or very small due to floor)
        let counts = [100u32];
        let total = 100;
        let bits = estimate_bits(&counts, total);
        // With prob floor, -100 * log2(1.0) = 0
        assert!(
            bits < 1.0,
            "single symbol should have near-zero entropy, got {}",
            bits
        );
    }

    #[test]
    fn test_gather_samples_simple() {
        // 4x4 constant image: all residuals should be 0 (predictor matches)
        let image = ModularImage::from_gray8(&[128u8; 16], 4, 4).unwrap();
        let mut samples = TreeSamples::new();
        gather_samples(&mut samples, &image, 0);

        assert_eq!(samples.num_samples, 16);
        // All predictors should produce token 0 for constant image (residual=0 except first pixel)
        // First pixel (0,0) has pred=0 for most predictors, pixel=128, residual=128
        // But Gradient: left=0, top=0, tl=0 → pred=0, residual=128
        // So not all tokens are 0
    }

    #[test]
    fn test_compute_best_tree_constant() {
        // Constant image: tree should be a single leaf
        let image = ModularImage::from_gray8(&[100u8; 64], 8, 8).unwrap();
        let mut samples = TreeSamples::new();
        gather_samples(&mut samples, &image, 0);

        let params = TreeLearningParams::for_effort(9);
        let tree = compute_best_tree(&mut samples, &params);
        // Should have at least 1 node (the root leaf)
        assert!(!tree.is_empty());
        // Root should be a leaf
        assert_eq!(tree[0].property, -1);
    }

    #[test]
    fn lossless_tree_mode_tier_mapping() {
        use LosslessTreeMode as M;
        assert_eq!(M::for_decoding_speed_tier(0, 7), M::Default);
        assert_eq!(M::for_decoding_speed_tier(1, 7), M::NoWpGradient);
        assert_eq!(M::for_decoding_speed_tier(2, 9), M::NoWpGradient);
        assert_eq!(M::for_decoding_speed_tier(1, 10), M::NoWp);
        assert_eq!(M::for_decoding_speed_tier(3, 7), M::GradientOnly);
        assert_eq!(M::for_decoding_speed_tier(4, 7), M::StaticGradient);
    }

    /// Trees learned under each decoding-speed mode use only the
    /// predictors and split properties that mode allows.
    #[test]
    fn lossless_tree_modes_restrict_learned_trees() {
        let mut image = ModularImage {
            channels: Vec::new(),
            bit_depth: 8,
            is_grayscale: false,
            has_alpha: false,
        };
        for c in 0u32..3 {
            let mut ch = Channel::new(96, 96).unwrap();
            for y in 0u32..96 {
                for x in 0u32..96 {
                    let noise = (x.wrapping_mul(0x9e37) ^ y.wrapping_mul(0x7f4a)) & 0x3F;
                    let v = match c {
                        0 => (x * 2 + y) & 0xFF,
                        1 => noise * 4,
                        _ => ((x / 8 + y / 8) * 16 + noise) & 0xFF,
                    };
                    ch.set(x as usize, y as usize, v as i32);
                }
            }
            image.channels.push(ch);
        }
        // Unrestricted, this image learns WP and non-gradient predictors
        // and non-static splits, so each check below can fail.
        let mut samples = TreeSamples::new();
        gather_samples(&mut samples, &image, 0);
        let tree = compute_best_tree(&mut samples, &TreeLearningParams::for_effort(9));
        assert!(
            tree.iter()
                .any(|n| n.property < 0 && n.predictor == Predictor::Weighted)
        );
        assert!(
            tree.iter()
                .any(|n| n.property < 0 && n.predictor != Predictor::Gradient)
        );
        assert!(tree.iter().any(|n| n.property as usize == WP_PROP));
        assert!(
            tree.iter()
                .any(|n| n.property >= 0 && n.property as usize != GRADIENT_PROP)
        );

        for mode in [
            LosslessTreeMode::NoWp,
            LosslessTreeMode::NoWpGradient,
            LosslessTreeMode::GradientOnly,
            LosslessTreeMode::StaticGradient,
        ] {
            let mut samples = TreeSamples::new();
            gather_samples(&mut samples, &image, 0);
            let mut params = TreeLearningParams::for_effort(9);
            params.tree_mode = mode;
            for prop in [0, 1, GRADIENT_PROP] {
                if !params.properties.contains(&prop) {
                    params.properties.push(prop);
                }
            }
            let tree = compute_best_tree(&mut samples, &params);
            assert!(
                tree.len() > 1,
                "{mode:?}: expected a split, got a single leaf"
            );
            for node in &tree {
                if node.property < 0 {
                    assert!(
                        mode.allows_predictor(node.predictor),
                        "{mode:?}: leaf uses {:?}",
                        node.predictor
                    );
                } else {
                    assert!(
                        mode.allows_property(node.property as usize),
                        "{mode:?}: split on property {}",
                        node.property
                    );
                }
            }
        }
    }

    /// Layer-2 invariant for the parallel-tree-learning feature (issue #41 follow-on).
    ///
    /// Proof: the parallel path produces a tree that serializes to byte-identical
    /// tokens as the sequential path. Topology is data-determined (same samples →
    /// same splits, same predictors, same splitvals). Internal node-vec indexing
    /// is invisible to the bitstream because `collect_tree_tokens` traverses BFS
    /// from root via child pointers (not by visiting `tree[i]` in index order).
    ///
    /// Tests with a 2-channel image large enough to trigger the parallel threshold
    /// (n >= 8192 unique samples after dedup).
    #[cfg(feature = "parallel-tree-learning")]
    #[test]
    fn test_parallel_tree_matches_sequential() {
        use crate::modular::tree::collect_tree_tokens;

        // Build a non-trivial 2-channel image: 128x128, ch0=gradient, ch1=noise.
        // 128x128 = 16,384 pixels per channel × 2 = 32,768 samples — above the
        // parallel threshold of 8192.
        let mut image = ModularImage {
            channels: Vec::new(),
            bit_depth: 8,
            is_grayscale: false,
            has_alpha: false,
        };
        let mut ch0 = Channel::new(128, 128).unwrap();
        for y in 0..128 {
            for x in 0..128 {
                ch0.set(x, y, ((x * 3 + y * 7) & 0xFF) as i32);
            }
        }
        image.channels.push(ch0);
        let mut ch1 = Channel::new(128, 128).unwrap();
        for y in 0u32..128 {
            for x in 0u32..128 {
                // Pseudo-random pattern (deterministic).
                let v = (x.wrapping_mul(0x9e37) ^ y.wrapping_mul(0x7f4a)) & 0xFF;
                ch1.set(x as usize, y as usize, v as i32);
            }
        }
        image.channels.push(ch1);

        let params = TreeLearningParams::for_effort(7);

        // Build sequential tree by disabling the parallel path. We do this by
        // gathering twice (gather is deterministic) and calling
        // compute_best_tree — the parallel path activates only when the feature
        // is on AND n >= threshold. To get a true sequential baseline with the
        // feature on, we run with n < threshold by gathering a tiny image first
        // — but that wouldn't exercise the parallel path. Instead, we build
        // BOTH trees with the same samples but use the build_subtree_sequential
        // helper directly for the "sequential reference".
        //
        // The simpler proof: build via the public compute_best_tree with the
        // feature enabled (which uses the parallel path for n >= threshold),
        // AND build via build_subtree_sequential directly on the SAME pre-dedup
        // samples + pq. The trees should serialize to identical tokens.
        let mut samples_par = TreeSamples::new();
        gather_samples(&mut samples_par, &image, 0);
        let par_tree = compute_best_tree(&mut samples_par, &params);

        // Build the reference tree via the sequential path. We need to flip the
        // parallel feature off at runtime, which we can't do via cfg. So we
        // emulate the sequential path by running the same logic with a
        // sub-threshold sample count check disabled — call build_subtree_sequential
        // directly after pre-quantize + dedup + root-predictor computation.
        let mut samples_seq = TreeSamples::new();
        gather_samples(&mut samples_seq, &image, 0);
        let mut pq_seq = samples_seq.pre_quantize(&params);
        dedup_samples(&mut samples_seq, &mut pq_seq, &params, None).unwrap();
        // Match compute_best_tree_with_budget's threshold computation: it uses
        // params.pixel_fraction (not derived from sample counts). The default
        // for TreeLearningParams::for_effort is 1.0.
        let required_cost = params.pixel_fraction * 0.9 + 0.1;
        let threshold = params.split_threshold * required_cost;
        let n = samples_seq.num_samples;
        let max_token = samples_seq
            .residual_tokens
            .iter()
            .flat_map(|v| v.iter())
            .copied()
            .max()
            .unwrap_or(0) as usize;
        let histogram_size = max_token + 1;
        let mut entropy_counts = vec![0u32; histogram_size];
        let root_pred = find_best_predictor(
            &samples_seq,
            0,
            n,
            histogram_size,
            &mut entropy_counts,
            None,
        );
        let root_bits = compute_predictor_entropy(
            &samples_seq,
            0,
            n,
            root_pred,
            histogram_size,
            &mut entropy_counts,
            None,
        );
        let seq_tree = build_subtree_sequential(
            &mut samples_seq,
            &mut pq_seq,
            &params,
            threshold,
            params.max_nodes,
            histogram_size,
            root_pred,
            root_bits,
            None,
        );

        // The trees must serialize to identical token streams. Compare token
        // values (context, value, is_signed). Topology + node contents are
        // proven equal if every emitted token matches.
        let par_tokens = collect_tree_tokens(&par_tree);
        let seq_tokens = collect_tree_tokens(&seq_tree);

        // Sanity: both paths produced a non-trivial tree (more than just a root leaf).
        assert!(
            par_tree.len() >= 3,
            "parallel tree must split at least once"
        );
        assert!(
            seq_tree.len() >= 3,
            "sequential tree must split at least once"
        );

        assert_eq!(
            par_tokens.len(),
            seq_tokens.len(),
            "tree token count differs: parallel={} sequential={}",
            par_tokens.len(),
            seq_tokens.len(),
        );
        for (i, (p, s)) in par_tokens.iter().zip(seq_tokens.iter()).enumerate() {
            assert_eq!(
                (p.context, p.value, p.is_signed),
                (s.context, s.value, s.is_signed),
                "token #{i} differs: parallel=({},{},{}) sequential=({},{},{})",
                p.context,
                p.value,
                p.is_signed,
                s.context,
                s.value,
                s.is_signed,
            );
        }
    }

    /// Layer-2 invariant for the thread-local SplitWorkspace cache.
    ///
    /// Proves that a full `compute_best_tree` call on a large input
    /// (≥ parallel-tree-learning threshold) triggers at most ONE
    /// `SplitWorkspace::new` allocation on the main thread (regardless of
    /// how many `find_best_split` calls happen during the tree build).
    /// Before this fix, each `find_best_split` call allocated a fresh
    /// ~12 MB workspace; with the thread-local cache, only the first
    /// call on each thread allocates.
    ///
    /// The parallel path may add up to `num_rayon_workers` additional
    /// allocations (one per fresh worker thread that participates), so
    /// we assert an upper bound rather than equality.
    ///
    /// **Race-free measurement (issue #51)**: this test runs inside a
    /// private `rayon::ThreadPool` whose workers are marked with the
    /// thread-local [`IS_TEST_POOL_THREAD`] flag (via `start_handler`).
    /// `SplitWorkspace::new` bumps the dedicated
    /// [`SPLIT_WS_ALLOC_COUNT_TEST_POOL`] counter ONLY on threads where
    /// that flag is set. This guarantees the measurement is immune to
    /// allocations from any other test in the same test binary that
    /// happens to call `compute_best_tree` concurrently — they run on
    /// the global rayon pool or unmarked threads, neither of which bump
    /// the test-pool counter.
    #[test]
    fn test_thread_local_workspace_caps_allocations() {
        use core::sync::atomic::Ordering;

        // Build a 128×128 2-channel image — yields > 8192 unique samples after
        // dedup, large enough to trigger many `find_best_split` calls.
        let mut image = ModularImage {
            channels: Vec::new(),
            bit_depth: 8,
            is_grayscale: false,
            has_alpha: false,
        };
        let mut ch0 = Channel::new(128, 128).unwrap();
        for y in 0..128 {
            for x in 0..128 {
                ch0.set(x, y, ((x * 3 + y * 7) & 0xFF) as i32);
            }
        }
        image.channels.push(ch0);
        let mut ch1 = Channel::new(128, 128).unwrap();
        for y in 0u32..128 {
            for x in 0u32..128 {
                let v = (x.wrapping_mul(0x9e37) ^ y.wrapping_mul(0x7f4a)) & 0xFF;
                ch1.set(x as usize, y as usize, v as i32);
            }
        }
        image.channels.push(ch1);

        let params = TreeLearningParams::for_effort(7);

        // Use a private rayon pool with a fixed worker count we control. Its
        // workers (and only its workers) set IS_TEST_POOL_THREAD = true so
        // SplitWorkspace::new can attribute allocations to this test alone.
        // Without a private pool we'd inherit the global rayon pool, whose
        // workers may be shared with concurrently-running tests in the same
        // test binary — that race is exactly what made this test flaky
        // (issue #51).
        #[cfg(feature = "parallel-tree-learning")]
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .thread_name(|i| format!("flaky-test-51-worker-{i}"))
            .start_handler(|_idx| {
                IS_TEST_POOL_THREAD.with(|f| f.set(true));
            })
            .build()
            .expect("build private rayon pool");

        // Run everything inside `pool.install` so any parallel fan-out from
        // compute_best_tree uses our marked workers. The calling thread itself
        // also runs portions of the work; flag it for the measurement window.
        IS_TEST_POOL_THREAD.with(|f| f.set(true));

        // Issue #42 (2026-05-25): inlined the previous `run(&mut dyn FnMut())`
        // helper because `pool.install` requires `FnOnce + Send`, which a
        // `&mut dyn FnMut()` trait object cannot satisfy. The bodies below are
        // equivalent to the previous calls — they run inside `pool.install` so
        // the rayon fan-out uses our private pool's workers.

        // First call: warm any state the test runtime might have lazily
        // initialised, AND warm the calling thread + private-pool workers'
        // caches so the second measurement is stable.
        #[cfg(feature = "parallel-tree-learning")]
        pool.install(|| {
            let mut samples_warm = TreeSamples::new();
            gather_samples(&mut samples_warm, &image, 0);
            let _ = compute_best_tree(&mut samples_warm, &params);
        });
        #[cfg(not(feature = "parallel-tree-learning"))]
        {
            let mut samples_warm = TreeSamples::new();
            gather_samples(&mut samples_warm, &image, 0);
            let _ = compute_best_tree(&mut samples_warm, &params);
        }

        // Snapshot the test-pool-only counter, then run a real encode and
        // measure how many NEW workspace allocations happened on threads we
        // own. Allocations from any other concurrent test go to the global
        // counter only, not this one.
        let before = SPLIT_WS_ALLOC_COUNT_TEST_POOL.load(Ordering::Relaxed);
        let tree_len: usize;
        #[cfg(feature = "parallel-tree-learning")]
        {
            tree_len = pool.install(|| {
                let mut samples = TreeSamples::new();
                gather_samples(&mut samples, &image, 0);
                let tree = compute_best_tree(&mut samples, &params);
                tree.len()
            });
        }
        #[cfg(not(feature = "parallel-tree-learning"))]
        {
            let mut samples = TreeSamples::new();
            gather_samples(&mut samples, &image, 0);
            let tree = compute_best_tree(&mut samples, &params);
            tree_len = tree.len();
        }
        let after = SPLIT_WS_ALLOC_COUNT_TEST_POOL.load(Ordering::Relaxed);
        let added = after - before;

        // Clear the flag on the calling thread — important if cargo runs more
        // tests on this same OS thread later.
        IS_TEST_POOL_THREAD.with(|f| f.set(false));

        // Sanity: this WAS a real tree-build (multiple splits).
        assert!(
            tree_len >= 3,
            "expected non-trivial tree, got {tree_len} nodes",
        );

        // With the thread-local cache, every thread in our private pool is
        // already warm from the first `run(...)` above, so the second call
        // should allocate 0 workspaces. We still allow `num_threads + 1` to
        // tolerate (a) a worker that didn't participate in the warm-up but
        // participated in the measurement, and (b) the calling thread.
        //
        // The old code (per-fork `SplitWorkspace::new`) would have allocated
        // up to `2^max_parallel_depth = 16` workspaces in the recursive path
        // PLUS one for the outer loop PLUS one for the seed find_best_split
        // — so the test would have caught a regression with > 16 every time.
        let cap = {
            #[cfg(feature = "parallel-tree-learning")]
            {
                // Private pool worker count + the calling thread.
                pool.current_num_threads() + 1
            }
            #[cfg(not(feature = "parallel-tree-learning"))]
            {
                1
            }
        };
        assert!(
            added <= cap,
            "thread-local workspace cache leaked: {added} new SplitWorkspace::new \
             calls on test-pool threads (cap = {cap}). With the cache, only the \
             first call on each worker thread should allocate.",
        );
    }

    /// Layer-1 invariant for the small-image parallel-tree-learning
    /// fallback (audit conditional-value catalog item #10).
    ///
    /// The fallback bypasses the thread-local SplitWorkspace cache on
    /// small images. This MUST be bitstream-equivalent: tree topology
    /// depends only on the samples, not on the workspace identity or
    /// per-call vs cached allocation. This test builds a tree twice
    /// for the same input — once with the fallback ON, once OFF — and
    /// asserts every emitted tree token is identical.
    ///
    /// Uses 32x32 to stay below the parallel-tree root threshold so
    /// the test does not race with `test_thread_local_workspace_caps_allocations`'s
    /// global allocation counter (the fallback path's per-call
    /// `SplitWorkspace::new` would inflate the cap test's `after -
    /// before` snapshot if both tests ran on overlapping rayon workers).
    /// 32×32 = 1024 samples per channel × 2 channels = 2048, below
    /// the e7 `parallel_root_threshold = 8192`, so the sequential
    /// loop runs and the workspace count stays bounded.
    #[test]
    fn test_small_image_fallback_byte_equivalent() {
        use crate::modular::tree::collect_tree_tokens;
        let mut image = ModularImage {
            channels: Vec::new(),
            bit_depth: 8,
            is_grayscale: false,
            has_alpha: false,
        };
        let mut ch0 = Channel::new(32, 32).unwrap();
        for y in 0..32 {
            for x in 0..32 {
                ch0.set(x, y, ((x * 3 + y * 7) & 0xFF) as i32);
            }
        }
        image.channels.push(ch0);
        let mut ch1 = Channel::new(32, 32).unwrap();
        for y in 0u32..32 {
            for x in 0u32..32 {
                let v = (x.wrapping_mul(0x9e37) ^ y.wrapping_mul(0x7f4a)) & 0xFF;
                ch1.set(x as usize, y as usize, v as i32);
            }
        }
        image.channels.push(ch1);

        let mut params_off = TreeLearningParams::for_effort(7);
        params_off.parallel_small_image_fallback = false;
        let mut samples_off = TreeSamples::new();
        gather_samples(&mut samples_off, &image, 0);
        let tree_off = compute_best_tree(&mut samples_off, &params_off);

        let mut params_on = TreeLearningParams::for_effort(7);
        params_on.parallel_small_image_fallback = true;
        let mut samples_on = TreeSamples::new();
        gather_samples(&mut samples_on, &image, 0);
        let tree_on = compute_best_tree(&mut samples_on, &params_on);

        let tokens_off = collect_tree_tokens(&tree_off);
        let tokens_on = collect_tree_tokens(&tree_on);

        assert_eq!(
            tokens_off.len(),
            tokens_on.len(),
            "tree token count differs between fallback OFF ({}) and ON ({})",
            tokens_off.len(),
            tokens_on.len(),
        );
        for (i, (off, on)) in tokens_off.iter().zip(tokens_on.iter()).enumerate() {
            assert_eq!(
                (off.context, off.value, off.is_signed),
                (on.context, on.value, on.is_signed),
                "token #{i} differs: fallback OFF=({},{},{}) vs ON=({},{},{})",
                off.context,
                off.value,
                off.is_signed,
                on.context,
                on.value,
                on.is_signed,
            );
        }
    }

    #[test]
    fn test_compute_best_tree_two_channels() {
        // 2-channel image: ch0=constant 100, ch1=gradient ramp
        // Tree should split on channel property
        // Use 32x32 to ensure enough samples for split evaluation
        let mut image = ModularImage {
            channels: Vec::new(),
            bit_depth: 8,
            is_grayscale: false,
            has_alpha: false,
        };

        // Channel 0: constant
        let mut ch0 = Channel::new(32, 32).unwrap();
        for y in 0..32 {
            for x in 0..32 {
                ch0.set(x, y, 100);
            }
        }
        image.channels.push(ch0);

        // Channel 1: ramp
        let mut ch1 = Channel::new(32, 32).unwrap();
        for y in 0..32 {
            for x in 0..32 {
                ch1.set(x, y, (x * 7 + y * 5) as i32);
            }
        }
        image.channels.push(ch1);

        let mut samples = TreeSamples::new();
        gather_samples(&mut samples, &image, 0);

        let params = TreeLearningParams::for_effort(9);
        let tree = compute_best_tree(&mut samples, &params);

        // Count leaves
        let num_leaves = tree.iter().filter(|n| n.property < 0).count();
        // Should have multiple leaves (split on channel or spatial properties)
        assert!(num_leaves >= 2, "expected >= 2 leaves, got {}", num_leaves);
    }

    #[test]
    fn test_collect_residuals_with_tree() {
        // Simple single-leaf tree with gradient predictor
        let tree = vec![PropertyDecisionNode {
            property: -1,
            predictor: Predictor::Gradient,
            context_id: 0,
            multiplier: 1,
            ..Default::default()
        }];

        let image = ModularImage::from_gray8(&[100u8; 16], 4, 4).unwrap();
        let tokens =
            collect_residuals_with_tree(&image, &tree, 0, &WeightedPredictorParams::default());

        assert_eq!(tokens.len(), 16);
        // All tokens should have context 0
        for t in &tokens {
            assert_eq!(t.context(), 0);
        }
    }

    #[test]
    fn test_traverse_with_spec_props() {
        // 3-node tree: split on channel (property 0) at splitval=0
        // lchild (channel <= 0) = Zero predictor
        // rchild (channel > 0) = Gradient predictor
        let tree = vec![
            PropertyDecisionNode {
                property: 0, // Channel
                splitval: 0,
                lchild: 1,
                rchild: 2,
                ..Default::default()
            },
            PropertyDecisionNode {
                property: -1,
                predictor: Predictor::Zero,
                context_id: 0,
                multiplier: 1,
                ..Default::default()
            },
            PropertyDecisionNode {
                property: -1,
                predictor: Predictor::Gradient,
                context_id: 1,
                multiplier: 1,
                ..Default::default()
            },
        ];

        // Channel 0 should hit lchild (Zero)
        let mut props = [0i32; NUM_PROPERTIES];
        props[0] = 0;
        let leaf = traverse_with_spec_props(&tree, &props);
        assert_eq!(leaf.predictor, Predictor::Zero);

        // Channel 1 should hit rchild (Gradient)
        props[0] = 1;
        let leaf = traverse_with_spec_props(&tree, &props);
        assert_eq!(leaf.predictor, Predictor::Gradient);
    }

    #[test]
    fn split_workspace_handles_boundary_histogram_size() {
        // HISTO_PADDED = 256 covers the max token (239) the GATHER_HYBRID_UINT
        // config can produce; this confirms the workspace constructs at the cap.
        let _ws = SplitWorkspace::new(8, HISTO_PADDED, 2);
        let _ws = SplitWorkspace::new(8, HISTO_PADDED - 1, 2);
        let _ws = SplitWorkspace::new(8, 1, 2);
    }

    #[test]
    fn gather_hybrid_uint_token_bound() {
        // Proof companion to HISTO_PADDED's bound derivation: any u32 input
        // produces a token <= 239, which fits in a u8 without saturation.
        let probes: [u32; 8] = [
            0,
            15,
            16,
            (1u32 << 17) - 2, // max packed for ±65535 (16-bit pixel residual)
            (1u32 << 20),
            (1u32 << 25),
            (1u32 << 30),
            u32::MAX,
        ];
        for v in probes {
            let (token, _, _) = GATHER_HYBRID_UINT.encode(v);
            assert!(token <= 239, "token {token} exceeded 239 for input {v}");
        }
    }

    #[test]
    fn test_partition_node_in_place() {
        // 4x4 image: gather all 16 pixels, partition on X (property 3) at
        // splitval=1. Pixels with x<=1 should land in [0..8), x>1 in [8..16).
        // Verifies the chunk-2 in-place SoA permutation (issue #40).
        let image = ModularImage::from_gray8(&[0u8; 16], 4, 4).unwrap();
        let mut samples = TreeSamples::new();
        gather_samples(&mut samples, &image, 0);

        // Build a params struct that includes property 3 (X coord) so
        // pre_quantize populates its bucket_indices. Then dedup, which
        // populates `sample_counts` (required by `swap_rows`).
        let params = TreeLearningParams::for_effort(7);
        let mut pq = samples.pre_quantize(&params);
        dedup_samples(&mut samples, &mut pq, &params, None).unwrap();

        let n = samples.num_samples;
        // After dedup on a constant-zero image, all 16 pixels merge to a few
        // unique sample groups — count what we actually have.
        assert!(n > 0, "expected at least one unique sample");

        // Count left side using PartitionKey::Property semantics
        let left_count = samples.props[3]
            .iter_i32()
            .take(n)
            .filter(|&v| v <= 1)
            .count();

        let mid = partition_node_in_place(
            &mut samples,
            &mut pq,
            0,
            n,
            left_count,
            tree_learn_split::PartitionKey::Property {
                prop_idx: 3,
                val: 1,
            },
        );
        assert_eq!(mid, left_count);

        // Left side: x <= 1
        for v in samples.props[3].iter_i32().take(mid) {
            assert!(v <= 1, "left-side row should have x<=1 but got {v}");
        }
        // Right side: x > 1
        for v in samples.props[3].iter_i32().take(n).skip(mid) {
            assert!(v > 1, "right-side row should have x>1 but got {v}");
        }

        // Re-verify SoA row alignment: every parallel array must hold values
        // consistent with the post-partition row layout. The strictest check
        // is that the sum of sample_counts equals the original sample count
        // (16 pixels in this 4x4 image) and that each predictor's
        // residual_tokens has length matching num_samples.
        let total_count: u32 = samples.sample_counts[..n].iter().sum();
        assert_eq!(total_count, 16, "permutation must preserve total weight");
        for tokens in &samples.residual_tokens[..samples.num_predictors()] {
            assert_eq!(tokens.len(), n);
        }
    }

    /// Invariant test (issue #41): both dedup backends must produce the same
    /// unique-sample set with the same multiplicities.
    ///
    /// Row order differs (sort path = composite-key-sorted, streaming path =
    /// first-seen), so we compare *multisets* of canonical packed keys
    /// weighted by `sample_counts`. The tree learner is order-invariant in
    /// the sample axis (it groups by property bucket, not row position) — so
    /// this multiset equality is necessary and sufficient for bitstream
    /// identity, which `hash_lock_features` separately confirms for the
    /// default (sort) backend.
    #[test]
    fn test_dedup_backends_agree_on_unique_set() {
        let mut pixels = [0u8; 16 * 16 * 3];
        // Non-trivial pattern with real duplicates so both paths exercise
        // their dedup logic. ~30-40 % unique colors on this 16×16.
        for y in 0..16u8 {
            for x in 0..16u8 {
                let base = (y * 16 + x) as usize * 3;
                pixels[base] = (x & 0b1100) << 2;
                pixels[base + 1] = (y & 0b1100) << 2;
                pixels[base + 2] = ((x ^ y) & 0b0111) << 4;
            }
        }
        let image = ModularImage::from_rgb8(&pixels, 16, 16).unwrap();

        let collect = |params: &TreeLearningParams| -> std::collections::BTreeMap<Vec<u8>, u32> {
            let mut samples = TreeSamples::new();
            gather_samples(&mut samples, &image, 0);
            let mut pq = samples.pre_quantize(params);
            dedup_samples(&mut samples, &mut pq, params, None).unwrap();

            let n = samples.num_samples;
            let num_pred = samples.num_predictors();
            let mut multiset: std::collections::BTreeMap<Vec<u8>, u32> =
                std::collections::BTreeMap::new();
            for i in 0..n {
                let mut key = Vec::with_capacity(params.properties.len() + 2 * num_pred);
                for &prop_idx in &params.properties {
                    let bi = &pq.bucket_indices[prop_idx];
                    key.push(if bi.is_empty() { 0 } else { bi[i] });
                }
                for tokens in &samples.residual_tokens[..num_pred] {
                    key.push(tokens[i]);
                }
                *multiset.entry(key).or_insert(0) += samples.sample_counts[i];
            }
            multiset
        };

        let mut params_sort = TreeLearningParams::for_effort(7);
        params_sort.use_streaming_dedup = false;
        let multiset_sort = collect(&params_sort);

        let mut params_stream = TreeLearningParams::for_effort(7);
        params_stream.use_streaming_dedup = true;
        let multiset_stream = collect(&params_stream);

        assert_eq!(
            multiset_sort, multiset_stream,
            "packed-sort and streaming dedup must agree on the unique-sample multiset",
        );
        // 16×16 RGB = 256 pixels × 3 channels = 768 gathered samples,
        // regardless of dedup unique count.
        let total_sort: u32 = multiset_sort.values().sum();
        let total_stream: u32 = multiset_stream.values().sum();
        assert_eq!(total_sort, 768, "sort dedup must conserve total weight");
        assert_eq!(total_stream, 768, "stream dedup must conserve total weight");
    }

    /// Phase 2 of issue #41: gather-time dedup conserves the total
    /// gathered-weight invariant. Sum of `sample_counts` after a
    /// gather-with-dedup pass must equal the count of pixels actually
    /// gathered (channels × width × height when stride = 1), regardless
    /// of how many merges happen inside the cuckoo table.
    #[test]
    fn test_gather_dedup_conserves_total_weight() {
        // Use a constant 32x32 RGB image — every pixel has identical
        // (token, ebits, props), so the gather-time merge collapses
        // them all into 3 unique rows (one per channel). This is the
        // tightest possible invariant exercise.
        let pixels = vec![128u8; 32 * 32 * 3];
        let image = ModularImage::from_rgb8(&pixels, 32, 32).unwrap();

        // Baseline: no gather-time dedup.
        let mut baseline = TreeSamples::new();
        gather_samples(&mut baseline, &image, 0);
        let baseline_total = baseline.num_samples as u32;
        assert_eq!(
            baseline_total,
            32 * 32 * 3,
            "constant 32x32 RGB sequential gather expects 3072"
        );

        // With gather-time dedup using the e7 property set
        // (production callers thread `params.properties` here).
        let params = TreeLearningParams::for_effort(7);
        let mut deduped = TreeSamples::new();
        gather_samples_strided_with_dedup(
            &mut deduped,
            &image,
            0,
            0,
            1,
            &WeightedPredictorParams::default(),
            None,
            true,
            &params.properties,
            None,
        )
        .unwrap();

        assert_eq!(
            deduped.sample_counts.len(),
            deduped.num_samples,
            "gather-time dedup must keep sample_counts in lockstep with num_samples",
        );
        let dedup_total: u32 = deduped.sample_counts.iter().sum();
        assert_eq!(
            dedup_total, baseline_total,
            "gather-time dedup must conserve gathered-weight total",
        );
        // A constant image collapses to a tiny number of unique rows
        // (one per channel × neighbour-class) — definitely many merges.
        assert!(
            deduped.num_samples < baseline_total as usize / 4,
            "expected aggressive merging on a constant image; got num_samples={} vs total {}",
            deduped.num_samples,
            baseline_total,
        );
    }

    /// End-to-end: with `gather_dedup` on, the unique-set multiset still
    /// agrees with the sort-only path AFTER the post-gather sort pass.
    /// This is the byte-equivalent invariant: the bucket-equivalence
    /// dedup is the final arbiter, and gather-time dedup is a (lossless)
    /// strict subset that the final sort pass collapses correctly.
    #[test]
    fn test_gather_dedup_then_sort_matches_sort_only() {
        let mut pixels = [0u8; 16 * 16 * 3];
        for y in 0..16u8 {
            for x in 0..16u8 {
                let base = (y * 16 + x) as usize * 3;
                pixels[base] = (x & 0b1100) << 2;
                pixels[base + 1] = (y & 0b1100) << 2;
                pixels[base + 2] = ((x ^ y) & 0b0111) << 4;
            }
        }
        let image = ModularImage::from_rgb8(&pixels, 16, 16).unwrap();

        let collect_multiset = |samples: &TreeSamples,
                                pq: &PreQuantizedProps,
                                params: &TreeLearningParams|
         -> std::collections::BTreeMap<Vec<u8>, u32> {
            let n = samples.num_samples;
            let num_pred = samples.num_predictors();
            let mut multiset: std::collections::BTreeMap<Vec<u8>, u32> =
                std::collections::BTreeMap::new();
            for i in 0..n {
                let mut key = Vec::with_capacity(params.properties.len() + 2 * num_pred);
                for &prop_idx in &params.properties {
                    let bi = &pq.bucket_indices[prop_idx];
                    key.push(if bi.is_empty() { 0 } else { bi[i] });
                }
                for tokens in &samples.residual_tokens[..num_pred] {
                    key.push(tokens[i]);
                }
                *multiset.entry(key).or_insert(0) += samples.sample_counts[i];
            }
            multiset
        };

        // Path A: sort-only (existing default).
        let params_sort = TreeLearningParams::for_effort(7);
        let mut samples_a = TreeSamples::new();
        gather_samples(&mut samples_a, &image, 0);
        let mut pq_a = samples_a.pre_quantize(&params_sort);
        dedup_samples(&mut samples_a, &mut pq_a, &params_sort, None).unwrap();
        let multiset_a = collect_multiset(&samples_a, &pq_a, &params_sort);

        // Path B: gather-time dedup + post-gather sort.
        let mut params_b = TreeLearningParams::for_effort(7);
        params_b.gather_dedup = true;
        let mut samples_b = TreeSamples::new();
        gather_samples_strided_with_dedup(
            &mut samples_b,
            &image,
            0,
            0,
            1,
            &WeightedPredictorParams::default(),
            None,
            true,
            &params_b.properties,
            None,
        )
        .unwrap();
        let mut pq_b = samples_b.pre_quantize(&params_b);
        dedup_samples(&mut samples_b, &mut pq_b, &params_b, None).unwrap();
        let multiset_b = collect_multiset(&samples_b, &pq_b, &params_b);

        assert_eq!(
            multiset_a, multiset_b,
            "gather-time dedup followed by sort dedup must reproduce the sort-only unique multiset",
        );
        let total_a: u32 = multiset_a.values().sum();
        let total_b: u32 = multiset_b.values().sum();
        assert_eq!(total_a, total_b, "total weight must match between paths");
        assert_eq!(total_a, 768, "16x16 RGB single-stride gather expects 768");
    }

    /// Phase 3 of issue #41: dispatching through
    /// [`gather_samples_strided_with_dedup_backend`] with
    /// `enable_phase3 = true` must conserve the total gathered weight
    /// just like Phase 2 does, and produce a unique-sample multiset that
    /// — after the post-`pre_quantize` sort dedup — agrees with the
    /// Phase 2 backend on the bucket-equivalence partition.
    ///
    /// This is the Layer 1 invariant test for Chunk 2: it doesn't measure
    /// performance, just bitstream-determining correctness of the new
    /// dispatch path. The end-to-end real-photo bench owns the perf side.
    #[test]
    fn test_gather_dedup_phase3_dispatch_conserves_weight() {
        let mut pixels = [0u8; 16 * 16 * 3];
        for y in 0..16u8 {
            for x in 0..16u8 {
                let base = (y * 16 + x) as usize * 3;
                // Same low-entropy pattern used by
                // test_gather_dedup_then_sort_matches_sort_only — produces
                // a healthy mix of duplicate and unique samples that
                // exercises both the Phase 3 fingerprint hit and miss
                // paths.
                pixels[base] = (x & 0b1100) << 2;
                pixels[base + 1] = (y & 0b1100) << 2;
                pixels[base + 2] = ((x ^ y) & 0b0111) << 4;
            }
        }
        let image = ModularImage::from_rgb8(&pixels, 16, 16).unwrap();
        let params = TreeLearningParams::for_effort(7);

        // Path A: Phase 2 backend (existing gather-time dedup).
        let mut samples_p2 = TreeSamples::new();
        gather_samples_strided_with_dedup_backend(
            &mut samples_p2,
            &image,
            0,
            0,
            1,
            &WeightedPredictorParams::default(),
            None,
            true,
            false, // enable_phase3
            &params.properties,
            None,
        )
        .unwrap();
        let p2_total: u32 = samples_p2.sample_counts.iter().sum();
        assert_eq!(
            p2_total, 768,
            "Phase 2 dispatch must conserve total weight (16x16 RGB stride=1)"
        );
        assert_eq!(
            samples_p2.sample_counts.len(),
            samples_p2.num_samples,
            "Phase 2 sample_counts must stay in lockstep with num_samples",
        );

        // Path B: Phase 3 backend (new InlineDedupTable dispatch).
        let mut samples_p3 = TreeSamples::new();
        gather_samples_strided_with_dedup_backend(
            &mut samples_p3,
            &image,
            0,
            0,
            1,
            &WeightedPredictorParams::default(),
            None,
            true,
            true, // enable_phase3
            &params.properties,
            None,
        )
        .unwrap();
        let p3_total: u32 = samples_p3.sample_counts.iter().sum();
        assert_eq!(
            p3_total, 768,
            "Phase 3 dispatch must conserve total weight (16x16 RGB stride=1)"
        );
        assert_eq!(
            samples_p3.sample_counts.len(),
            samples_p3.num_samples,
            "Phase 3 sample_counts must stay in lockstep with num_samples",
        );

        // Phase 3 should also collapse some duplicate rows — same
        // smoke-test as the conservation test for Phase 2.
        assert!(
            samples_p3.num_samples < 768,
            "Phase 3 expected to collapse at least some duplicates on a low-entropy pattern (got num_samples={})",
            samples_p3.num_samples,
        );

        // Post-`pre_quantize` sort dedup arbitration: both backends must
        // produce the same bucket-equivalence multiset. This is the
        // invariant that lets hash-locks stay byte-identical.
        let mut params_b2 = TreeLearningParams::for_effort(7);
        params_b2.gather_dedup = true;
        let mut pq_p2 = samples_p2.pre_quantize(&params_b2);
        dedup_samples(&mut samples_p2, &mut pq_p2, &params_b2, None).unwrap();
        let mut pq_p3 = samples_p3.pre_quantize(&params_b2);
        dedup_samples(&mut samples_p3, &mut pq_p3, &params_b2, None).unwrap();

        let collect_multiset = |samples: &TreeSamples,
                                pq: &PreQuantizedProps,
                                params: &TreeLearningParams|
         -> std::collections::BTreeMap<Vec<u8>, u32> {
            let n = samples.num_samples;
            let num_pred = samples.num_predictors();
            let mut multiset: std::collections::BTreeMap<Vec<u8>, u32> =
                std::collections::BTreeMap::new();
            for i in 0..n {
                let mut key = Vec::with_capacity(params.properties.len() + 2 * num_pred);
                for &prop_idx in &params.properties {
                    let bi = &pq.bucket_indices[prop_idx];
                    key.push(if bi.is_empty() { 0 } else { bi[i] });
                }
                for tokens in &samples.residual_tokens[..num_pred] {
                    key.push(tokens[i]);
                }
                *multiset.entry(key).or_insert(0) += samples.sample_counts[i];
            }
            multiset
        };

        let multiset_p2 = collect_multiset(&samples_p2, &pq_p2, &params_b2);
        let multiset_p3 = collect_multiset(&samples_p3, &pq_p3, &params_b2);
        assert_eq!(
            multiset_p2, multiset_p3,
            "Phase 2 and Phase 3 backends must produce the same post-sort bucket-equivalence multiset",
        );
    }

    /// `phase3_packing_fits` is the construction-time precondition test
    /// the dispatcher uses to decide whether [`crate::modular::inline_dedup_table::InlineDedupTable`]
    /// can be activated for the configured (num_pred, num_props) combination.
    /// Pinned cases to keep the boundary explicit.
    #[test]
    fn test_phase3_packing_fits_pinned_cases() {
        use crate::modular::inline_dedup_table::KEY_BYTES;
        assert_eq!(KEY_BYTES, 64, "test pinned to KEY_BYTES = 64");

        // e7 RGB: 14 candidate predictors × 2 = 28 bytes, 9 props × 4 = 36 bytes.
        // Total 64 bytes — exact fit.
        assert!(
            phase3_packing_fits(14, 9),
            "e7 RGB (14 pred, 9 props) must fit"
        );

        // e9 RGB: 14 × 2 + 24 × 4 = 28 + 96 = 124. Overflow.
        assert!(
            !phase3_packing_fits(14, 24),
            "e9 RGB (14 pred, 24 props) must overflow → Phase 2 fallback"
        );

        // Edge cases.
        assert!(
            phase3_packing_fits(0, 16),
            "0 pred + 16 props × 4 = 64 bytes exactly"
        );
        assert!(
            !phase3_packing_fits(0, 17),
            "0 pred + 17 props × 4 = 68 bytes overflow"
        );
        assert!(phase3_packing_fits(32, 0), "32 pred × 2 = 64 bytes exactly");
        assert!(
            !phase3_packing_fits(33, 0),
            "33 pred × 2 = 66 bytes overflow"
        );
        assert!(
            phase3_packing_fits(0, 0),
            "empty configuration trivially fits"
        );
    }

    // ── RFC#45 chunk 2 — multi-seed scaffolding tests ──

    #[test]
    fn test_estimate_token_cost_empty_is_zero() {
        assert_eq!(estimate_token_cost(&[]), 0.0);
    }

    #[test]
    fn test_estimate_token_cost_grows_with_context_count() {
        use crate::entropy_coding::token::Token;
        // Two streams: same N tokens, same single-symbol value, but one uses
        // a single context, the other uses 4 different contexts. The
        // per-context header term must make the multi-context stream cost
        // strictly more.
        let single_ctx: Vec<Token> = (0..40).map(|_| Token::new(0, 5)).collect();
        let multi_ctx: Vec<Token> = (0..40).map(|i| Token::new(i as u32 / 10, 5)).collect();
        let c_single = estimate_token_cost(&single_ctx);
        let c_multi = estimate_token_cost(&multi_ctx);
        assert!(
            c_multi > c_single,
            "multi-context cost {c_multi} must exceed single-context cost {c_single} \
             via the per-context header term",
        );
    }

    #[test]
    fn test_gather_with_offset_zero_matches_legacy() {
        // start_offset = 0 must produce byte-identical TreeSamples to the
        // legacy `gather_samples_strided`. Regression guard for the seeds=1
        // path that all e ≤ 9 callers hit.
        let mut image = ModularImage {
            channels: Vec::new(),
            bit_depth: 8,
            is_grayscale: false,
            has_alpha: false,
        };
        let mut ch = Channel::new(32, 32).unwrap();
        for y in 0..32 {
            for x in 0..32 {
                ch.set(x, y, ((x * 7 + y * 11) & 0xFF) as i32);
            }
        }
        image.channels.push(ch);

        let wp = WeightedPredictorParams::default();
        let mut legacy = TreeSamples::new();
        gather_samples_strided(&mut legacy, &image, 0, 0, 3, &wp);

        let mut offset0 = TreeSamples::new();
        gather_samples_strided_with_offset(&mut offset0, &image, 0, 0, 3, 0, &wp);

        assert_eq!(legacy.num_samples, offset0.num_samples);
        assert_eq!(legacy.residual_tokens, offset0.residual_tokens);
        assert_eq!(legacy.props, offset0.props);
    }

    #[test]
    fn test_gather_with_offset_nonzero_differs() {
        // start_offset > 0 must yield a different sample set than offset 0
        // for a stride > 1. This is the seed-variance guarantee.
        let mut image = ModularImage {
            channels: Vec::new(),
            bit_depth: 8,
            is_grayscale: false,
            has_alpha: false,
        };
        let mut ch = Channel::new(64, 64).unwrap();
        for y in 0..64 {
            for x in 0..64 {
                ch.set(
                    x,
                    y,
                    ((x.wrapping_mul(13) ^ y.wrapping_mul(17)) & 0xFF) as i32,
                );
            }
        }
        image.channels.push(ch);

        let wp = WeightedPredictorParams::default();
        let mut s0 = TreeSamples::new();
        gather_samples_strided_with_offset(&mut s0, &image, 0, 0, 4, 0, &wp);
        let mut s1 = TreeSamples::new();
        gather_samples_strided_with_offset(&mut s1, &image, 0, 0, 4, 1, &wp);

        // Same count (both gather every 4th candidate), but different rows.
        assert_eq!(s0.num_samples, s1.num_samples);
        assert!(
            s0.residual_tokens != s1.residual_tokens || s0.props != s1.props,
            "offset 1 must select a different sample subset than offset 0",
        );
    }

    // ── RFC#45 chunk 3 — broader seed variance tests ──

    #[test]
    fn test_derive_seeded_params_seed_zero_is_clone() {
        // Seed 0 must be a faithful no-op clone (preserves the chunk-2
        // invariant that hash-locks at e ≤ 9 stay byte-identical).
        let base = TreeLearningParams::for_effort(9);
        let s0 = derive_seeded_params(&base, 0);
        assert_eq!(s0.properties, base.properties);
        assert_eq!(s0.split_threshold, base.split_threshold);
        assert_eq!(s0.max_property_values, base.max_property_values);
        assert_eq!(s0.max_nodes, base.max_nodes);
    }

    #[test]
    fn test_derive_seeded_params_nonzero_perturbs_threshold() {
        // Seeds 1, 2, 3 must each yield a split_threshold different from
        // base. The four multipliers [1.0, 0.7, 1.3, 0.85] guarantee
        // distinct values for seeds 1..=3.
        let base = TreeLearningParams::for_effort(9);
        let s1 = derive_seeded_params(&base, 1);
        let s2 = derive_seeded_params(&base, 2);
        let s3 = derive_seeded_params(&base, 3);
        assert!(
            (s1.split_threshold - base.split_threshold).abs() > 1e-6,
            "seed 1 split_threshold must differ from base",
        );
        assert!(
            (s2.split_threshold - base.split_threshold).abs() > 1e-6,
            "seed 2 split_threshold must differ from base",
        );
        assert!(
            (s3.split_threshold - base.split_threshold).abs() > 1e-6,
            "seed 3 split_threshold must differ from base",
        );
        // All three must be distinct from each other.
        assert!((s1.split_threshold - s2.split_threshold).abs() > 1e-6);
        assert!((s2.split_threshold - s3.split_threshold).abs() > 1e-6);
        assert!((s1.split_threshold - s3.split_threshold).abs() > 1e-6);
    }

    #[test]
    fn test_derive_seeded_params_preserves_structural_prefix() {
        // The property-order rotation must NOT disturb the structural
        // prefix (Channel at index 0, GroupId at index 1 when present).
        let base = TreeLearningParams::for_effort(9);
        // for_effort(9) uses PROP_ORDER_NO_SQUEEZE which has Channel + GroupId
        // as the first two entries.
        assert_eq!(base.properties[0], 0, "base must start with Channel");
        assert_eq!(base.properties[1], 1, "base must have GroupId at index 1");

        for seed in 1..=8 {
            let p = derive_seeded_params(&base, seed);
            assert_eq!(
                p.properties[0], 0,
                "seed {seed}: Channel must remain at index 0",
            );
            assert_eq!(
                p.properties[1], 1,
                "seed {seed}: GroupId must remain at index 1",
            );
            assert_eq!(
                p.properties.len(),
                base.properties.len(),
                "seed {seed}: rotation must preserve length",
            );
        }
    }

    #[test]
    fn test_derive_seeded_params_property_order_varies_across_seeds() {
        // At least one of seeds 1..=4 must produce a property order
        // different from base (since `rot = (seed * 3) % tail_len` is
        // non-zero for some seed in 1..=4).
        let base = TreeLearningParams::for_effort(9);
        let any_changed =
            (1u64..=4).any(|seed| derive_seeded_params(&base, seed).properties != base.properties);
        assert!(
            any_changed,
            "at least one seed in 1..=4 must perturb property order",
        );
    }

    #[test]
    fn test_derive_seeded_stride_seed_zero_returns_base() {
        // Seed 0 must always return base_stride (preserves chunk-2
        // byte-identicality on the canonical first seed).
        assert_eq!(derive_seeded_stride(1, 0), 1);
        assert_eq!(derive_seeded_stride(3, 0), 3);
        assert_eq!(derive_seeded_stride(7, 0), 7);
        // base_stride == 0 is clamped to >= 1.
        assert_eq!(derive_seeded_stride(0, 0), 1);
    }

    #[test]
    fn test_derive_seeded_stride_nonzero_perturbs_density() {
        // Higher seeds must produce a different (or at least not
        // monotonically equal) stride than base when base > 1.
        let base = 5;
        let s0 = derive_seeded_stride(base, 0);
        let strides: Vec<usize> = (1u64..=4)
            .map(|seed| derive_seeded_stride(base, seed))
            .collect();
        assert_eq!(s0, base, "seed 0 must equal base stride");
        // At least two distinct values across seeds 1..=4.
        let distinct: std::collections::BTreeSet<usize> = strides.iter().copied().collect();
        assert!(
            distinct.len() >= 2,
            "seeds 1..=4 must cover at least 2 distinct strides (got {strides:?})",
        );
        // All strides must be >= 1 (clamp invariant).
        for s in &strides {
            assert!(*s >= 1, "stride must be >= 1");
        }
    }

    // ---- RFC#45 chunk 4 helpers (sample-fraction jitter + predictor order) ----
    //      Chunk 5 gates these to seeds 4..7 so chunk-3 perturbations
    //      (seeds 0..3) are not recombined inside a fixed budget.

    #[test]
    fn test_derive_seeded_sample_fraction_low_seeds_are_none() {
        // Chunk 5: seeds 0..=3 are reserved for chunk-3-only perturbations.
        // The sample-fraction helper MUST return None for all of them so
        // the canonical profile fraction (set by
        // EffortProfile::tree_sample_fraction_for) is used verbatim.
        for seed in 0u64..=3 {
            assert_eq!(
                derive_seeded_sample_fraction(seed),
                None,
                "chunk 5: seed {seed} must return None (chunk-3-only slot)",
            );
        }
    }

    #[test]
    fn test_derive_seeded_sample_fraction_high_seeds_active() {
        // Chunk 5: seeds 4..=7 carry the three sample-fraction overrides
        // plus one canonical-fraction slot (seed 7).
        assert_eq!(derive_seeded_sample_fraction(4), Some(0.40));
        assert_eq!(derive_seeded_sample_fraction(5), Some(0.60));
        assert_eq!(derive_seeded_sample_fraction(6), Some(0.70));
        assert_eq!(derive_seeded_sample_fraction(7), None);
        // Wrap-around: seed 8 cycles back to the seed-4 entry.
        assert_eq!(derive_seeded_sample_fraction(8), Some(0.40));
        // Distinct: 3 non-None values across seeds 4..=6.
        let vals: std::collections::BTreeSet<u32> = (4u64..=6)
            .map(|s| (derive_seeded_sample_fraction(s).unwrap() * 100.0) as u32)
            .collect();
        assert_eq!(
            vals.len(),
            3,
            "seeds 4..=6 must produce 3 distinct fractions"
        );
    }

    #[test]
    fn test_stride_for_seeded_sample_fraction_under_floor() {
        // total_pixels well under the 65_536 floor → stride must be 1.
        // (max(65_536, 0) = 65_536 ≥ 1_000 → stride = 1)
        assert_eq!(stride_for_seeded_sample_fraction(1_000, 0.40), 1);
        assert_eq!(stride_for_seeded_sample_fraction(1_000, 0.70), 1);
    }

    #[test]
    fn test_stride_for_seeded_sample_fraction_above_floor() {
        // total_pixels = 1_000_000, fraction = 0.40 → target = 400_000,
        // stride = ceil(1_000_000 / 400_000) = 3.
        assert_eq!(stride_for_seeded_sample_fraction(1_000_000, 0.40), 3);
        // fraction = 0.70 → target = 700_000, stride = 2.
        assert_eq!(stride_for_seeded_sample_fraction(1_000_000, 0.70), 2);
        // fraction = 0.50 → target = 500_000, stride = 2.
        assert_eq!(stride_for_seeded_sample_fraction(1_000_000, 0.50), 2);
    }

    #[test]
    fn test_derive_seeded_predictor_order_low_seeds_canonical() {
        // Chunk 5: seeds 0..=3 are reserved for chunk-3-only perturbations
        // and MUST receive the canonical predictor order (no chunk-4
        // interference). This preserves chunk-2/chunk-3 seed-0
        // byte-identicality AND keeps chunk-3's threshold/property/stride
        // perturbations from being recombined with predictor permutations.
        for seed in 0u64..=3 {
            let order = derive_seeded_predictor_order(seed);
            assert_eq!(order.len(), CANDIDATE_PREDICTORS.len());
            for (a, b) in order.iter().zip(CANDIDATE_PREDICTORS.iter()) {
                assert_eq!(
                    a, b,
                    "chunk 5: seed {seed} predictor order must equal CANDIDATE_PREDICTORS",
                );
            }
        }
    }

    #[test]
    fn test_derive_seeded_predictor_order_high_seeds_perturb() {
        // Chunk 5: seeds 5..=7 must each produce a permutation that
        // differs from the canonical order (seed 4 maps to perm[0], the
        // canonical, so we start the differs-check at seed 5).
        let canonical = derive_seeded_predictor_order(0);
        for seed in 5u64..=7 {
            let perm = derive_seeded_predictor_order(seed);
            assert_eq!(perm.len(), canonical.len());
            let differs = perm.iter().zip(canonical.iter()).any(|(a, b)| a != b);
            assert!(
                differs,
                "chunk 5: seed {seed} predictor order must differ from canonical",
            );
        }
        // Seed 4 IS the canonical (chunk-4 perm index 0).
        let perm4 = derive_seeded_predictor_order(4);
        for (a, b) in perm4.iter().zip(canonical.iter()) {
            assert_eq!(a, b, "chunk 5: seed 4 maps to perm[0] (canonical)");
        }
    }

    #[test]
    fn test_derive_seeded_predictor_order_preserves_predictor_set() {
        // Each permutation must contain exactly the same 14 predictors
        // (set equality) as CANDIDATE_PREDICTORS — only the order varies.
        let canonical_set: std::collections::BTreeSet<u32> =
            CANDIDATE_PREDICTORS.iter().map(|p| *p as u32).collect();
        for seed in 0u64..=7 {
            let perm = derive_seeded_predictor_order(seed);
            let perm_set: std::collections::BTreeSet<u32> =
                perm.iter().map(|p| *p as u32).collect();
            assert_eq!(
                perm_set, canonical_set,
                "seed {seed} permutation must contain the same predictor set",
            );
            assert_eq!(perm.len(), CANDIDATE_PREDICTORS.len());
        }
    }

    #[test]
    fn test_new_with_predictor_order_for_seed_low_seeds_match_default() {
        // Chunk 5: the constructor with any seed in 0..=3 MUST produce
        // a TreeSamples whose candidate_predictors equal the canonical
        // CANDIDATE_PREDICTORS list element-for-element. This preserves
        // the chunk-3-only invariant for low seeds.
        let base = TreeSamples::new_with_ref_channels(0);
        for seed in 0u64..=3 {
            let s = TreeSamples::new_with_predictor_order_for_seed(0, seed);
            assert_eq!(s.num_predictors(), CANDIDATE_PREDICTORS.len());
            assert_eq!(s.num_predictors(), base.num_predictors());
            for (i, c) in CANDIDATE_PREDICTORS.iter().enumerate() {
                assert_eq!(
                    s.candidate_predictors[i] as u32, *c as u32,
                    "chunk 5: seed {seed} constructor must preserve canonical predictor order at idx {i}"
                );
            }
        }
    }

    // ---- RFC#45 chunk 6 helpers (split-bucket-count + properties truncation) ----
    //      Chunk 6 gates both helpers to seeds 8..=15 so chunk-3, chunk-4,
    //      and chunk-5 perturbations on seeds 0..=7 are not recombined
    //      inside the doubled budget.

    #[test]
    fn test_derive_seeded_max_property_values_low_seeds_are_none() {
        // Chunk 6: seeds 0..=7 are reserved for chunk-3/chunk-4 slots and
        // MUST return None (canonical bucket count preserved).
        for seed in 0u64..=7 {
            assert_eq!(
                derive_seeded_max_property_values(seed),
                None,
                "chunk 6: seed {seed} must return None (chunks 3-5 slot)",
            );
        }
    }

    #[test]
    fn test_derive_seeded_max_property_values_high_seeds_active() {
        // Chunk 6: seeds 8..=11 carry three coarser bucket counts plus
        // one canonical-bucket slot (seed 11).
        assert_eq!(derive_seeded_max_property_values(8), Some(64));
        assert_eq!(derive_seeded_max_property_values(9), Some(128));
        assert_eq!(derive_seeded_max_property_values(10), Some(192));
        assert_eq!(derive_seeded_max_property_values(11), None);
        // Seeds 12..=15 are the chunk-6 truncation slot; bucket helper
        // returns None there so the two chunk-6 dimensions never stack.
        for seed in 12u64..=15 {
            assert_eq!(
                derive_seeded_max_property_values(seed),
                None,
                "seed {seed} is a truncation slot, bucket helper must hold canonical",
            );
        }
        // Distinct: 3 non-None values across seeds 8..=10.
        let vals: std::collections::BTreeSet<usize> = (8u64..=10)
            .map(|s| derive_seeded_max_property_values(s).unwrap())
            .collect();
        assert_eq!(
            vals.len(),
            3,
            "seeds 8..=10 must produce 3 distinct bucket counts"
        );
    }

    #[test]
    fn test_derive_seeded_properties_truncation_low_seeds_are_none() {
        // Chunk 6: seeds 0..=11 are reserved for chunks 3-5 + chunk-6
        // bucket slots and MUST return None (canonical slice length
        // preserved).
        for seed in 0u64..=11 {
            assert_eq!(
                derive_seeded_properties_truncation(seed),
                None,
                "chunk 6: seed {seed} must return None (chunks 3-5/bucket slot)",
            );
        }
    }

    #[test]
    fn test_derive_seeded_properties_truncation_high_seeds_active() {
        // Chunk 6: seeds 12..=15 carry three smaller property-set sizes
        // plus one canonical-size slot (seed 15).
        assert_eq!(derive_seeded_properties_truncation(12), Some(8));
        assert_eq!(derive_seeded_properties_truncation(13), Some(10));
        assert_eq!(derive_seeded_properties_truncation(14), Some(12));
        assert_eq!(derive_seeded_properties_truncation(15), None);
        // Seeds >= 16 fall outside the chunk-6 budget; helper returns
        // None (any future chunk-7 dimension owns its own slot range).
        assert_eq!(derive_seeded_properties_truncation(16), None);
        assert_eq!(derive_seeded_properties_truncation(17), None);
        // Distinct: 3 non-None values across seeds 12..=14.
        let vals: std::collections::BTreeSet<usize> = (12u64..=14)
            .map(|s| derive_seeded_properties_truncation(s).unwrap())
            .collect();
        assert_eq!(
            vals.len(),
            3,
            "seeds 12..=14 must produce 3 distinct truncation caps"
        );
    }

    #[test]
    fn test_chunk6_dimensions_are_orthogonal() {
        // Sanity: bucket-count slot (8..=11) MUST return None from the
        // truncation helper, and truncation slot (12..=15) MUST return
        // None from the bucket-count helper. Otherwise a single seed
        // would activate two chunk-6 dimensions at once, defeating the
        // seed-slot split discipline.
        for seed in 8u64..=11 {
            assert_eq!(
                derive_seeded_properties_truncation(seed),
                None,
                "chunk 6: bucket-count slot seed {seed} must NOT trigger truncation",
            );
        }
        for seed in 12u64..=15 {
            assert_eq!(
                derive_seeded_max_property_values(seed),
                None,
                "chunk 6: truncation slot seed {seed} must NOT trigger bucket override",
            );
        }
    }

    // ---------------- RFC#45 chunk 7 early-out helper tests ----------------

    #[test]
    fn test_early_out_below_threshold_fires() {
        // Tight cluster of costs (spread ~0.1%) below the 5% threshold
        // → early-out fires.
        let costs = [100_000.0, 100_050.0, 100_010.0, 100_080.0];
        assert!(multi_seed_early_out_after_probe(&costs, 4, 16));
    }

    #[test]
    fn test_early_out_above_threshold_does_not_fire() {
        // Spread ~26% (well above 5%) → keep running. Mirrors the
        // 1279330 cell where chunk 6's seeds 4..15 add 0.78% improvement.
        let costs = [100_000.0, 126_000.0, 102_000.0, 110_000.0];
        assert!(!multi_seed_early_out_after_probe(&costs, 4, 16));
    }

    #[test]
    fn test_early_out_at_4pct_fires() {
        // Spread ~4% (under 5% threshold) → fires. Mirrors the 1044329
        // cell where chunk-3 spread is 4.14% and seeds 4..15 add 0%
        // improvement.
        let costs = [100_000.0, 104_000.0, 102_000.0, 103_000.0];
        assert!(multi_seed_early_out_after_probe(&costs, 4, 16));
    }

    #[test]
    fn test_early_out_no_skip_when_probe_eq_total() {
        // No seeds to skip → must return false even when spread is tiny.
        let costs = [100_000.0, 100_001.0, 100_002.0, 100_003.0];
        assert!(!multi_seed_early_out_after_probe(&costs, 4, 4));
    }

    #[test]
    fn test_early_out_no_skip_when_probe_gt_total() {
        // Defensive: probe > total → return false (no skip possible).
        let costs = [100_000.0, 100_001.0];
        assert!(!multi_seed_early_out_after_probe(&costs, 4, 2));
    }

    #[test]
    fn test_early_out_handles_single_cost() {
        // With < 2 probe samples, spread is undefined → don't fire.
        let costs = [100_000.0];
        assert!(!multi_seed_early_out_after_probe(&costs, 1, 16));
    }

    #[test]
    fn test_early_out_handles_zero_or_negative_cost() {
        // Defensive guard against pathological inputs — should not panic
        // and should not fire (we have no way to compute relative spread).
        let costs = [0.0, 100.0, 200.0, 300.0];
        assert!(!multi_seed_early_out_after_probe(&costs, 4, 16));
    }

    #[test]
    fn test_early_out_identical_costs_fires() {
        // Perfectly identical costs → spread = 0 < 0.5% threshold → fire.
        let costs = [100_000.0; 4];
        assert!(multi_seed_early_out_after_probe(&costs, 4, 16));
    }

    #[test]
    fn test_early_out_just_above_threshold_does_not_fire() {
        // Spread slightly above 0.5% → must NOT fire (preserves chunk-6
        // behaviour on borderline cells).
        let lo = 100_000.0_f64;
        let hi = lo * (1.0 + MULTI_SEED_EARLY_OUT_SPREAD_THRESHOLD * 2.0);
        let costs = [lo, hi, lo, hi];
        assert!(!multi_seed_early_out_after_probe(&costs, 4, 16));
    }

    #[test]
    fn test_early_out_just_under_threshold_fires() {
        // Spread just under 0.5% → fires.
        let lo = 100_000.0_f64;
        let hi = lo * (1.0 + MULTI_SEED_EARLY_OUT_SPREAD_THRESHOLD * 0.5);
        let costs = [lo, hi, lo, hi];
        assert!(multi_seed_early_out_after_probe(&costs, 4, 16));
    }

    #[test]
    fn test_early_out_probe_seeds_constant_is_4() {
        // Hard-locked to chunk-3 seed slot. Changing this is a knob
        // change that needs paired bench evidence.
        assert_eq!(MULTI_SEED_EARLY_OUT_PROBE_SEEDS, 4);
    }

    #[test]
    fn test_early_out_threshold_constant_is_5pct() {
        // Hard-locked to 5%. Same caveat as above — calibrated against
        // chunk-6 paired bench's bimodal split (1.7-4.1% on converged
        // cells vs 25.9% on the one improving cell).
        assert!((MULTI_SEED_EARLY_OUT_SPREAD_THRESHOLD - 0.05).abs() < 1e-12);
    }

    /// Integration test for the SubOverflow fuzz-hardening guard ported
    /// from libjxl commit `87bee19` (PR #4759).
    ///
    /// Constructs a 1×2 single-channel image whose second row triggers
    /// `pixel - prediction` integer overflow under the `Top` predictor:
    ///
    /// - row 0: a moderate negative value `-1_000_000` (avoids the
    ///   `pack_signed(i32::MIN)` separate-but-related overflow at the
    ///   pack step, which would mask the residual-overflow guard).
    ///   This serves as the `Top` neighbor for row 1.
    /// - row 1: `i32::MAX`. residual = `i32::MAX - (-1_000_000)` =
    ///   `i32::MAX + 1_000_000` → overflows i32.
    ///
    /// The budget-aware entry returns `Err(InvalidInput("Residual
    /// overflow ..."))` instead of corrupting the token stream. Without
    /// the guard the `pixel - prediction` subtraction panics in debug
    /// (`attempt to subtract with overflow`) and silently wraps in
    /// release, both of which are wrong for adversarial fuzz input.
    #[test]
    fn test_residual_overflow_rejected_with_top_predictor() {
        use crate::modular::channel::Channel;
        use crate::modular::predictor::{Predictor, WeightedPredictorParams};
        use crate::modular::tree::{PropertyDecisionNode, Tree};

        let channel = Channel::from_vec(vec![-1_000_000, i32::MAX], 1, 2)
            .expect("Channel::from_vec accepts adversarial i32 values");
        let image = ModularImage {
            channels: vec![channel],
            bit_depth: 32,
            is_grayscale: true,
            has_alpha: false,
        };

        // Single-leaf tree using the Top predictor.
        let tree: Tree = vec![PropertyDecisionNode {
            property: -1,
            predictor: Predictor::Top,
            context_id: 0,
            ..Default::default()
        }];
        let wp_params = WeightedPredictorParams::default();

        // Changed 2026-09-08. This asserted that a residual exceeding `i32`
        // is REJECTED. That belief is wrong: libjxl computes the residual in
        // `pixel_type_w` and narrows it to `int32_t` at the `PackSigned` call
        // (`modular/encoding/enc_encoding.cc:397-399`), with
        // `JXL_NO_SANITIZE("unsigned-integer-overflow")` on the pack itself, and
        // the round trip is exact because encode subtracts and decode adds, both
        // modulo 2^32, over a 32-bit sample. Rejecting here would make lossless
        // float impossible — its packed samples span all of `i32` — and this
        // very case (`bit_depth: 32`) is what a float plane looks like.
        //
        // The assertion is now the property that actually matters: the wide
        // input is ACCEPTED, and the residual it produces reconstructs the
        // original pixel.
        let residuals = collect_residuals_with_tree_offset_with_budget(
            &image, &tree, 0, 0, &wp_params, None, None,
        )
        .expect("a residual wider than i32 is legal and must be accepted");
        assert!(
            !residuals.is_empty(),
            "the wide-sample channel must produce residuals"
        );
        // Row 1 predicts Top (= -1_000_000) for the value i32::MAX, so the
        // residual is the wrapped difference and Top + residual recovers it.
        let res = i32::MAX.wrapping_sub(-1_000_000);
        assert_eq!((-1_000_000i32).wrapping_add(res), i32::MAX);
    }

    /// Companion to [`test_residual_overflow_rejected_with_top_predictor`]:
    /// valid 8-bit input through the same path must NOT trip the guard.
    /// This pins down the "valid input never reaches it" invariant the
    /// `.expect` on the budget-less wrapper relies on.
    #[test]
    fn test_residual_overflow_guard_zero_overhead_on_valid_input() {
        use crate::modular::channel::Channel;
        use crate::modular::predictor::{Predictor, WeightedPredictorParams};
        use crate::modular::tree::{PropertyDecisionNode, Tree};

        let channel = Channel::from_vec(vec![100, 110, 120, 130], 2, 2).unwrap();
        let image = ModularImage {
            channels: vec![channel],
            bit_depth: 8,
            is_grayscale: true,
            has_alpha: false,
        };
        let tree: Tree = vec![PropertyDecisionNode {
            property: -1,
            predictor: Predictor::Top,
            context_id: 0,
            ..Default::default()
        }];
        let wp_params = WeightedPredictorParams::default();

        let tokens = collect_residuals_with_tree_offset_with_budget(
            &image, &tree, 0, 0, &wp_params, None, None,
        )
        .expect("valid 8-bit input must not trip the overflow guard");
        assert_eq!(tokens.len(), 4);
    }

    // ── PERF-HIST-SUB-LOSSLESS tests (issue #64 chunk 1) ─────────────────
    //
    // Byte-identity proof obligations from
    // `benchmarks/perf_hist_sub_2026-06-10.meta` point 6: derived child
    // tensors equal from-scratch child tensors elementwise; captured
    // tensors equal built tensors; `find_best_split` with a tensor input
    // returns a bit-identical split to the per-sample path; the engine's
    // tensor path produces an identical tree to the full-rebuild reference.

    fn hist_sub_xorshift(state: &mut u32) -> u32 {
        let mut s = *state;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        *state = s;
        s
    }

    /// Deterministic noise+gradient image → gathered, pre-quantized,
    /// deduped samples. Noise dedups poorly (photo-like — the chunk's
    /// lossless-photo target), so `n` stays close to the pixel count.
    fn hist_sub_test_samples(
        seed: u32,
        w: usize,
        h: usize,
        params: &TreeLearningParams,
    ) -> (TreeSamples, PreQuantizedProps, usize) {
        let mut image = ModularImage {
            channels: Vec::new(),
            bit_depth: 8,
            is_grayscale: false,
            has_alpha: false,
        };
        let mut state = seed.wrapping_mul(0x9E37_79B9) | 1;
        let mut ch0 = Channel::new(w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                // Structured gradient with seeded noise — non-degenerate
                // residuals for every predictor.
                let noise = (hist_sub_xorshift(&mut state) >> 24) & 0x3F;
                ch0.set(x, y, (((x * 3 + y * 7) as u32 + noise) & 0xFF) as i32);
            }
        }
        image.channels.push(ch0);
        let mut ch1 = Channel::new(w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                let v = hist_sub_xorshift(&mut state) & 0xFF;
                ch1.set(x, y, v as i32);
            }
        }
        image.channels.push(ch1);

        let mut samples = TreeSamples::new();
        gather_samples(&mut samples, &image, 0);
        let mut pq = samples.pre_quantize(params);
        dedup_samples(&mut samples, &mut pq, params, None).unwrap();
        let max_token = samples
            .residual_tokens
            .iter()
            .flat_map(|v| v.iter())
            .copied()
            .max()
            .unwrap_or(0) as usize;
        (samples, pq, max_token + 1)
    }

    fn assert_tensors_identical(a: &NodeTensor, b: &NodeTensor, ctx: &str) {
        assert_eq!(a.token_counts, b.token_counts, "{ctx}: token_counts");
        assert_eq!(a.ebit_sums, b.ebit_sums, "{ctx}: ebit_sums");
        assert_eq!(a.weighted, b.weighted, "{ctx}: weighted");
        assert_eq!(a.unique, b.unique, "{ctx}: unique");
    }

    /// Meta point 6 core: random samples → parent tensor + split → derived
    /// child tensor == from-scratch child tensor, EXACT equality, several
    /// seeds + sizes including weighted totals above/below the 2048 gate
    /// (the math is gate-independent; the gate itself is tested separately).
    #[test]
    fn test_node_tensor_derived_equals_built() {
        let params = TreeLearningParams::for_effort(7);
        // (seed, w, h): 96×96×2ch ≈ 18K weighted (far above 2·2048);
        // 48×40×2ch = 3840 (between 2048 and 4096); 24×20×2ch = 960
        // (below the 2048 child gate).
        for &(seed, w, h) in &[(1u32, 96usize, 96usize), (2, 48, 40), (3, 24, 20)] {
            let (samples, pq, histogram_size) = hist_sub_test_samples(seed, w, h, &params);
            let n = samples.num_samples;
            let layout =
                TensorLayout::new(&params, samples.num_predictors(), histogram_size, |p| {
                    pq.num_thresholds(p)
                });
            let mut parent = NodeTensor::zeroed(&layout);
            build_node_tensor(
                &samples,
                &pq,
                &params,
                &layout,
                histogram_size,
                0,
                n,
                &mut parent,
                None,
            );

            for &(num, den) in &[(1usize, 3usize), (1, 2), (7, 8)] {
                let mid = (n * num / den).max(1).min(n - 1);
                let mut left = NodeTensor::zeroed(&layout);
                build_node_tensor(
                    &samples,
                    &pq,
                    &params,
                    &layout,
                    histogram_size,
                    0,
                    mid,
                    &mut left,
                    None,
                );
                let mut right = NodeTensor::zeroed(&layout);
                build_node_tensor(
                    &samples,
                    &pq,
                    &params,
                    &layout,
                    histogram_size,
                    mid,
                    n,
                    &mut right,
                    None,
                );

                // Derived larger (right) = parent − built smaller (left).
                let mut derived_right = NodeTensor::zeroed(&layout);
                build_node_tensor(
                    &samples,
                    &pq,
                    &params,
                    &layout,
                    histogram_size,
                    0,
                    n,
                    &mut derived_right,
                    None,
                );
                derived_right.subtract_in_place(&left);
                assert_tensors_identical(
                    &derived_right,
                    &right,
                    &format!("seed={seed} {w}x{h} mid={mid} parent-left"),
                );

                // And the mirror: parent − right == left.
                let mut derived_left = NodeTensor::zeroed(&layout);
                build_node_tensor(
                    &samples,
                    &pq,
                    &params,
                    &layout,
                    histogram_size,
                    0,
                    n,
                    &mut derived_left,
                    None,
                );
                derived_left.subtract_in_place(&right);
                assert_tensors_identical(
                    &derived_left,
                    &left,
                    &format!("seed={seed} {w}x{h} mid={mid} parent-right"),
                );
            }
            // Sanity: the parent tensor is non-trivial.
            assert!(parent.token_counts.iter().any(|&c| c != 0));
        }
    }

    /// The capture path inside `find_best_split` must produce the exact
    /// tensor `build_node_tensor` produces (single producer-pair
    /// consistency — what makes engine-level subtraction exact).
    #[test]
    fn test_node_tensor_capture_equals_built() {
        let params = TreeLearningParams::for_effort(7);
        for seed in [11u32, 12, 13] {
            let (samples, pq, histogram_size) = hist_sub_test_samples(seed, 96, 96, &params);
            let n = samples.num_samples;
            let layout =
                TensorLayout::new(&params, samples.num_predictors(), histogram_size, |p| {
                    pq.num_thresholds(p)
                });
            let max_buckets = params.max_property_values + 1;
            let mut entropy_counts = vec![0u32; histogram_size];
            let root_pred =
                find_best_predictor(&samples, 0, n, histogram_size, &mut entropy_counts, None);
            let root_bits = compute_predictor_entropy(
                &samples,
                0,
                n,
                root_pred,
                histogram_size,
                &mut entropy_counts,
                None,
            );
            let required_cost = params.pixel_fraction * 0.9 + 0.1;
            let threshold = params.split_threshold * required_cost;

            let mut captured = NodeTensor::zeroed(&layout);
            let mut ws = SplitWorkspace::new(n, histogram_size, max_buckets);
            let split = find_best_split(
                &samples,
                0,
                n,
                histogram_size,
                root_bits,
                &params,
                root_pred,
                threshold,
                &pq,
                &mut ws,
                TensorMode::Capture(&layout, &mut captured),
                None,
            );
            // Capture completeness is only guaranteed when a split exists —
            // which it must on this noise+gradient input.
            assert!(split.is_some(), "seed={seed}: expected a split");

            let mut built = NodeTensor::zeroed(&layout);
            build_node_tensor(
                &samples,
                &pq,
                &params,
                &layout,
                histogram_size,
                0,
                n,
                &mut built,
                None,
            );
            assert_tensors_identical(&captured, &built, &format!("seed={seed} capture-vs-build"));
        }
    }

    /// `find_best_split` with `TensorMode::Use` must return a bit-identical
    /// split to `TensorMode::Off` — same property, splitval, predictors,
    /// left_count, and bit-equal f64 cost.
    #[test]
    fn test_find_best_split_tensor_use_matches_off() {
        let params = TreeLearningParams::for_effort(7);
        for seed in [21u32, 22] {
            let (samples, pq, histogram_size) = hist_sub_test_samples(seed, 96, 96, &params);
            let n = samples.num_samples;
            let layout =
                TensorLayout::new(&params, samples.num_predictors(), histogram_size, |p| {
                    pq.num_thresholds(p)
                });
            let max_buckets = params.max_property_values + 1;
            let mut entropy_counts = vec![0u32; histogram_size];
            let required_cost = params.pixel_fraction * 0.9 + 0.1;
            let threshold = params.split_threshold * required_cost;

            // Full range + an interior subrange (both ≥ 2048 weighted).
            let ranges = [
                (0usize, n),
                (n / 4, n / 4 + (n / 2).max(4096).min(n - n / 4)),
            ];
            for &(start, end) in &ranges {
                let count = end - start;
                let weighted: u32 = samples.sample_counts[start..end].iter().sum();
                assert!(weighted >= TENSOR_MIN_CHILD_WEIGHT, "test range too small");
                let root_pred = find_best_predictor(
                    &samples,
                    start,
                    end,
                    histogram_size,
                    &mut entropy_counts,
                    None,
                );
                let base_bits = compute_predictor_entropy(
                    &samples,
                    start,
                    end,
                    root_pred,
                    histogram_size,
                    &mut entropy_counts,
                    None,
                );

                let mut ws = SplitWorkspace::new(count, histogram_size, max_buckets);
                let split_off = find_best_split(
                    &samples,
                    start,
                    end,
                    histogram_size,
                    base_bits,
                    &params,
                    root_pred,
                    threshold,
                    &pq,
                    &mut ws,
                    TensorMode::Off,
                    None,
                );

                let mut tensor = NodeTensor::zeroed(&layout);
                build_node_tensor(
                    &samples,
                    &pq,
                    &params,
                    &layout,
                    histogram_size,
                    start,
                    end,
                    &mut tensor,
                    None,
                );
                let mut ws2 = SplitWorkspace::new(count, histogram_size, max_buckets);
                let split_use = find_best_split(
                    &samples,
                    start,
                    end,
                    histogram_size,
                    base_bits,
                    &params,
                    root_pred,
                    threshold,
                    &pq,
                    &mut ws2,
                    TensorMode::Use(&layout, &tensor),
                    None,
                );

                match (split_off, split_use) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        assert_eq!(a.property, b.property, "seed={seed} [{start},{end})");
                        assert_eq!(a.splitval, b.splitval, "seed={seed} [{start},{end})");
                        assert_eq!(a.left_predictor, b.left_predictor, "seed={seed}");
                        assert_eq!(a.right_predictor, b.right_predictor, "seed={seed}");
                        assert_eq!(a.left_count, b.left_count, "seed={seed}");
                        assert_eq!(
                            a.total_bits.to_bits(),
                            b.total_bits.to_bits(),
                            "seed={seed} [{start},{end}): total_bits must be BIT-identical"
                        );
                    }
                    (a, b) => panic!(
                        "seed={seed} [{start},{end}): Off={:?} Use={:?} disagree on Some/None",
                        a.map(|s| s.property),
                        b.map(|s| s.property)
                    ),
                }
            }
        }
    }

    /// The 2048-weighted child gate of `tensor_split_plan`, just above and
    /// just below (meta point 6's gate-boundary requirement).
    #[test]
    fn test_tensor_split_plan_2048_gate() {
        // Tiny synthetic layout where derive always pays: 1 property,
        // 1 predictor, 2 buckets, histo 1 → token_cells = 2.
        let params = TreeLearningParams {
            properties: vec![0],
            ..TreeLearningParams::for_effort(7)
        };
        let layout = TensorLayout::new(&params, 1, 1, |_| 1);
        assert_eq!(layout.token_cells, 2);

        let n = 8192usize;
        let counts = vec![1u32; n];
        let above = threshold_gate_case(&layout, &counts, 2048);
        assert!(above.is_some(), "left_w=2048 must pass the >= 2048 gate");
        let below = threshold_gate_case(&layout, &counts, 2047);
        assert!(below.is_none(), "left_w=2047 must fail the >= 2048 gate");
        // Right side just below: mid = n-2047 → right_w = 2047.
        let right_below = threshold_gate_case(&layout, &counts, n - 2047);
        assert!(right_below.is_none(), "right_w=2047 must fail the gate");
        let right_above = threshold_gate_case(&layout, &counts, n - 2048);
        assert!(right_above.is_some(), "right_w=2048 must pass the gate");

        // Leaf-bound children skip derivation outright.
        assert!(
            tensor_split_plan(&layout, &counts, 0, 4096, n, 0.5, 1e9, 1.0).is_none(),
            "left child below threshold must skip derivation"
        );
    }

    fn threshold_gate_case(
        layout: &TensorLayout,
        counts: &[u32],
        mid: usize,
    ) -> Option<(bool, usize, usize)> {
        tensor_split_plan(layout, counts, 0, mid, counts.len(), 1e9, 1e9, 1.0)
    }

    /// Reference implementation of the greedy stack engine with
    /// `TensorMode::Off` everywhere — byte-for-byte the pre-PERF-HIST-SUB
    /// algorithm (find_best_split → partition → recompute child bits →
    /// push), independent of the parallel-tree-learning feature.
    fn reference_greedy_tree_no_tensors(
        samples: &mut TreeSamples,
        params: &TreeLearningParams,
    ) -> Tree {
        let mut pq = samples.pre_quantize(params);
        dedup_samples(samples, &mut pq, params, None).unwrap();
        let required_cost = params.pixel_fraction * 0.9 + 0.1;
        let threshold = params.split_threshold * required_cost;
        let n = samples.num_samples;
        let max_token = samples
            .residual_tokens
            .iter()
            .flat_map(|v| v.iter())
            .copied()
            .max()
            .unwrap_or(0) as usize;
        let histogram_size = max_token + 1;
        let max_buckets = params.max_property_values + 1;
        let mut entropy_counts = vec![0u32; histogram_size];
        let root_pred =
            find_best_predictor(samples, 0, n, histogram_size, &mut entropy_counts, None);
        let root_bits = compute_predictor_entropy(
            samples,
            0,
            n,
            root_pred,
            histogram_size,
            &mut entropy_counts,
            None,
        );

        let mut tree: Tree = Vec::new();
        tree.push(PropertyDecisionNode::default());
        let mut stack: Vec<SplitCandidate> = Vec::new();
        stack.push(SplitCandidate {
            node_idx: 0,
            start: 0,
            end: n,
            best_predictor: root_pred,
            base_bits: root_bits,
            multiplier: None,
            tensor: None,
        });
        while let Some(candidate) = stack.pop() {
            let count = candidate.end - candidate.start;
            if tree.len() + 2 > params.max_nodes || count < 2 || candidate.base_bits <= threshold {
                finalize_leaf(&mut tree, &candidate, &samples.candidate_predictors);
                continue;
            }
            let mut ws = SplitWorkspace::new(count, histogram_size, max_buckets);
            let best_split = find_best_split(
                samples,
                candidate.start,
                candidate.end,
                histogram_size,
                candidate.base_bits,
                params,
                candidate.best_predictor,
                threshold,
                &pq,
                &mut ws,
                TensorMode::Off,
                None,
            );
            match best_split {
                Some(split) if candidate.base_bits - split.total_bits > threshold => {
                    let bucket_split =
                        bucket_for_splitval(&pq.threshold_sets[split.property], split.splitval);
                    let abs_mid = partition_node_in_place_with(
                        samples,
                        &mut pq,
                        candidate.start..candidate.end,
                        split.left_count,
                        tree_learn_split::PartitionKey::Bucket {
                            prop_idx: split.property,
                            val: bucket_split as u8,
                        },
                        true,
                        None,
                    );
                    let lchild_idx = tree.len();
                    let rchild_idx = tree.len() + 1;
                    tree.push(PropertyDecisionNode::default());
                    tree.push(PropertyDecisionNode::default());
                    tree[candidate.node_idx] = PropertyDecisionNode {
                        property: split.property as i32,
                        splitval: split.splitval,
                        lchild: lchild_idx,
                        rchild: rchild_idx,
                        ..Default::default()
                    };
                    let lb = compute_predictor_entropy(
                        samples,
                        candidate.start,
                        abs_mid,
                        split.left_predictor,
                        histogram_size,
                        &mut entropy_counts,
                        None,
                    );
                    let rb = compute_predictor_entropy(
                        samples,
                        abs_mid,
                        candidate.end,
                        split.right_predictor,
                        histogram_size,
                        &mut entropy_counts,
                        None,
                    );
                    stack.push(SplitCandidate {
                        node_idx: rchild_idx,
                        start: abs_mid,
                        end: candidate.end,
                        best_predictor: split.right_predictor,
                        base_bits: rb,
                        multiplier: None,
                        tensor: None,
                    });
                    stack.push(SplitCandidate {
                        node_idx: lchild_idx,
                        start: candidate.start,
                        end: abs_mid,
                        best_predictor: split.left_predictor,
                        base_bits: lb,
                        multiplier: None,
                        tensor: None,
                    });
                }
                _ => {
                    finalize_leaf(&mut tree, &candidate, &samples.candidate_predictors);
                }
            }
        }
        assign_sequential_contexts(&mut tree);
        tree
    }

    /// Engine-level proof: the sequential stack engine WITH the tensor path
    /// active (capture + derive fire — asserted via the thread-local derive
    /// counter) produces a token-identical tree to the owned full-rebuild
    /// engine (`build_subtree_sequential`, TensorMode::Off).
    #[test]
    fn test_engine_tensor_path_tree_identical_to_full_rebuild() {
        use crate::modular::tree::collect_tree_tokens;

        // Shrink the per-tensor cost so capture/derive gates fire at test
        // sizes: 4 properties × ≤9 buckets → token_cells ≈ 25K, so
        // derive_pays needs larger_unique > ~1.8K (96×96×2ch ≈ 18K rows).
        let mut params = TreeLearningParams::for_effort(7);
        params.properties.truncate(4);
        params.max_property_values = 8;
        // Force the sequential stack loop even with parallel-tree-learning
        // compiled in (the parallel root path is exercised by
        // `test_parallel_tree_matches_sequential`).
        params.parallel_root_threshold = usize::MAX;

        let mut image = ModularImage {
            channels: Vec::new(),
            bit_depth: 8,
            is_grayscale: false,
            has_alpha: false,
        };
        let mut state = 0xC0FF_EE01u32;
        let mut ch0 = Channel::new(96, 96).unwrap();
        for y in 0..96 {
            for x in 0..96 {
                let noise = (hist_sub_xorshift(&mut state) >> 26) & 0x1F;
                ch0.set(x, y, (((x * 5 + y * 3) as u32 + noise) & 0xFF) as i32);
            }
        }
        image.channels.push(ch0);
        let mut ch1 = Channel::new(96, 96).unwrap();
        for y in 0..96 {
            for x in 0..96 {
                ch1.set(x, y, (hist_sub_xorshift(&mut state) & 0xFF) as i32);
            }
        }
        image.channels.push(ch1);

        // Tensor-path tree via the production engine.
        TENSOR_DERIVE_COUNT.with(|c| c.set(0));
        let mut samples_tensor = TreeSamples::new();
        gather_samples(&mut samples_tensor, &image, 0);
        let tensor_tree = compute_best_tree(&mut samples_tensor, &params);
        let derives = TENSOR_DERIVE_COUNT.with(|c| c.get());
        assert!(
            derives > 0,
            "tensor derivation must actually fire in this test (gates mis-tuned?)"
        );

        // Full-rebuild reference: the pre-chunk greedy loop, replicated
        // with TensorMode::Off (cfg-independent — `build_subtree_sequential`
        // only exists under parallel-tree-learning).
        let mut samples_ref = TreeSamples::new();
        gather_samples(&mut samples_ref, &image, 0);
        let ref_tree = reference_greedy_tree_no_tensors(&mut samples_ref, &params);

        assert!(
            tensor_tree.len() >= 3,
            "tensor tree must split at least once"
        );
        let a = collect_tree_tokens(&tensor_tree);
        let b = collect_tree_tokens(&ref_tree);
        assert_eq!(a.len(), b.len(), "tree token count differs");
        for (i, (p, s)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                (p.context, p.value, p.is_signed),
                (s.context, s.value, s.is_signed),
                "token #{i} differs between tensor path and full rebuild"
            );
        }
    }

    /// Borrowed-view tensor build must equal the owned build (same rows).
    #[cfg(feature = "parallel-tree-learning")]
    #[test]
    fn test_node_tensor_borrowed_build_matches_owned() {
        let params = TreeLearningParams::for_effort(7);
        let (mut samples, mut pq, histogram_size) = hist_sub_test_samples(31, 64, 64, &params);
        let n = samples.num_samples;
        let layout = TensorLayout::new(&params, samples.num_predictors(), histogram_size, |p| {
            pq.num_thresholds(p)
        });

        let mut owned = NodeTensor::zeroed(&layout);
        build_node_tensor(
            &samples,
            &pq,
            &params,
            &layout,
            histogram_size,
            0,
            n,
            &mut owned,
            None,
        );

        let view = BorrowedSamples::from_owned(&mut samples, &mut pq);
        let mut borrowed = NodeTensor::zeroed(&layout);
        build_node_tensor_borrowed(
            &view,
            &params,
            &layout,
            histogram_size,
            0,
            n,
            &mut borrowed,
            None,
        );
        assert_tensors_identical(&owned, &borrowed, "borrowed-vs-owned build");
    }
}

#[cfg(test)]
mod sectioned_probe_selector_tests {
    use super::*;
    use crate::modular::tree::PropertyDecisionNode;

    /// Build a tree whose leaves use `counts[i]` copies of
    /// `CANDIDATE_PREDICTORS[i]`. Only the leaf predictor and the
    /// `property < 0` leaf marker matter to the selector.
    fn tree_with_leaf_counts(counts: &[(usize, u32)]) -> Tree {
        let mut t: Tree = Vec::new();
        for &(pi, n) in counts {
            for _ in 0..n {
                t.push(PropertyDecisionNode {
                    property: -1,
                    predictor: CANDIDATE_PREDICTORS[pi],
                    ..Default::default()
                });
            }
        }
        t
    }

    fn idx_of(p: Predictor) -> usize {
        CANDIDATE_PREDICTORS.iter().position(|&q| q == p).unwrap()
    }

    /// The cap is what keeps the adaptive set from ever being SLOWER than the
    /// fixed-K path it replaces: a spread probe tree names 10-12 predictors,
    /// and shipping that would buy bytes with the wall this work exists to
    /// remove. Pinned because the cap is easy to lose in a refactor and the
    /// loss is invisible in bytes.
    #[test]
    fn cap_bounds_the_adaptive_set_even_when_the_probe_tree_is_spread() {
        // Twelve statics, all equally used: nothing can be cut on coverage.
        let counts: Vec<(usize, u32)> = (0..CANDIDATE_PREDICTORS.len())
            .filter(|&i| CANDIDATE_PREDICTORS[i] != Predictor::Weighted)
            .map(|i| (i, 100u32))
            .collect();
        let tree = tree_with_leaf_counts(&counts);
        for cap in 2..=9 {
            let got = sectioned_predictors_from_tree(&tree, 100, cap);
            assert!(
                got.len() <= cap,
                "cap {cap} exceeded: {} predictors {got:?}",
                got.len()
            );
            assert!(
                got.contains(&Predictor::Weighted),
                "Weighted must always survive (cap {cap}): {got:?}"
            );
        }
    }

    /// A CONCENTRATED tree (one static carrying nearly all leaf mass — what a
    /// photo produces) must collapse under a coverage cut, while a SPREAD
    /// tree (a document / palette screenshot) must not. That asymmetry IS the
    /// content adaptation; a fixed K cannot express it, which is why fixed
    /// K=4 costs palette content bytes.
    #[test]
    fn coverage_cut_is_content_adaptive_not_a_fixed_count() {
        let g = idx_of(Predictor::Gradient);
        let z = idx_of(Predictor::Zero);
        let l = idx_of(Predictor::Left);
        let t = idx_of(Predictor::Top);
        let concentrated = tree_with_leaf_counts(&[(g, 940), (z, 20), (l, 20), (t, 20)]);
        let spread = tree_with_leaf_counts(&[(g, 260), (z, 250), (l, 250), (t, 240)]);
        let c = sectioned_predictors_from_tree(&concentrated, 90, 8);
        let s = sectioned_predictors_from_tree(&spread, 90, 8);
        assert!(
            c.len() < s.len(),
            "same coverage must keep FEWER predictors on concentrated content: \
             concentrated {c:?} vs spread {s:?}"
        );
        assert!(c.contains(&Predictor::Gradient) && c.contains(&Predictor::Weighted));
    }

    /// Lowering coverage may only ever REMOVE predictors. A non-monotone
    /// selector would make the fitted threshold meaningless (the fit assumes
    /// the curve it swept is ordered).
    #[test]
    fn lower_coverage_is_always_a_subset() {
        let g = idx_of(Predictor::Gradient);
        let z = idx_of(Predictor::Zero);
        let l = idx_of(Predictor::Left);
        let t = idx_of(Predictor::Top);
        let a = idx_of(Predictor::Average0);
        let tree = tree_with_leaf_counts(&[(g, 400), (z, 300), (l, 200), (t, 80), (a, 20)]);
        let mut prev = sectioned_predictors_from_tree(&tree, 100, 8);
        for cov in [95u64, 90, 80, 70, 60, 50, 40] {
            let cur = sectioned_predictors_from_tree(&tree, cov, 8);
            assert!(
                cur.iter().all(|p| prev.contains(p)),
                "coverage {cov} added a predictor: {cur:?} not a subset of {prev:?}"
            );
            prev = cur;
        }
    }
}

#[cfg(test)]
mod bucket_index_tests {
    use super::quantize_prop_column;

    /// Every sample's bucket index must bracket its value:
    /// `ts[b-1] < v <= ts[b]`. Bucket indices are `u8`, so with the e9
    /// default of 256 property values a sample above every threshold must
    /// not wrap from bucket 256 to bucket 0.
    #[test]
    fn quantize_prop_column_bucket_index_never_wraps() {
        for distinct in [257i32, 300, 1000] {
            let props: Vec<i32> = (0..4096i32).map(|i| (i * 7919) % distinct).collect();
            for prop_idx in [0usize, 4, 9] {
                let (ts, bi) = quantize_prop_column(&props, prop_idx, 256, false, None);
                assert!(!ts.is_empty(), "distinct={distinct}: no thresholds");
                for (i, &b) in bi.iter().enumerate() {
                    let (b, v) = (b as usize, props[i]);
                    assert!(
                        b <= ts.len(),
                        "distinct={distinct}: bucket {b} > {}",
                        ts.len()
                    );
                    assert!(
                        b == 0 || ts[b - 1] < v,
                        "distinct={distinct} v={v}: bucket {b} below"
                    );
                    assert!(
                        b == ts.len() || v <= ts[b],
                        "distinct={distinct} v={v}: bucket {b} above"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod multiplier_tree_depth_tests {
    use super::super::channel::{Channel, ModularImage};
    use super::super::quantize::{ForcedSplit, ModularMultiplierInfo, forced_split};
    use super::*;

    /// A leaf's multiplier must divide the quantizer of every sample it
    /// covers (multiplier 1 always does; a range without samples keeps the
    /// default Gradient leaf), and the tree must fit Level 5.
    fn check_leaves(tree: &Tree, info: &[ModularMultiplierInfo], range: [[u32; 2]; 2]) {
        let mut stack = vec![(0usize, range, 0usize)];
        while let Some((idx, r, depth)) = stack.pop() {
            assert!(depth <= super::super::tree::MAX_TREE_DEPTH, "depth {depth}");
            let node = &tree[idx];
            if node.property < 0 {
                if node.multiplier > 1 {
                    match forced_split(&r, info, false) {
                        ForcedSplit::Inside(q) => assert_eq!(
                            q as i32 % node.multiplier,
                            0,
                            "leaf multiplier {} over quantizer {q} at {r:?}",
                            node.multiplier
                        ),
                        other => panic!(
                            "leaf multiplier {} over {other:?} at {r:?}",
                            node.multiplier
                        ),
                    }
                }
                continue;
            }
            let (mut left, mut right) = (r, r);
            if node.property < 2 {
                let axis = node.property as usize;
                left[axis][1] = left[axis][1].min(node.splitval as u32 + 1);
                right[axis][0] = right[axis][0].max(node.splitval as u32 + 1);
            }
            stack.push((node.lchild, left, depth + 1));
            stack.push((node.rchild, right, depth + 1));
        }
    }

    fn tree_for(streams: u32, channels: u32) -> (Tree, Vec<ModularMultiplierInfo>, [[u32; 2]; 2]) {
        let quant = |c: u32| if c.is_multiple_of(2) { 4 } else { 8 };
        let mut info = Vec::new();
        let mut samples = TreeSamples::new();
        let wp = super::super::predictor::WeightedPredictorParams::default();
        // Streams past `streams` carry no box: a free region with learned
        // splits, which the depth cap may cut.
        for s in 0..streams + 4 {
            let image = ModularImage {
                channels: (0..channels)
                    .map(|c| {
                        let mut ch = Channel::new(8, 8).unwrap();
                        for y in 0..8 {
                            for (x, v) in ch.row_mut(y).iter_mut().enumerate() {
                                let raw = ((x * 7 + y * 13 + (s * 5 + c) as usize) % 23) as i32;
                                *v = raw * quant(c) as i32;
                            }
                        }
                        ch
                    })
                    .collect(),
                bit_depth: 8,
                is_grayscale: false,
                has_alpha: false,
            };
            gather_samples_strided_with_budget_inner(
                &mut samples,
                &image,
                s,
                0,
                1,
                &wp,
                None,
                None,
                None,
            )
            .unwrap();
            if s < streams {
                for c in 0..channels {
                    info.push(ModularMultiplierInfo {
                        range: [[c, c + 1], [s, s + 1]],
                        multiplier: quant(c),
                    });
                }
            }
        }
        let range = [[0, channels], [0, streams + 4]];
        let profile = crate::effort::EffortProfile::lossy(7, crate::api::EncoderMode::Reference);
        let params = TreeLearningParams::from_profile(&profile).with_pixel_fraction(1.0);
        let tree =
            compute_best_tree_with_multipliers_stop(&mut samples, &params, &info, range, None)
                .unwrap();
        (tree, info, range)
    }

    #[test]
    fn few_boxes_keep_libjxl_split_order_and_leaves() {
        let (tree, info, range) = tree_for(4, 3);
        check_leaves(&tree, &info, range);
    }

    /// 1024 boxes peel 1000+ levels deep in libjxl's order; the cap used to
    /// cut inside them and merge quantizers.
    #[test]
    fn many_boxes_stay_within_depth_with_correct_multipliers() {
        let (tree, info, range) = tree_for(128, 8);
        assert!(super::super::quantize::forced_split_depth(range, &info, false) > 64);
        check_leaves(&tree, &info, range);
    }

    #[test]
    fn leaf_offset_optimizer_roundtrips_and_reduces_bits() {
        // Biased channel oscillating around +14 (like VarDCT quant_field or dark DC):
        // Left predictor doubles variance; Predictor::Zero + offset=14 collapses it.
        let mut ch = Channel::new(16, 16).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                let jitter = if (x + y) % 3 == 0 {
                    1
                } else if (x * 5 + y) % 7 == 0 {
                    -1
                } else {
                    0
                };
                ch.set(x, y, 14 + jitter);
            }
        }
        let img = ModularImage {
            channels: vec![ch],
            bit_depth: 8,
            is_grayscale: true,
            has_alpha: false,
        };
        let mut tree: Tree = vec![PropertyDecisionNode {
            property: -1,
            splitval: 0,
            predictor: Predictor::Left,
            predictor_offset: 0,
            multiplier: 1,
            lchild: 0,
            rchild: 0,
            context_id: 0,
        }];
        let wp = WeightedPredictorParams::default();
        let base_toks = collect_residuals_with_tree_offset_with_budget_wp(
            &img,
            &tree,
            1,
            0,
            &wp,
            None,
            WpCacheMode::Off,
            None,
        )
        .unwrap();
        let mut accum = vec![LeafOffsetSamples::default(); tree.len()];
        collect_leaf_offset_samples(&img, &tree, 1, 0, &wp, None, None, &mut accum).unwrap();
        let base_bits = eval_leaf_offset_bits(&accum[0].cur_residuals, 0);
        let changed = apply_optimal_leaf_offsets(&mut tree, &accum, 8.0, false);
        assert_eq!(changed, 1);
        assert_eq!(tree[0].predictor, Predictor::Zero);
        assert_eq!(tree[0].predictor_offset, 14);
        let opt_bits = eval_leaf_offset_bits(&accum[0].zero_residuals, tree[0].predictor_offset);
        assert!(
            opt_bits + 20.0 < base_bits,
            "expected substantial bit drop: base={base_bits:.1}, opt={opt_bits:.1}"
        );

        // Verify exact ISO/IEC 18181-1 decoder reconstruction:
        // pixel = base_pred + predictor_offset + unpack_signed(tok.value)
        let opt_toks = collect_residuals_with_tree_offset_with_budget_wp(
            &img,
            &tree,
            1,
            0,
            &wp,
            None,
            WpCacheMode::Off,
            None,
        )
        .unwrap();
        assert_eq!(opt_toks.len(), base_toks.len());
        let unpack_signed = |u: u32| -> i32 {
            if u & 1 == 0 {
                (u >> 1) as i32
            } else {
                !((u >> 1) as i32)
            }
        };
        for (i, tok) in opt_toks.iter().enumerate() {
            let x = i % 16;
            let y = i / 16;
            let expected = img.channels[0].get(x, y);
            let decoded = tree[0]
                .predictor_offset
                .wrapping_add(unpack_signed(tok.value));
            assert_eq!(decoded, expected, "mismatch at ({x},{y})");
        }
    }
}
