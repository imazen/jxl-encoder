// Copyright (c) Imazen LLC and the JPEG XL Project Authors.
// Algorithms and constants derived from libjxl (BSD-3-Clause).
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Huffman entropy code building and serialization.
//!
//! Contains all Huffman-specific code: tree building, prefix code writing,
//! context map writing, and token writing for Huffman-coded bitstreams.

use super::cluster::ClusteringType;
use super::encode::{
    ALPHABET_SIZE, CODE_LENGTH_CODES, EntropyCode, PrefixCode, UintConfigMethod,
    encode_token_value, encode_token_value_with_config, write_var_len_uint16,
};
use super::encode_ans::{copy_bits, write_context_map_nonsimple};
use super::hybrid_uint::HybridUintConfig;
use super::lz77::Lz77Params;
use super::token::{EncodedUint, Token};
use crate::bit_writer::BitWriter;
#[cfg(feature = "debug-tokens")]
use crate::debug_log;
use crate::error::Result;

/// Reverse bits in a value.
fn reverse_bits(num_bits: u32, bits: u16) -> u16 {
    static LUT: [u16; 16] = [
        0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf,
    ];
    let mut retval: usize = LUT[(bits & 0xf) as usize] as usize;
    let mut bits = bits;
    let mut i = 4;
    while i < num_bits {
        retval <<= 4;
        bits >>= 4;
        retval |= LUT[(bits & 0xf) as usize] as usize;
        i += 4;
    }
    retval >>= (4u32.wrapping_sub(num_bits) & 0x3) as usize;
    retval as u16
}

/// Convert bit depths to Huffman symbols.
pub fn convert_bit_depths_to_symbols(depth: &[u8], bits: &mut [u16]) {
    const MAX_BITS: usize = 16;
    let mut bl_count = [0u16; MAX_BITS];

    // See encode_huffman tree: defensively clamp d to MAX_BITS-1 in case
    // a caller bypasses create_huffman_tree's depth-limit retry loop.
    for &d in depth.iter() {
        let di = (d as usize).min(MAX_BITS - 1);
        bl_count[di] += 1;
    }
    bl_count[0] = 0;

    let mut next_code = [0u16; MAX_BITS];
    let mut code = 0i32;
    for i in 1..MAX_BITS {
        code = (code + bl_count[i - 1] as i32) << 1;
        next_code[i] = code as u16;
    }

    for (i, &d) in depth.iter().enumerate() {
        if d > 0 {
            let di = (d as usize).min(MAX_BITS - 1);
            bits[i] = reverse_bits(di as u32, next_code[di]);
            next_code[di] += 1;
        }
    }
}

/// Storage order for code length codes.
static STORAGE_ORDER: [u8; CODE_LENGTH_CODES] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Huffman codes for encoding code lengths.
static HUFFMAN_BIT_LENGTH_SYMBOLS: [u8; 6] = [0, 7, 3, 2, 1, 15];
static HUFFMAN_BIT_LENGTH_BIT_LENGTHS: [u8; 6] = [2, 4, 3, 2, 2, 4];

/// Store the Huffman tree of Huffman tree to bit mask.
fn store_huffman_tree_of_huffman_tree_to_bit_mask(
    num_codes: usize,
    code_length_bitdepth: &[u8; CODE_LENGTH_CODES],
    writer: &mut BitWriter,
) -> Result<()> {
    // Throw away trailing zeros
    let mut codes_to_store = CODE_LENGTH_CODES;
    if num_codes > 1 {
        while codes_to_store > 0 {
            if code_length_bitdepth[STORAGE_ORDER[codes_to_store - 1] as usize] != 0 {
                break;
            }
            codes_to_store -= 1;
        }
    }

    let mut skip_some = 0usize;
    if code_length_bitdepth[STORAGE_ORDER[0] as usize] == 0
        && code_length_bitdepth[STORAGE_ORDER[1] as usize] == 0
    {
        skip_some = 2;
        if code_length_bitdepth[STORAGE_ORDER[2] as usize] == 0 {
            skip_some = 3;
        }
    }

    writer.write(2, skip_some as u64)?;
    for i in skip_some..codes_to_store {
        let l = code_length_bitdepth[STORAGE_ORDER[i] as usize] as usize;
        writer.write(
            HUFFMAN_BIT_LENGTH_BIT_LENGTHS[l] as usize,
            HUFFMAN_BIT_LENGTH_SYMBOLS[l] as u64,
        )?;
    }
    Ok(())
}

/// Store Huffman tree to bit mask.
fn store_huffman_tree_to_bit_mask(
    huffman_tree_size: usize,
    huffman_tree: &[u8],
    huffman_tree_extra_bits: &[u8],
    code_length_bitdepth: &[u8; CODE_LENGTH_CODES],
    code_length_bitdepth_symbols: &[u16; CODE_LENGTH_CODES],
    writer: &mut BitWriter,
) -> Result<()> {
    for i in 0..huffman_tree_size {
        let ix = huffman_tree[i] as usize;
        writer.write(
            code_length_bitdepth[ix] as usize,
            code_length_bitdepth_symbols[ix] as u64,
        )?;
        // Extra bits
        match ix {
            16 => writer.write(2, huffman_tree_extra_bits[i] as u64)?,
            17 => writer.write(3, huffman_tree_extra_bits[i] as u64)?,
            _ => {}
        }
    }
    Ok(())
}

/// Store a simple Huffman tree (2-4 symbols).
fn store_simple_huffman_tree(
    depths: &[u8],
    symbols: &mut [usize; 4],
    num_symbols: usize,
    max_bits: usize,
    writer: &mut BitWriter,
) -> Result<()> {
    // value of 1 indicates a simple Huffman code
    writer.write(2, 1)?;
    writer.write(2, (num_symbols - 1) as u64)?; // NSYM - 1

    // Sort by depth
    for i in 0..num_symbols {
        for j in (i + 1)..num_symbols {
            if depths[symbols[j]] < depths[symbols[i]] {
                symbols.swap(i, j);
            }
        }
    }

    match num_symbols {
        2 => {
            writer.write(max_bits, symbols[0] as u64)?;
            writer.write(max_bits, symbols[1] as u64)?;
        }
        3 => {
            writer.write(max_bits, symbols[0] as u64)?;
            writer.write(max_bits, symbols[1] as u64)?;
            writer.write(max_bits, symbols[2] as u64)?;
        }
        4 => {
            writer.write(max_bits, symbols[0] as u64)?;
            writer.write(max_bits, symbols[1] as u64)?;
            writer.write(max_bits, symbols[2] as u64)?;
            writer.write(max_bits, symbols[3] as u64)?;
            // tree-select
            writer.write(1, if depths[symbols[0]] == 1 { 1 } else { 0 })?;
        }
        _ => {}
    }
    Ok(())
}

/// Reverse a slice in place.
fn reverse_slice(v: &mut [u8], start: usize, end: usize) {
    let mut start = start;
    let mut end = end - 1;
    while start < end {
        v.swap(start, end);
        start += 1;
        end -= 1;
    }
}

/// Write Huffman tree repetitions for non-zero values.
fn write_huffman_tree_repetitions(
    previous_value: u8,
    value: u8,
    mut repetitions: usize,
    tree_size: &mut usize,
    tree: &mut [u8],
    extra_bits_data: &mut [u8],
) {
    debug_assert!(repetitions > 0);
    if previous_value != value {
        tree[*tree_size] = value;
        extra_bits_data[*tree_size] = 0;
        *tree_size += 1;
        repetitions -= 1;
    }
    if repetitions == 7 {
        tree[*tree_size] = value;
        extra_bits_data[*tree_size] = 0;
        *tree_size += 1;
        repetitions -= 1;
    }
    if repetitions < 3 {
        for _ in 0..repetitions {
            tree[*tree_size] = value;
            extra_bits_data[*tree_size] = 0;
            *tree_size += 1;
        }
    } else {
        repetitions -= 3;
        let start = *tree_size;
        loop {
            tree[*tree_size] = 16;
            extra_bits_data[*tree_size] = (repetitions & 0x3) as u8;
            *tree_size += 1;
            repetitions >>= 2;
            if repetitions == 0 {
                break;
            }
            repetitions -= 1;
        }
        reverse_slice(tree, start, *tree_size);
        reverse_slice(extra_bits_data, start, *tree_size);
    }
}

/// Write Huffman tree repetitions for zero values.
fn write_huffman_tree_repetitions_zeros(
    mut repetitions: usize,
    tree_size: &mut usize,
    tree: &mut [u8],
    extra_bits_data: &mut [u8],
) {
    if repetitions == 11 {
        tree[*tree_size] = 0;
        extra_bits_data[*tree_size] = 0;
        *tree_size += 1;
        repetitions -= 1;
    }
    if repetitions < 3 {
        for _ in 0..repetitions {
            tree[*tree_size] = 0;
            extra_bits_data[*tree_size] = 0;
            *tree_size += 1;
        }
    } else {
        repetitions -= 3;
        let start = *tree_size;
        loop {
            tree[*tree_size] = 17;
            extra_bits_data[*tree_size] = (repetitions & 0x7) as u8;
            *tree_size += 1;
            repetitions >>= 3;
            if repetitions == 0 {
                break;
            }
            repetitions -= 1;
        }
        reverse_slice(tree, start, *tree_size);
        reverse_slice(extra_bits_data, start, *tree_size);
    }
}

/// Decide whether to use RLE encoding for zeros and non-zeros.
fn decide_over_rle_use(depth: &[u8], length: usize) -> (bool, bool) {
    let mut total_reps_zero = 0usize;
    let mut total_reps_non_zero = 0usize;
    let mut count_reps_zero = 1usize;
    let mut count_reps_non_zero = 1usize;

    let mut i = 0;
    while i < length {
        let value = depth[i];
        let mut reps = 1usize;
        let mut k = i + 1;
        while k < length && depth[k] == value {
            reps += 1;
            k += 1;
        }
        if reps >= 3 && value == 0 {
            total_reps_zero += reps;
            count_reps_zero += 1;
        }
        if reps >= 4 && value != 0 {
            total_reps_non_zero += reps;
            count_reps_non_zero += 1;
        }
        i += reps;
    }

    let use_rle_for_non_zero = total_reps_non_zero > count_reps_non_zero * 2;
    let use_rle_for_zero = total_reps_zero > count_reps_zero * 2;
    (use_rle_for_non_zero, use_rle_for_zero)
}

/// Write a Huffman tree from bit depths into the compact representation.
fn write_huffman_tree(
    depth: &[u8],
    length: usize,
    tree_size: &mut usize,
    tree: &mut [u8],
    extra_bits_data: &mut [u8],
) {
    let mut previous_value = 8u8;

    // Throw away trailing zeros
    let mut new_length = length;
    for i in 0..length {
        if depth[length - i - 1] == 0 {
            new_length -= 1;
        } else {
            break;
        }
    }

    // First gather statistics on if it is a good idea to do RLE
    let (use_rle_for_non_zero, use_rle_for_zero) = if length > 50 {
        decide_over_rle_use(depth, new_length)
    } else {
        (false, false)
    };

    // Actual RLE coding
    let mut i = 0;
    while i < new_length {
        let value = depth[i];
        let mut reps = 1usize;
        if (value != 0 && use_rle_for_non_zero) || (value == 0 && use_rle_for_zero) {
            let mut k = i + 1;
            while k < new_length && depth[k] == value {
                reps += 1;
                k += 1;
            }
        }
        if value == 0 {
            write_huffman_tree_repetitions_zeros(reps, tree_size, tree, extra_bits_data);
        } else {
            write_huffman_tree_repetitions(
                previous_value,
                value,
                reps,
                tree_size,
                tree,
                extra_bits_data,
            );
            previous_value = value;
        }
        i += reps;
    }
}

/// Create a Huffman tree from histogram counts.
/// Returns the bit depths for each symbol.
pub fn create_huffman_tree(data: &[u32], length: usize, tree_limit: u8, depth: &mut [u8]) {
    #[derive(Clone, Copy)]
    struct HuffmanNode {
        total_count: u32,
        index_left: i16,
        index_right_or_value: i16,
    }

    fn set_depth(pool: &[HuffmanNode], root_idx: usize, depth: &mut [u8]) {
        // Iterative DFS to avoid stack overflow on deep/degenerate Huffman trees.
        let mut stack: Vec<(usize, u8)> = Vec::with_capacity(64);
        stack.push((root_idx, 0));
        while let Some((idx, level)) = stack.pop() {
            let node = &pool[idx];
            if node.index_left >= 0 {
                let next_level = level + 1;
                stack.push((node.index_left as usize, next_level));
                stack.push((node.index_right_or_value as usize, next_level));
            } else {
                depth[node.index_right_or_value as usize] = level;
            }
        }
    }

    for count_limit in (0..).map(|i| 1u32 << i) {
        let mut tree = Vec::with_capacity(2 * length + 1);

        for i in (0..length).rev() {
            if data[i] > 0 {
                let count = data[i].max(count_limit.saturating_sub(1));
                tree.push(HuffmanNode {
                    total_count: count,
                    index_left: -1,
                    index_right_or_value: i as i16,
                });
            }
        }

        let n = tree.len();
        if n == 1 {
            // Fake value; will be fixed on upper level
            depth[tree[0].index_right_or_value as usize] = 1;
            break;
        }

        if n == 0 {
            // No symbols at all
            break;
        }

        tree.sort_by_key(|a| a.total_count);

        // Add sentinels
        let sentinel = HuffmanNode {
            total_count: u32::MAX,
            index_left: -1,
            index_right_or_value: -1,
        };
        tree.push(sentinel);
        tree.push(sentinel);

        let mut i = 0usize;
        let mut j = n + 1;
        for _ in 0..(n - 1) {
            let left = if tree[i].total_count <= tree[j].total_count {
                let l = i;
                i += 1;
                l
            } else {
                let l = j;
                j += 1;
                l
            };
            let right = if tree[i].total_count <= tree[j].total_count {
                let r = i;
                i += 1;
                r
            } else {
                let r = j;
                j += 1;
                r
            };

            // The sentinel node becomes the parent node
            let j_end = tree.len() - 1;
            tree[j_end].total_count = tree[left].total_count + tree[right].total_count;
            tree[j_end].index_left = left as i16;
            tree[j_end].index_right_or_value = right as i16;

            // Add back the last sentinel node
            tree.push(sentinel);
        }

        debug_assert_eq!(tree.len(), 2 * n + 1);

        // Clear depths
        for d in depth.iter_mut().take(length) {
            *d = 0;
        }

        set_depth(&tree, 2 * n - 1, depth);

        // Check if depths are within limit
        let max_depth = depth.iter().take(length).copied().max().unwrap_or(0);
        if max_depth <= tree_limit {
            break;
        }
    }
}

/// Store a full Huffman tree (for >4 symbols).
pub(crate) fn store_huffman_tree(depths: &[u8], num: usize, writer: &mut BitWriter) -> Result<()> {
    // Write the Huffman tree into the compact representation
    let mut huffman_tree = vec![0u8; num];
    let mut huffman_tree_extra_bits = vec![0u8; num];
    let mut huffman_tree_size = 0usize;

    write_huffman_tree(
        depths,
        num,
        &mut huffman_tree_size,
        &mut huffman_tree,
        &mut huffman_tree_extra_bits,
    );

    // Calculate the statistics of the Huffman tree in the compact representation
    let mut huffman_tree_histogram = [0u32; CODE_LENGTH_CODES];
    for i in 0..huffman_tree_size {
        huffman_tree_histogram[huffman_tree[i] as usize] += 1;
    }

    let mut num_codes = 0;
    let mut code = 0usize;
    for (i, &hist_val) in huffman_tree_histogram
        .iter()
        .enumerate()
        .take(CODE_LENGTH_CODES)
    {
        if hist_val > 0 {
            if num_codes == 0 {
                code = i;
                num_codes = 1;
            } else if num_codes == 1 {
                num_codes = 2;
                break;
            }
        }
    }

    // Calculate another Huffman tree to use for compressing the earlier Huffman tree
    let mut code_length_bitdepth = [0u8; CODE_LENGTH_CODES];
    let mut code_length_bitdepth_symbols = [0u16; CODE_LENGTH_CODES];
    create_huffman_tree(
        &huffman_tree_histogram,
        CODE_LENGTH_CODES,
        5,
        &mut code_length_bitdepth,
    );
    convert_bit_depths_to_symbols(&code_length_bitdepth, &mut code_length_bitdepth_symbols);

    // Now, we have all the data, let's start storing it
    store_huffman_tree_of_huffman_tree_to_bit_mask(num_codes, &code_length_bitdepth, writer)?;

    if num_codes == 1 {
        code_length_bitdepth[code] = 0;
    }

    // Store the real Huffman tree now
    store_huffman_tree_to_bit_mask(
        huffman_tree_size,
        &huffman_tree,
        &huffman_tree_extra_bits,
        &code_length_bitdepth,
        &code_length_bitdepth_symbols,
        writer,
    )?;

    Ok(())
}

/// True when the code has exactly one used symbol. The header writers
/// (`write_prefix_code` / `write_dyn_prefix_codes`) emit such codes as a
/// single-symbol SIMPLE prefix code, which the decoder reads at ZERO bits
/// per symbol — but `create_huffman_tree`'s `n == 1` branch assigns the
/// symbol a fake depth of 1 ("will be fixed on upper level", a brotli-ism
/// our upper level never fixed). Token emission MUST consult this
/// predicate and write 0 bits for singleton codes, or every token leaks a
/// phantom bit the decoder never consumes: harmless padding at the very
/// end of a section, a bitstream DESYNC anywhere else. Both sides
/// (header + emission) now derive singleton-ness from the same
/// depths-scan, so they cannot disagree.
pub(crate) fn has_single_used_symbol(depths: &[u8]) -> bool {
    depths.iter().filter(|&&d| d > 0).count() == 1
}

/// Write a single prefix code.
pub(super) fn write_prefix_code(code: &PrefixCode, writer: &mut BitWriter) -> Result<()> {
    let mut count = 0usize;
    let mut s4 = [0usize; 4];
    let mut length = 0usize;

    for (i, &depth) in code.depths[..ALPHABET_SIZE].iter().enumerate() {
        if depth > 0 {
            if count < 4 {
                s4[count] = i;
            }
            count += 1;
            length = i + 1;
        }
    }

    let mut max_bits_counter = length.saturating_sub(1);
    let mut max_bits = 0usize;
    while max_bits_counter > 0 {
        max_bits_counter >>= 1;
        max_bits += 1;
    }

    if count <= 1 {
        // Single symbol or empty code
        writer.write(4, 1)?; // Simple code marker
        writer.write(max_bits, s4[0] as u64)?;
        return Ok(());
    }

    if count <= 4 {
        store_simple_huffman_tree(&code.depths, &mut s4, count, max_bits, writer)?;
    } else {
        store_huffman_tree(&code.depths, length, writer)?;
    }

    Ok(())
}

/// Write all prefix codes.
///
/// `uint_configs` carries the per-code HybridUint config (empty slice =
/// default {4,2,0} for every code), serialized exactly like libjxl's
/// `EncodeUintConfig` with `log_alpha_size = 15`.
pub fn write_prefix_codes(
    prefix_codes: &[PrefixCode],
    uint_configs: &[HybridUintConfig],
    writer: &mut BitWriter,
) -> Result<()> {
    #[cfg(feature = "debug-tokens")]
    let start_bits = writer.bits_written();

    writer.write(1, 1)?; // use_prefix_code = true (Huffman, not ANS)

    // Write HybridUint config for each code
    for (i, _) in prefix_codes.iter().enumerate() {
        let config = uint_configs
            .get(i)
            .copied()
            .unwrap_or_else(HybridUintConfig::default_config);
        super::encode_ans::write_hybrid_uint_config_value(15, &config, writer)?;
    }

    #[cfg(feature = "debug-tokens")]
    let after_config = writer.bits_written();

    // Write alphabet sizes
    for pc in prefix_codes {
        let mut num_symbol = 1usize;
        for (i, &depth) in pc.depths[..ALPHABET_SIZE].iter().enumerate() {
            if depth > 0 {
                num_symbol = i + 1;
            }
        }
        write_var_len_uint16(num_symbol - 1, writer)?;
    }

    #[cfg(feature = "debug-tokens")]
    let after_sizes = writer.bits_written();

    // Write each prefix code
    #[allow(clippy::unused_enumerate_index)]
    for (_idx, pc) in prefix_codes.iter().enumerate() {
        let mut num_symbol = 1usize;
        for (i, &depth) in pc.depths[..ALPHABET_SIZE].iter().enumerate() {
            if depth > 0 {
                num_symbol = i + 1;
            }
        }
        #[cfg(feature = "debug-tokens")]
        let before_code = writer.bits_written();

        if num_symbol > 1 {
            write_prefix_code(pc, writer)?;
        }

        #[cfg(feature = "debug-tokens")]
        {
            let code_bits = writer.bits_written() - before_code;
            if prefix_codes.len() <= 8 && code_bits > 0 {
                let depth_slice: Vec<u8> =
                    pc.depths.iter().take(num_symbol.min(16)).copied().collect();
                debug_log!(
                    "    prefix_code[{}]: num_symbol={}, {} bits, depths={:?}{}",
                    _idx,
                    num_symbol,
                    code_bits,
                    depth_slice,
                    if num_symbol > 16 { ", ..." } else { "" }
                );
            }
        }
    }

    #[cfg(feature = "debug-tokens")]
    {
        let total = writer.bits_written() - start_bits;
        debug_log!(
            "  write_prefix_codes: {} codes, config={} bits, sizes={} bits, codes={} bits, total={} bits",
            prefix_codes.len(),
            after_config - start_bits - 1, // -1 for use_prefix_code bit
            after_sizes - after_config,
            writer.bits_written() - after_sizes,
            total
        );
    }

    Ok(())
}

/// Write the context map.
///
/// Matches libjxl's `EncodeContextMap` (`enc_context_map.cc:65-139`):
/// compares three encodings by actual bit cost and emits the cheapest —
/// simple raw-bits, MTF-or-direct Huffman, and ANS+LZ77. Previously this
/// unconditionally emitted raw prefix-code tokens, which is a ~7.6 Kbit
/// regression on the 7425-entry 15-cluster AC context map versus the
/// ANS+LZ77 encoding libjxl produces for the same map.
pub fn write_context_map(code: &EntropyCode, writer: &mut BitWriter) -> Result<()> {
    #[cfg(feature = "debug-tokens")]
    let start_bits = writer.bits_written();

    // Zero or one context: no context map in the bitstream (decoders read one
    // only for two or more contexts; see `write_context_map_for_ans`).
    if code.num_contexts <= 1 {
        return Ok(());
    }

    let context_map = &code.context_map[..code.num_contexts];
    let num_histograms = code.num_prefix_codes;

    // num_histograms == 1 (or an all-zero map): trivial 3-bit encoding.
    let max_val = *context_map.iter().max().unwrap_or(&0);
    if num_histograms <= 1 || max_val == 0 {
        writer.write(1, 1)?; // simple code
        writer.write(2, 0)?; // 0 bits per entry
        return Ok(());
    }

    // Simple encoding is only possible when entry_bits < 4 (≤8 histograms).
    // When possible, compare simple vs non-simple and pick the cheaper one —
    // same as libjxl enc_context_map.cc:113 and the ANS-path writer.
    let entry_bits = super::encode_ans::ceil_log2_nonzero_usize(num_histograms);
    if entry_bits < 4 {
        let simple_cost = 3 + entry_bits * context_map.len();
        let (scratch, pick_simple) = if code.libjxl_log_alpha {
            // libjxl `EncodeContextMap` compares `simple_cost` against the
            // two histogram-build ESTIMATES, not the serialized size
            // (`enc_context_map.cc`: `simple_cost < ans_cost &&
            // simple_cost < mtf_cost`).
            let (buf, ans_cost, mtf_cost) = super::encode_ans::build_ctxmap_libjxl(context_map)?;
            (buf, simple_cost < ans_cost && simple_cost < mtf_cost)
        } else {
            let mut scratch = BitWriter::with_capacity(context_map.len());
            write_context_map_nonsimple(context_map, &mut scratch, false)?;
            let pick_simple = simple_cost <= scratch.bits_written();
            (scratch, pick_simple)
        };

        if pick_simple {
            writer.write(1, 1)?; // simple_context_map = true
            writer.write(2, entry_bits as u64)?;
            for &ctx in context_map {
                writer.write(entry_bits, ctx as u64)?;
            }
        } else {
            let bits_to_copy = scratch.bits_written();
            let scratch_bytes = scratch.finish_with_padding();
            copy_bits(&scratch_bytes, bits_to_copy, writer)?;
        }
    } else {
        write_context_map_nonsimple(context_map, writer, code.libjxl_log_alpha)?;
    }

    #[cfg(feature = "debug-tokens")]
    {
        let total = writer.bits_written() - start_bits;
        debug_log!(
            "  write_context_map: {} contexts, {} histograms, total={} bits",
            code.num_contexts,
            num_histograms,
            total
        );
    }

    Ok(())
}

/// Write a complete entropy code (context map + prefix codes).
pub fn write_entropy_code(code: &EntropyCode, writer: &mut BitWriter) -> Result<()> {
    #[cfg(feature = "std")]
    if std::env::var_os("JXL_ENC_CODING_DUMP").is_some() {
        eprintln!(
            "[ENC-CODING] num_dist={} num_clusters={} prefix=true log_alpha=15 prefix hists={}",
            code.context_map.len(),
            code.prefix_codes.len(),
            code.prefix_codes.len()
        );
        eprintln!("[ENC-CODING] clusters={:?}", code.context_map);
        for (i, c) in code.uint_configs.iter().enumerate() {
            eprintln!(
                "[ENC-CODING] cfg[{i}] split={} msb={} lsb={}",
                c.split_exponent, c.msb_in_token, c.lsb_in_token
            );
        }
    }
    write_context_map(code, writer)?;
    write_prefix_codes(code.prefix_codes, code.uint_configs, writer)?;
    Ok(())
}

/// Write a single prefix code from depth/bits slices (arbitrary alphabet size).
pub(super) fn write_prefix_code_from_slices(
    depths: &[u8],
    _bits: &[u16],
    writer: &mut BitWriter,
) -> Result<()> {
    let mut count = 0usize;
    let mut s4 = [0usize; 4];
    let mut length = 0usize;

    for (i, &d) in depths.iter().enumerate() {
        if d > 0 {
            if count < 4 {
                s4[count] = i;
            }
            count += 1;
            length = i + 1;
        }
    }

    let mut max_bits_counter = length.saturating_sub(1);
    let mut max_bits = 0usize;
    while max_bits_counter > 0 {
        max_bits_counter >>= 1;
        max_bits += 1;
    }

    if count <= 1 {
        writer.write(4, 1)?;
        writer.write(max_bits, s4[0] as u64)?;
        return Ok(());
    }

    if count <= 4 {
        store_simple_huffman_tree(depths, &mut s4, count, max_bits, writer)?;
    } else {
        store_huffman_tree(depths, length, writer)?;
    }

    Ok(())
}

/// Write context map from a raw slice (for OwnedEntropyCode).
fn write_dyn_context_map(context_map: &[u8], writer: &mut BitWriter) -> Result<()> {
    if context_map.is_empty() {
        return Ok(());
    }

    let max_val = *context_map.iter().max().unwrap_or(&0);
    if max_val == 0 {
        writer.write(3, 1)?;
        return Ok(());
    }

    writer.write(3, 0)?;

    let mut tokens: Vec<Token> = Vec::with_capacity(context_map.len());
    for &v in context_map {
        tokens.push(Token::new(0, v as u32));
    }

    // libjxl `EncodeContextMap` uses `HybridUintMethod::kContextMap` —
    // a fixed {2,0,1} config (`enc_ans_params.h` `UintConfig()`).
    let ctxmap_cfg = [HybridUintConfig::new(2, 0, 1)];

    let mut histogram = [0u32; ALPHABET_SIZE];
    for t in &tokens {
        let (tok, _, _) = ctxmap_cfg[0].encode(t.value);
        histogram[tok as usize] += 1;
    }

    let mut ctxmap_depths = [0u8; ALPHABET_SIZE];
    let mut length = ALPHABET_SIZE;
    while length > 0 && histogram[length - 1] == 0 {
        length -= 1;
    }
    create_huffman_tree(&histogram, length.max(1), 15, &mut ctxmap_depths);

    let mut ctxmap_bits = [0u16; ALPHABET_SIZE];
    convert_bit_depths_to_symbols(&ctxmap_depths, &mut ctxmap_bits);

    let ctxmap_code = PrefixCode {
        depths: ctxmap_depths,
        bits: ctxmap_bits,
    };

    write_prefix_codes(&[ctxmap_code], &ctxmap_cfg, writer)?;

    let ctxmap_zero_bit = has_single_used_symbol(&ctxmap_code.depths);
    for t in &tokens {
        let (tok, bits_x, nbits_x) = ctxmap_cfg[0].encode(t.value);
        let encoded = EncodedUint {
            token: tok,
            nbits: nbits_x,
            bits: bits_x,
        };
        let tok = encoded.token as usize;
        let depth = if ctxmap_zero_bit {
            0
        } else {
            ctxmap_code.depths[tok] as usize
        };
        let bits = if depth == 0 {
            0
        } else {
            ctxmap_code.bits[tok] as u64
        };
        let data = bits | ((encoded.bits as u64) << depth);
        let total_bits = depth + encoded.nbits as usize;
        writer.write(total_bits, data)?;
    }

    Ok(())
}

/// Write all dynamically-sized prefix codes.
pub(crate) fn write_dyn_prefix_codes(
    prefix_codes: &[DynPrefixCode],
    uint_configs: &[HybridUintConfig],
    writer: &mut BitWriter,
) -> Result<()> {
    writer.write(1, 1)?; // use_prefix_code = true (Huffman)

    // Write HybridUint config for each code
    for (i, _) in prefix_codes.iter().enumerate() {
        let config = uint_configs
            .get(i)
            .copied()
            .unwrap_or_else(HybridUintConfig::default_config);
        super::encode_ans::write_hybrid_uint_config_value(15, &config, writer)?;
    }

    // Write alphabet sizes
    for pc in prefix_codes {
        let mut num_symbol = 1usize;
        for (i, &d) in pc.depths.iter().enumerate() {
            if d > 0 {
                num_symbol = i + 1;
            }
        }
        write_var_len_uint16(num_symbol - 1, writer)?;
    }

    // Write each prefix code
    for pc in prefix_codes {
        let mut num_symbol = 1usize;
        for (i, &d) in pc.depths.iter().enumerate() {
            if d > 0 {
                num_symbol = i + 1;
            }
        }
        if num_symbol > 1 {
            write_prefix_code_from_slices(&pc.depths, &pc.bits, writer)?;
        }
    }

    Ok(())
}

/// A Huffman prefix code with dynamically-sized alphabet.
///
/// Unlike `PrefixCode` which has a fixed `ALPHABET_SIZE=64` alphabet,
/// this supports arbitrary alphabet sizes needed for LZ77 with Huffman
/// (where min_symbol=512, giving symbols up to ~544).
#[derive(Clone)]
pub struct DynPrefixCode {
    /// Bit depth (length) for each symbol in the alphabet.
    pub depths: Vec<u8>,
    /// Bit pattern for each symbol in the alphabet.
    pub bits: Vec<u16>,
}

/// An owned entropy code (context map + prefix codes on the heap).
///
/// Unlike `EntropyCode` which borrows from static data, this holds owned
/// data built dynamically from actual token frequencies.
pub struct OwnedEntropyCode {
    /// Context map: maps context ID -> prefix code index.
    pub context_map: Vec<u8>,
    /// Prefix codes (dynamically-sized Huffman codes).
    pub prefix_codes: Vec<DynPrefixCode>,
    /// Cached fixed-size prefix codes for as_entropy_code() (None if alphabet > 64).
    static_codes: Option<Vec<PrefixCode>>,
    /// Per-prefix-code HybridUint configs (empty = default {4,2,0} for all).
    pub uint_configs: Vec<HybridUintConfig>,
    /// When true, a nested non-simple context map is coded with libjxl's
    /// `log_alpha_size` convention (strict-parity callers only).
    pub libjxl_log_alpha: bool,
}

impl OwnedEntropyCode {
    /// Borrow as a fixed-size `EntropyCode` for use with `write_token` etc.
    ///
    /// Panics if any prefix code has alphabet size > `ALPHABET_SIZE` (64).
    /// Use `write_header()` and `write_tokens()` directly for larger alphabets.
    pub fn as_entropy_code(&self) -> EntropyCode<'_> {
        self.static_codes
            .as_ref()
            .map(|codes| {
                EntropyCode::new(&self.context_map, codes)
                    .with_uint_configs(&self.uint_configs)
            })
            .expect("as_entropy_code() called on code with alphabet > 64; use write_header()/write_tokens() instead")
    }

    /// Write the entropy code header (context map + prefix codes) to the bitstream.
    pub fn write_header(&self, writer: &mut BitWriter) -> Result<()> {
        #[cfg(feature = "std")]
        if self.static_codes.is_none() && std::env::var_os("JXL_ENC_CODING_DUMP").is_some() {
            eprintln!(
                "[ENC-CODING] num_dist={} num_clusters={} prefix=true log_alpha=15 prefix hists={}",
                self.context_map.len(),
                self.prefix_codes.len(),
                self.prefix_codes.len()
            );
            eprintln!("[ENC-CODING] clusters={:?}", self.context_map);
            for (i, c) in self.uint_configs.iter().enumerate() {
                eprintln!(
                    "[ENC-CODING] cfg[{i}] split={} msb={} lsb={}",
                    c.split_exponent, c.msb_in_token, c.lsb_in_token
                );
            }
        }
        if let Some(ref codes) = self.static_codes {
            // Use proven fixed-size path when alphabet fits in ALPHABET_SIZE
            let code = EntropyCode::new(&self.context_map, codes)
                .with_uint_configs(&self.uint_configs)
                .with_libjxl_log_alpha(self.libjxl_log_alpha);
            write_entropy_code(&code, writer)
        } else {
            // Dynamic path for large alphabets (e.g. Huffman+LZ77 with min_symbol=512)
            write_dyn_context_map(&self.context_map, writer)?;
            write_dyn_prefix_codes(&self.prefix_codes, &self.uint_configs, writer)?;
            Ok(())
        }
    }

    /// Write tokens using this entropy code.
    pub fn write_tokens_owned(
        &self,
        tokens: &[Token],
        lz77: Option<&Lz77Params>,
        writer: &mut BitWriter,
    ) -> Result<()> {
        if let Some(ref codes) = self.static_codes {
            // Use proven fixed-size path when alphabet fits in ALPHABET_SIZE
            let code =
                EntropyCode::new(&self.context_map, codes).with_uint_configs(&self.uint_configs);
            write_tokens(tokens, &code, lz77, writer)
        } else {
            // Dynamic path for large alphabets. Per-code singleton mask —
            // see `has_single_used_symbol`.
            let zero_bit: alloc::vec::Vec<bool> = self
                .prefix_codes
                .iter()
                .map(|pc| has_single_used_symbol(&pc.depths))
                .collect();
            for token in tokens {
                let prefix_idx = self.context_map[token.context() as usize] as usize;
                let (encoded, sym) = match self.uint_configs.get(prefix_idx) {
                    Some(cfg) => encode_token_value_with_config(token, lz77, cfg),
                    None => encode_token_value(token, lz77),
                };
                let pc = &self.prefix_codes[prefix_idx];
                let tok = sym as usize;
                let depth = if zero_bit[prefix_idx] {
                    0
                } else {
                    pc.depths[tok] as usize
                };
                let bits = if depth == 0 { 0 } else { pc.bits[tok] as u64 };
                let data = bits | ((encoded.bits as u64) << depth);
                let total_bits = depth + encoded.nbits as usize;
                writer.write(total_bits, data)?;
            }
            Ok(())
        }
    }
}

/// One prefix code per context. Keeping the distance context separate makes
/// a constant distance symbol a zero-bit code even in a mixed stream.
pub(crate) fn build_entropy_code_unclustered<'a>(
    tokens: impl IntoIterator<Item = &'a Token>,
    configs: &[HybridUintConfig],
    lz77: Option<&Lz77Params>,
) -> OwnedEntropyCode {
    let mut histograms = vec![vec![0u32; 1]; configs.len()];
    for token in tokens {
        let context = token.context() as usize;
        let (_, symbol) = encode_token_value_with_config(token, lz77, &configs[context]);
        let histogram = &mut histograms[context];
        let symbol = symbol as usize;
        if symbol >= histogram.len() {
            histogram.resize(symbol + 1, 0);
        }
        histogram[symbol] += 1;
    }
    let prefix_codes = histograms
        .iter()
        .map(|histogram| {
            let mut depths = vec![0; histogram.len()];
            if histogram.iter().any(|&count| count != 0) {
                create_huffman_tree(histogram, histogram.len(), 15, &mut depths);
            } else {
                depths[0] = 1;
            }
            let mut bits = vec![0; histogram.len()];
            convert_bit_depths_to_symbols(&depths, &mut bits);
            DynPrefixCode { depths, bits }
        })
        .collect();
    OwnedEntropyCode {
        context_map: (0..configs.len() as u8).collect(),
        prefix_codes,
        static_codes: None,
        uint_configs: configs.to_vec(),
        libjxl_log_alpha: false,
    }
}

/// Build an optimal entropy code from collected tokens.
///
/// 1. Creates per-context histograms from all tokens.
/// 2. Clusters histograms (max 8 clusters) to produce a context map.
/// 3. Builds a Huffman tree for each cluster.
///
/// Returns an `OwnedEntropyCode` ready for writing.
#[allow(dead_code)] // simple-form entry point; live callers thread options via _with_options
pub fn build_entropy_code(tokens: &[Token], num_contexts: usize) -> OwnedEntropyCode {
    build_entropy_code_with_options(tokens, num_contexts, false, None)
}

/// Build an optimal entropy code from collected tokens with optional enhanced clustering.
///
/// When `enhanced_clustering` is true, uses pair merge refinement. Note that the enhanced
/// clustering algorithm was designed for ANS entropy coding and the cost model may not
/// accurately predict Huffman code sizes. This is experimental.
///
/// When `lz77` is Some, LZ77 length tokens use Lz77UintCoder and are offset by min_symbol.
pub fn build_entropy_code_with_options(
    tokens: &[Token],
    num_contexts: usize,
    enhanced_clustering: bool,
    lz77: Option<&Lz77Params>,
) -> OwnedEntropyCode {
    build_entropy_code_with_uint_method(
        tokens,
        num_contexts,
        enhanced_clustering,
        lz77,
        UintConfigMethod::None,
    )
}

/// `build_entropy_code_with_options` with an explicit HybridUint config
/// selection method (libjxl `HistogramParams::HybridUintMethod`).
///
/// libjxl runs `ChooseUintConfigs` for prefix streams exactly like ANS
/// (`enc_ans.cc` — the uint config is serialized and applied regardless of
/// coder type). Streams built under default `HistogramParams` (permutation
/// codes, MA-tree codes) use `Best`.
pub fn build_entropy_code_with_uint_method(
    tokens: &[Token],
    num_contexts: usize,
    enhanced_clustering: bool,
    lz77: Option<&Lz77Params>,
    uint_method: UintConfigMethod,
) -> OwnedEntropyCode {
    build_entropy_code_from_token_groups(
        &[tokens],
        num_contexts,
        enhanced_clustering,
        lz77,
        uint_method,
    )
}

/// Clustering selector for the prefix-code path.
///
/// `Zenjxl` callers pass [`PrefixClustering::Legacy`] (the libjxl-tiny
/// histogram clustering: Huffman bit-cost distance, 64-bit distinct
/// threshold, 8-cluster cap). Strict `EncoderStrategy::Libjxl` callers pass
/// [`PrefixClustering::Libjxl`] with the `ClusteringType` libjxl's
/// `HistogramParams` schedule prescribes for that stream — the enhanced
/// `FastClusterHistograms` port (Shannon-entropy distance, 48.0 threshold)
/// is then used regardless of alphabet size, matching
/// `enc_cluster.cc::ClusterHistograms`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PrefixClustering {
    /// Historical tiny clustering; falls back to enhanced `Best` when the
    /// alphabet exceeds [`ALPHABET_SIZE`].
    Legacy,
    /// libjxl `ClusterHistograms` with the given `ClusteringType`
    /// (`Fastest` caps at 4 clusters, `Fast`/`Best` at `max_histograms`).
    Libjxl(ClusteringType),
}

/// Build an optimal Huffman entropy code from multiple token groups without merging.
///
/// Like `build_entropy_code_with_options`, but accepts separate token slices
/// (e.g., per-group tokens) to avoid allocating a merged copy.
///
/// `uint_method` selects the HybridUint config strategy applied after
/// clustering — histograms are always built on the default {4,2,0} mapping
/// (matching libjxl, which clusters `params.UintConfig()`-mapped symbols
/// before `ChooseUintConfigs` re-bins under the chosen configs). The method
/// is ignored when `lz77` is active (the merged LZ77 length histograms are
/// not separable per config).
pub fn build_entropy_code_from_token_groups(
    groups: &[&[Token]],
    num_contexts: usize,
    enhanced_clustering: bool,
    lz77: Option<&Lz77Params>,
    uint_method: UintConfigMethod,
) -> OwnedEntropyCode {
    build_entropy_code_from_token_groups_with_clustering(
        groups,
        num_contexts,
        if enhanced_clustering {
            PrefixClustering::Libjxl(ClusteringType::Best)
        } else {
            PrefixClustering::Legacy
        },
        lz77,
        uint_method,
        // Historical cap for the enhanced path.
        8,
    )
}

/// `build_entropy_code_from_token_groups` with an explicit clustering
/// selector and histogram cap (libjxl `kClustersLimit` for strict callers).
pub fn build_entropy_code_from_token_groups_with_clustering(
    groups: &[&[Token]],
    num_contexts: usize,
    clustering: PrefixClustering,
    lz77: Option<&Lz77Params>,
    uint_method: UintConfigMethod,
    max_histograms: usize,
) -> OwnedEntropyCode {
    build_prefix_entropy_code(
        groups,
        num_contexts,
        clustering,
        lz77,
        uint_method,
        max_histograms,
        false,
    )
}

pub(crate) fn build_icc_entropy_code_with_lz77(
    tokens: &[Token],
    num_contexts: usize,
    lz77: &Lz77Params,
) -> OwnedEntropyCode {
    build_prefix_entropy_code(
        &[tokens],
        num_contexts,
        PrefixClustering::Legacy,
        Some(lz77),
        UintConfigMethod::None,
        8,
        true,
    )
}

fn build_prefix_entropy_code(
    groups: &[&[Token]],
    num_contexts: usize,
    clustering: PrefixClustering,
    lz77: Option<&Lz77Params>,
    uint_method: UintConfigMethod,
    max_histograms: usize,
    forced_prefix: bool,
) -> OwnedEntropyCode {
    // Compute the required alphabet size. Most streams fit in ALPHABET_SIZE (64),
    // but large hybrid-uint values overflow it — e.g. VarDCT near-lossless DC
    // residuals at distance < ~0.03 reach token symbols 64-66 (#94). Size the
    // alphabet to the actual maximum symbol so the prefix code covers every
    // token instead of panicking on out-of-range indexing.
    let alphabet_size = if let Some(lz77_params) = lz77 {
        // min_symbol + max possible Lz77UintCoder token (1 + floor_log2(u32::MAX) = 32)
        (lz77_params.min_symbol as usize + 32).max(ALPHABET_SIZE)
    } else {
        let mut max_sym = 0usize;
        for group in groups {
            for token in *group {
                let (_encoded, sym) = encode_token_value(token, lz77);
                max_sym = max_sym.max(sym as usize);
            }
        }
        (max_sym + 1).max(ALPHABET_SIZE)
    };

    // Track raw token values per context so `ChooseUintConfigs`-style
    // optimization can re-bin the clustered histograms under a non-default
    // HybridUintConfig (libjxl `enc_ans.cc::ChooseUintConfigs`).
    let track_freqs = uint_method != UintConfigMethod::None && lz77.is_none();
    let mut value_freqs: Vec<alloc::collections::BTreeMap<u32, u32>> = if track_freqs {
        (0..num_contexts)
            .map(|_| alloc::collections::BTreeMap::new())
            .collect()
    } else {
        Vec::new()
    };

    // Build per-context histograms (Vec-based for arbitrary alphabet size)
    let mut histograms: Vec<Vec<u32>> = (0..num_contexts)
        .map(|_| vec![0u32; alphabet_size])
        .collect();
    let mut total_counts: Vec<u32> = vec![0; num_contexts];
    for group in groups {
        for token in *group {
            let ctx = token.context() as usize;
            let (_encoded, sym) = encode_token_value(token, lz77);
            histograms[ctx][sym as usize] += 1;
            total_counts[ctx] += 1;
            if track_freqs {
                *value_freqs[ctx].entry(token.value).or_insert(0) += 1;
            }
        }
    }

    // Cluster histograms
    // For large alphabets (LZ77 with Huffman), always use enhanced clustering to
    // merge histograms properly. The fast TinyHistogram path only supports ALPHABET_SIZE=64.
    // `PrefixClustering::Libjxl` always takes the enhanced path — libjxl's
    // `ClusterHistograms` is Shannon-based for every stream kind.
    let use_enhanced = match clustering {
        PrefixClustering::Legacy => alphabet_size > ALPHABET_SIZE,
        PrefixClustering::Libjxl(_) => true,
    };
    let (context_map, clustered_counts, clustered_totals) = if !use_enhanced {
        // Fast path: use the fixed-size TinyHistogram clustering for small alphabets
        use crate::vardct::cluster::{Histogram as TinyHistogram, cluster_histograms};

        let mut tiny_histograms: Vec<TinyHistogram> =
            (0..num_contexts).map(|_| TinyHistogram::new()).collect();
        for (ctx, (histo, &total)) in histograms.iter().zip(total_counts.iter()).enumerate() {
            for (sym, &count) in histo.iter().enumerate() {
                tiny_histograms[ctx].counts[sym] = count;
            }
            tiny_histograms[ctx].total_count = total;
        }

        #[cfg(feature = "debug-tokens")]
        {
            for (i, h) in tiny_histograms.iter().enumerate() {
                let nz: Vec<(usize, u32)> = h
                    .counts
                    .iter()
                    .enumerate()
                    .filter(|&(_, &c)| c > 0)
                    .map(|(s, &c)| (s, c))
                    .collect();
                crate::vardct::debug_log::write_debug_log(&format!(
                    "  precluster ctx {}: total={} syms={:?}",
                    i, h.total_count, nz
                ));
            }
        }
        let context_map = cluster_histograms(&mut tiny_histograms);
        #[cfg(feature = "debug-tokens")]
        crate::vardct::debug_log::write_debug_log(&format!(
            "  precluster result: {} -> {} histograms, ctx_map={:?}",
            num_contexts,
            tiny_histograms.len(),
            context_map
        ));
        let counts: Vec<Vec<u32>> = tiny_histograms.iter().map(|h| h.counts.to_vec()).collect();
        let totals: Vec<u32> = tiny_histograms.iter().map(|h| h.total_count).collect();
        (context_map, counts, totals)
    } else {
        use crate::entropy_coding::cluster::{
            ClusteringType, EntropyType, cluster_forced_prefix_histograms,
            cluster_histograms as enhanced_cluster,
        };
        use crate::entropy_coding::histogram::Histogram as EnhancedHistogram;

        let enhanced_histos: Vec<EnhancedHistogram> = histograms
            .iter()
            .map(|h| {
                let counts: Vec<i32> = h.iter().map(|&c| c as i32).collect();
                EnhancedHistogram::from_counts(&counts)
            })
            .collect();

        // `PrefixClustering::Legacy` reaches here only via the
        // alphabet-overflow fallback, which historically hardcoded `Best`.
        let cluster_type = match clustering {
            PrefixClustering::Legacy => ClusteringType::Best,
            PrefixClustering::Libjxl(ct) => ct,
        };
        let result = if forced_prefix {
            cluster_forced_prefix_histograms(cluster_type, &enhanced_histos, max_histograms)
        } else {
            enhanced_cluster(
                cluster_type,
                EntropyType::Huffman,
                &enhanced_histos,
                max_histograms,
            )
        }
        .expect("Enhanced clustering failed");

        let counts: Vec<Vec<u32>> = result
            .histograms
            .iter()
            .map(|h| h.counts.iter().map(|&c| c as u32).collect())
            .collect();
        let totals: Vec<u32> = counts.iter().map(|c| c.iter().sum()).collect();
        let ctx_map: Vec<u8> = result.symbols.iter().map(|&s| s as u8).collect();
        (ctx_map, counts, totals)
    };

    // libjxl `ChooseUintConfigs` (enc_ans.cc): after clustering, pick a
    // per-histogram HybridUint config by exact cost and re-bin the clustered
    // histograms under it. Applies to prefix streams exactly like ANS — the
    // serialized stream then carries the chosen configs.
    let (clustered_counts, uint_configs): (Vec<Vec<u32>>, Vec<HybridUintConfig>) = if !track_freqs {
        (clustered_counts, Vec::new())
    } else {
        let num_histograms = clustered_counts.len();
        let mut merged: Vec<alloc::collections::BTreeMap<u32, u32>> = (0..num_histograms)
            .map(|_| alloc::collections::BTreeMap::new())
            .collect();
        for (ctx, &cm) in context_map.iter().enumerate() {
            for (&v, &c) in &value_freqs[ctx] {
                *merged[cm as usize].entry(v).or_insert(0) += c;
            }
        }
        let cfgs = match uint_method {
            UintConfigMethod::Best => {
                super::encode_ans::optimize_uint_configs_libjxl_best_from_freqs(&merged, None)
            }
            UintConfigMethod::Fast => {
                super::encode_ans::optimize_uint_configs_fast_from_freqs(&merged, None, false)
            }
            UintConfigMethod::None => unreachable!(),
        };
        let mut rebinned: Vec<Vec<u32>> = vec![Vec::new(); num_histograms];
        for (ctx, &cm) in context_map.iter().enumerate() {
            let h = cm as usize;
            let cfg = &cfgs[h];
            for (&v, &c) in &value_freqs[ctx] {
                let (tok, _, _) = cfg.encode(v);
                let t = tok as usize;
                if rebinned[h].len() <= t {
                    rebinned[h].resize(t + 1, 0);
                }
                rebinned[h][t] += c;
            }
        }
        (rebinned, cfgs)
    };

    // Build a DynPrefixCode from each clustered histogram
    let prefix_codes: Vec<DynPrefixCode> = clustered_counts
        .iter()
        .zip(clustered_totals.iter())
        .map(|(counts, &total)| {
            let alpha = counts.len().max(1);
            let mut depths = vec![0u8; alpha];
            let mut bits = vec![0u16; alpha];
            if total > 0 {
                create_huffman_tree(counts, alpha, 15, &mut depths);
            } else {
                depths[0] = 1;
            }
            convert_bit_depths_to_symbols(&depths, &mut bits);
            DynPrefixCode { depths, bits }
        })
        .collect();

    // Build cached static codes if alphabet fits in ALPHABET_SIZE
    let max_sym = clustered_counts.iter().map(|c| c.len()).max().unwrap_or(0);
    let static_codes = if max_sym <= ALPHABET_SIZE {
        Some(
            prefix_codes
                .iter()
                .map(|dpc| {
                    let mut depths = [0u8; ALPHABET_SIZE];
                    let mut bits = [0u16; ALPHABET_SIZE];
                    let len = dpc.depths.len().min(ALPHABET_SIZE);
                    depths[..len].copy_from_slice(&dpc.depths[..len]);
                    bits[..len].copy_from_slice(&dpc.bits[..len]);
                    PrefixCode { depths, bits }
                })
                .collect(),
        )
    } else {
        None
    };

    OwnedEntropyCode {
        context_map,
        prefix_codes,
        static_codes,
        uint_configs,
        libjxl_log_alpha: false,
    }
}

/// Write pre-collected tokens using the given entropy code.
pub fn write_tokens(
    tokens: &[Token],
    code: &EntropyCode,
    lz77: Option<&Lz77Params>,
    writer: &mut BitWriter,
) -> Result<()> {
    // Per-code singleton mask — see `has_single_used_symbol`: singleton
    // codes are announced as 0-bit simple codes in the header, so token
    // emission must also write 0 symbol bits.
    let zero_bit: alloc::vec::Vec<bool> = code
        .prefix_codes
        .iter()
        .map(|pc| has_single_used_symbol(&pc.depths))
        .collect();
    for token in tokens {
        let prefix_idx = code.context_map[token.context() as usize] as usize;
        let (encoded, sym) = match code.uint_configs.get(prefix_idx) {
            Some(cfg) => encode_token_value_with_config(token, lz77, cfg),
            None => super::encode::encode_token_value(token, lz77),
        };
        let pc = &code.prefix_codes[prefix_idx];
        let tok = sym as usize;
        // Bounds + coverage guards (sweep issue #97): an out-of-alphabet
        // token index-panicked; a codeless symbol in a multi-symbol code
        // silently wrote only its extra bits (zero Huffman bits) — the
        // zenjpeg #194 mechanism. Loud errors instead.
        let depth = if zero_bit[prefix_idx] {
            0
        } else {
            let Some(&d) = pc.depths.get(tok) else {
                return Err(crate::error::Error::InvalidInput(alloc::format!(
                    "token symbol {tok} exceeds the prefix-code alphabet"
                )));
            };
            if d == 0 {
                return Err(crate::error::Error::InvalidInput(alloc::format!(
                    "prefix code has no bits for symbol {tok} — emitting it \
                     would silently corrupt the stream"
                )));
            }
            d as usize
        };
        let bits = if depth == 0 { 0 } else { pc.bits[tok] as u64 };
        let data = bits | ((encoded.bits as u64) << depth);
        let total_bits = depth + encoded.nbits as usize;
        writer.write(total_bits, data)?;
    }
    Ok(())
}
