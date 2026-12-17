/*
 * SPDX-FileCopyrightText: 2026 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

//! Prefix-free codes for [`CompVFunc`].
//!
//! Symbols are parametric over a symbol type `W` (any [`PrimitiveInteger`]). A
//! [`Coder<W>`] turns a symbol into a codeword (or flags it as escaped); a
//! [`Decoder<W>`] turns the high bits of a [`max_codeword_len`]-bit window
//! back into a symbol (or returns `None` for the escape codeword).
//!
//! [`max_codeword_len`] is the depth of the prefix code tree (at most
//! `usize::BITS` - 2 bits). Escaped symbols carry an additional literal field
//! whose width is [`escaped_symbols_len`].
//!
//! [`CompVFunc`]: crate::func::CompVFunc
//! [`PrimitiveInteger`]: num_primitive::PrimitiveInteger
//! [`max_codeword_len`]: Decoder::max_codeword_len
//! [`escaped_symbols_len`]: Decoder::escaped_symbols_len

use mem_dbg::{MemDbg, MemSize};
use num_primitive::PrimitiveInteger;
use std::collections::HashMap;
use std::hash::Hash;

/// Per-block decoding parameters, co-located for cache efficiency.
#[derive(Debug, Clone, Copy, MemSize, MemDbg)]
#[mem_size(flat)]
#[repr(C)]
#[cfg_attr(
    feature = "epserde",
    derive(epserde::Epserde),
    epserde(checkable, no_bit_scan),
    epserde(zero_copy)
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BlockInfo {
    /// Cumulative number of symbols up to and including this length block.
    pub(crate) how_many_up_to_block: u32,
    /// Right-shift amount, equal to `max_codeword_len − block_length`.
    pub(crate) shift: u32,
}

/// A factory for a [`Coder<W>`], given a frequency map.
///
/// Implementations represent a *family* of codes (e.g. Huffman); the
/// concrete code is built per data distribution.
pub trait Codec<W> {
    /// The type of the coders built by [`build_coder`](Codec::build_coder).
    type Coder: Coder<W>;
    /// Builds a coder for the given symbol → frequency map.
    ///
    /// All frequencies must be strictly positive, and the map must be
    /// non-empty: the empty map is not supported. A coder built from an empty
    /// map is degenerate: every symbol is escaped and its decoder matches no
    /// window value, so decoding is unspecified (the branchy
    /// [Huffman](HuffmanConf) decoder returns `None` for every window;
    /// the branchless one has a debug assertion).
    fn build_coder(&self, frequencies: &HashMap<W, usize>) -> Self::Coder;
}

/// A prefix-free encoder for `W` symbols.
pub trait Coder<W> {
    /// The type of the matching decoder, returned by
    /// [`into_decoder`](Coder::into_decoder).
    type Decoder: Decoder<W>;

    /// Returns the codeword for `symbol`, or `None` if `symbol` must be
    /// escaped.
    ///
    /// The returned codeword is [`codeword_len(symbol)`] bits wide and
    /// is laid out so that bit *l* of the returned `usize` is the *l*-th
    /// bit appended to the data array. With the layout used by
    /// [`CompVFunc`], that means bit 0 is the most significant bit of
    /// the canonical (MSB-first) codeword.
    ///
    /// [`CompVFunc`]: crate::func::CompVFunc
    /// [`codeword_len(symbol)`]: Self::codeword_len
    fn encode(&self, symbol: W) -> Option<usize>;

    /// Returns the prefix code length in bits for `symbol`.
    ///
    /// For escaped symbols this is [`max_codeword_len`](Self::max_codeword_len).
    fn codeword_len(&self, symbol: W) -> u32;

    /// Returns the total encoded length in bits for `symbol`.
    ///
    /// For non-escaped symbols this equals [`codeword_len`]. For escaped
    /// symbols this is [`max_codeword_len`] + [`escaped_symbols_len`].
    ///
    /// [`max_codeword_len`]: Self::max_codeword_len
    /// [`escaped_symbols_len`]: Self::escaped_symbols_len
    /// [`codeword_len`]: Self::codeword_len
    fn encoded_len(&self, symbol: W) -> u32;

    /// Returns the maximum prefix code length across all symbols.
    fn max_codeword_len(&self) -> u32;

    /// Returns the escape codeword (length is
    /// [`max_codeword_len`](Self::max_codeword_len)).
    fn escape_codeword(&self) -> usize;

    /// Returns the length in bits of escaped symbols, or zero if the code has
    /// no escape.
    fn escaped_symbols_len(&self) -> u32;

    /// Returns the empirical entropy of the symbol distribution, in bits.
    fn entropy(&self) -> f64;

    /// Builds the matching decoder.
    fn into_decoder(self) -> Self::Decoder;
}

/// A prefix-free decoder for `W` symbols.
pub trait Decoder<W> {
    /// Decodes the prefix codeword found in the high bits of a
    /// [`max_codeword_len`](Self::max_codeword_len)-bit window.
    ///
    /// The first bit of the codeword is at bit position
    /// `max_codeword_len - 1` of `value`; lower bits hold whatever
    /// follows in the data and are masked off by the canonical-Huffman
    /// algorithm.
    ///
    /// Returns `Some(symbol)` for a normal codeword, or `None` if
    /// the codeword is the escape codeword (the caller must then
    /// read the literal value separately).
    fn decode(&self, value: usize) -> Option<W>;

    /// The maximum prefix code length in bits. This is the width of
    /// the read window expected by [`decode`](Self::decode).
    fn max_codeword_len(&self) -> u32;

    /// The length in bits of escaped symbols, or zero if the code has
    /// no escape.
    fn escaped_symbols_len(&self) -> u32;
}

/// A length-limited canonical Huffman codec.
///
/// Lengths are computed with the in-place Moffat–Katajainen algorithm, then
/// optionally truncated according to
/// [`max_decoding_table_len`](Self::max_decoding_table_len) and
/// [`entropy_threshold`](Self::entropy_threshold) using the techniques from
/// “[Fast scalable construction of (compressed static | minimal perfect hash)
/// functions]”. Symbols beyond the cutoff are *escaped*: they share a single
/// dedicated escape codeword followed by a literal [`escaped_symbols_len`]-bit
/// field. The decoder uses [canonical codes].
///
/// # References
///
/// Alistair Moffat and Jyrki Katajainen. [In-place calculation of
/// minimum-redundancy codes]. In *Workshop on Algorithms and Data Structures*,
/// pp. 393–402. Berlin, Heidelberg: Springer Berlin Heidelberg, 1995.
///
/// Eugene S. Schwartz and Bruce Kallick. [Generating a canonical prefix
/// encoding]. *Communications of the ACM* 7(3), pp. 166-169, 1964.
///
/// Marco Genuzio, Giuseppe Ottaviano, and Sebastiano Vigna. [Fast scalable
/// construction of (\[compressed\] static | minimal perfect hash)
/// functions](https://doi.org/10.1016/j.ic.2020.104517). Information and
/// Computation, 273:104517, 2020.
///
/// [In-place calculation of minimum-redundancy codes]: https://dl.acm.org/doi/10.5555/645930.672864
/// [Generating a canonical prefix encoding]: https://doi.org/10.1145/363958.363991
/// [canonical codes]: https://doi.org/10.1145/363958.363991
/// [`escaped_symbols_len`]: Decoder::escaped_symbols_len
#[derive(Debug, Clone, Copy)]
pub struct HuffmanConf {
    /// Target cap on the number of blocks in the canonical decoding table,
    /// *including* the escape block when escaping occurs. Values below two are
    /// normalized to two so a nonempty alphabet can retain one length class and
    /// one escape block. For larger values, at most
    /// `max_decoding_table_len - 1` distinct codeword lengths are kept, and
    /// symbols beyond the cut are encoded via the escape codeword followed
    /// by a literal. Default: 20.
    pub max_decoding_table_len: usize,
    /// Cumulative-entropy fraction threshold: the table is cut once
    /// the cumulative bit length of the codewords kept exceeds this
    /// fraction of the overall bit length. Symbols beyond the cut
    /// are diverted to the escape codeword. Default: 0.9.
    pub entropy_threshold: f64,
}

impl Default for HuffmanConf {
    fn default() -> Self {
        Self::new()
    }
}

impl HuffmanConf {
    /// Returns a new Huffman configuration with sensible defaults (table length
    /// 20, entropy threshold 0.9).
    pub const fn new() -> Self {
        Self {
            max_decoding_table_len: 20,
            entropy_threshold: 0.9,
        }
    }

    /// Returns a Huffman codec with no decoding-table-length cap and no
    /// entropy cut: no symbol is escaped for table-size or entropy reasons.
    /// A single intrinsic cap still applies: codewords cannot exceed
    /// `usize::BITS - 2` bits (the width of the decoder's read window), so on
    /// a distribution skewed enough to produce a deeper code the deepest
    /// symbols are escaped rather than assigned an unrepresentable codeword.
    pub const fn unlimited() -> Self {
        Self {
            max_decoding_table_len: usize::MAX,
            entropy_threshold: 1.0,
        }
    }

    /// Returns a Huffman codec with custom limits.
    ///
    /// # Arguments
    ///
    /// * `max_decoding_table_len` - targets the number of blocks in the
    ///   canonical decoding table, including the escape block when escaping
    ///   occurs. Values below two are normalized to two; otherwise at most
    ///   `max_decoding_table_len - 1` distinct codeword lengths are kept.
    ///
    /// * `entropy_threshold` - the cumulative-entropy fraction
    ///   beyond which infrequent symbols are diverted to the escape
    ///   codeword.
    pub const fn length_limited(max_decoding_table_len: usize, entropy_threshold: f64) -> Self {
        Self {
            max_decoding_table_len,
            entropy_threshold,
        }
    }
}

/// A canonical Huffman coder.
///
/// Instances are built by [`HuffmanConf`] (see [`Codec::build_coder`]) for a
/// given symbol distribution; the matching decoder is returned by
/// [`into_decoder`](Coder::into_decoder).
#[derive(Debug, Clone)]
pub struct HuffmanCoder<W> {
    /// Codeword for each non-escaped symbol, plus the escape codeword at the
    /// end. Bit *l* of an entry is the *l*-th bit appended to the data, that
    /// is, bit 0 is the MSB of the canonical (MSB-first) codeword.
    codeword: Box<[usize]>,
    /// Length of each entry in [`Self::codeword`]. The last entry is
    /// the escape length.
    codeword_len: Box<[u32]>,
    /// The symbols, in order of decreasing frequency, kept up to the
    /// cutpoint. The last entry is a placeholder sentinel (not a real
    /// symbol) when the code has an escape.
    symbol: Box<[W]>,
    /// Inverse map: symbol → rank position in [`Self::symbol`]. Symbols
    /// not in the map are escaped.
    symbol_to_rank: HashMap<W, usize>,
    /// The length in bits of the literal field for escaped symbols.
    escaped_symbols_len: u32,
    /// The length in bits of the escape codeword.
    escape_codeword_len: u32,
    /// Empirical entropy of the symbol distribution, in bits. Used for
    /// testing and debugging.
    entropy: f64,
}

impl<W: PrimitiveInteger + Hash> Codec<W> for HuffmanConf {
    type Coder = HuffmanCoder<W>;
    fn build_coder(&self, frequencies: &HashMap<W, usize>) -> HuffmanCoder<W> {
        build_huffman_coder(
            frequencies,
            self.max_decoding_table_len.max(2),
            self.entropy_threshold,
        )
    }
}

impl<W: PrimitiveInteger + Hash> Coder<W> for HuffmanCoder<W> {
    type Decoder = HuffmanDecoder<W>;

    fn encode(&self, symbol: W) -> Option<usize> {
        self.symbol_to_rank.get(&symbol).map(|&r| self.codeword[r])
    }

    fn codeword_len(&self, symbol: W) -> u32 {
        match self.symbol_to_rank.get(&symbol) {
            Some(&r) => self.codeword_len[r],
            None => self.escape_codeword_len,
        }
    }

    fn encoded_len(&self, symbol: W) -> u32 {
        match self.symbol_to_rank.get(&symbol) {
            Some(&r) => self.codeword_len[r],
            None => self.escape_codeword_len + self.escaped_symbols_len,
        }
    }

    #[inline(always)]
    fn max_codeword_len(&self) -> u32 {
        *self.codeword_len.last().unwrap_or(&0)
    }

    #[inline(always)]
    fn escape_codeword(&self) -> usize {
        *self.codeword.last().unwrap_or(&0)
    }

    #[inline(always)]
    fn escaped_symbols_len(&self) -> u32 {
        self.escaped_symbols_len
    }

    fn entropy(&self) -> f64 {
        self.entropy
    }

    fn into_decoder(self) -> HuffmanDecoder<W> {
        let has_escape = self.escape_codeword_len > 0;
        let size = self.codeword.len();

        if size == 0 {
            return HuffmanDecoder {
                last_codeword_plus_one: Box::new([]),
                block_info: Box::new([]),
                symbol: Box::new([]),
                num_coded_symbols: 0,
                max_codeword_len: 0,
                escaped_symbols_len: 0,
                branchless: false,
            };
        }

        let w = self.max_codeword_len();
        assert!(
            w <= usize::BITS - 2,
            "Codeword length must not exceed {}",
            usize::BITS - 2
        );

        // Number of distinct length blocks (plus one sentinel when
        // the code has an escape; see below).
        let mut decoding_table_length: usize = 1;
        if size > 1 {
            for i in (0..size - 1).rev() {
                debug_assert!(
                    self.codeword_len[i] <= self.codeword_len[i + 1],
                    "lengths must be non-decreasing"
                );
                if self.codeword_len[i] != self.codeword_len[i + 1] {
                    decoding_table_length += 1;
                }
            }
        }
        if has_escape {
            decoding_table_length += 1;
        }

        let mut block_info: Vec<BlockInfo> = vec![
            BlockInfo {
                how_many_up_to_block: 0,
                shift: 0,
            };
            decoding_table_length
        ];
        let mut last_codeword_plus_one: Vec<usize> = vec![0; decoding_table_length];

        // p is the current block index; word tracks the canonical codeword
        // counter (MSB-first as an integer); prev_l is the length of the
        // previous block.
        let mut p: i32 = -1;
        let mut prev_l: u32 = 0;
        let mut last_l: u32 = 0;
        let mut word: usize = 0;

        for i in 0..size {
            let l = self.codeword_len[i];
            last_l = l;
            if l != prev_l {
                if i != 0 {
                    last_codeword_plus_one[p as usize] = word << (w - prev_l);
                    block_info[p as usize].how_many_up_to_block = i as u32;
                }
                p += 1;
                block_info[p as usize].shift = w - l;
                word <<= l - prev_l;
                prev_l = l;
            }
            word += 1;
        }

        // Close the last block.
        last_codeword_plus_one[p as usize] = word << (w - prev_l);
        block_info[p as usize].how_many_up_to_block = size as u32;
        p += 1;

        let num_real_symbols = if has_escape {
            // Sentinel block. The escape codeword is stored as all-ones
            // at the max kept length, but the canonical assignment above
            // processes it as the next sequential value. Values between
            // the sequential count and all-ones are gaps that no real
            // block covers; the sentinel catches them so the decoder
            // never falls through.
            let last_p = p as usize;
            last_codeword_plus_one[last_p] = usize::MAX >> 1;
            block_info[last_p].shift = usize::BITS - 1;
            block_info[last_p].how_many_up_to_block = (size as u32).saturating_sub(1);
            (size as u32).saturating_sub(1)
        } else {
            size as u32
        };

        // Default heuristic for branchy vs branchless: > 3 distinct
        // codeword lengths ⇒ branchless, otherwise branchy. We subtract
        // the sentinel block (present only when has_escape) so the
        // threshold counts real codeword lengths only.
        //
        // The threshold is empirical: with one or two length classes the
        // branchy decoder is the obvious winner (perfect branch prediction);
        // with three classes it is still a wash; with four or more, we start
        // losing time to mispredictions on any non-trivial frequency skew.
        // Callers that know the codeword distribution shape can override the
        // choice with HuffmanDecoder::branchless.
        let branchless = decoding_table_length - has_escape as usize > 3;

        HuffmanDecoder {
            last_codeword_plus_one: last_codeword_plus_one.into_boxed_slice(),
            block_info: block_info.into_boxed_slice(),
            symbol: self.symbol,
            num_coded_symbols: num_real_symbols,
            max_codeword_len: last_l,
            escaped_symbols_len: self.escaped_symbols_len,
            branchless,
        }
    }
}

/// Canonical Huffman decoder built from a [`HuffmanCoder`].
///
/// The [`Decoder::decode`] implementation has two strategies, selected
/// at runtime by [`Self::is_branchless`]:
///
/// * **Branchy** (the textbook canonical decoder): walk the length
///   blocks, returning at the first whose upper bound exceeds `value`.
///   Fewer iterations on average but each iteration carries a
///   data-dependent branch. Wins when codeword frequencies are very
///   skewed (the first few blocks match almost always so the branch
///   predictor is right almost always).
///
/// * **Branchless**: count how many block upper bounds are `<= value`
///   and use the resulting index. Always touches every block, but
///   contains no data-dependent branch: the compiler lowers it to a
///   tight `cset/add` (AArch64) or `setcc/add` (x86) chain. Wins when
///   the codeword distribution is broad enough to defeat branch
///   prediction.
///
/// The dispatch itself reads a single `bool` field that is constant
/// for the lifetime of the decoder, so the surrounding `if` is
/// trivially predictable.
///
/// The default is chosen at construction time based on the number of
/// length blocks (`> 3` ⇒ branchless). Use [`Self::branchless`]
/// to override.
#[derive(Debug, Clone, MemSize, MemDbg)]
#[cfg_attr(
    feature = "epserde",
    derive(epserde::Epserde),
    epserde(checkable, no_bit_scan, no_utf8_scan),
    epserde(full_copy(W))
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HuffmanDecoder<W> {
    /// For each length block, one past the last canonical codeword in
    /// the block, left-aligned to `max_codeword_len` bits. The
    /// decoder finds the matching block by comparing `value` against
    /// these upper bounds. When the code has an escape, a final
    /// sentinel entry (`usize::MAX >> 1`) catches gap values between
    /// the last sequential canonical codeword and the all-ones escape.
    last_codeword_plus_one: Box<[usize]>,
    /// Per-block shift and cumulative symbol count, co-located for
    /// cache efficiency.
    block_info: Box<[BlockInfo]>,
    /// Symbols in canonical order: sorted by codeword length (shortest
    /// first), then by decreasing frequency within each length group.
    /// If the code has an escape, the last entry is a placeholder
    /// sentinel (not a real symbol).
    symbol: Box<[W]>,
    /// Number of non-escape symbols. An index greater than or equal to this
    /// value from the canonical decoder means the escape codeword was hit.
    num_coded_symbols: u32,
    /// The maximum codeword length in bits. This is the width of the read
    /// window expected by [`Decoder::decode`].
    max_codeword_len: u32,
    /// The length in bits of the literal field for escaped symbols, or
    /// zero if the code has no escape.
    escaped_symbols_len: u32,
    /// Whether [`Decoder::decode`] uses the branchless strategy.
    branchless: bool,
}

impl<W> HuffmanDecoder<W> {
    /// Returns the current branchy/branchless dispatch flag.
    pub const fn is_branchless(&self) -> bool {
        self.branchless
    }

    /// Sets the branchy/branchless dispatch flag.
    ///
    /// Returns `&mut self` for chaining.
    pub fn branchless(&mut self, branchless: bool) -> &mut Self {
        self.branchless = branchless;
        self
    }
}

impl<W: PrimitiveInteger> Decoder<W> for HuffmanDecoder<W> {
    #[inline(always)]
    fn decode(&self, value: usize) -> Option<W> {
        if self.branchless {
            self.decode_branchless(value)
        } else {
            self.decode_branchy(value)
        }
    }

    #[inline(always)]
    fn max_codeword_len(&self) -> u32 {
        self.max_codeword_len
    }

    #[inline(always)]
    fn escaped_symbols_len(&self) -> u32 {
        self.escaped_symbols_len
    }
}

impl<W: PrimitiveInteger> HuffmanDecoder<W> {
    /// Branchy decode: walks the length blocks until one matches.
    ///
    /// Wins for very skewed codeword distributions (the first one or
    /// two blocks catch almost every query).
    #[inline(always)]
    fn decode_branchy(&self, value: usize) -> Option<W> {
        let nrs = self.num_coded_symbols as usize;
        for curr in 0..self.last_codeword_plus_one.len() {
            // SAFETY: curr is bounded by the loop range.
            unsafe {
                let lcp1 = *self.last_codeword_plus_one.get_unchecked(curr);
                if value < lcp1 {
                    let bi = self.block_info.get_unchecked(curr);
                    let off = (value >> bi.shift).wrapping_sub(lcp1 >> bi.shift);
                    let idx = off.wrapping_add(bi.how_many_up_to_block as usize);
                    return if idx < nrs {
                        Some(*self.symbol.get_unchecked(idx))
                    } else {
                        None
                    };
                }
            }
        }
        // A width-conforming prefix not below any block bound is not assigned
        // to any symbol; this does not happen when decoding well-formed data.
        None
    }

    /// Branchless decode: counts blocks whose upper bound is `<=
    /// value` to derive the matching block index. No data-dependent
    /// branches inside the loop, at the cost of always touching every
    /// block.
    #[inline(always)]
    fn decode_branchless(&self, value: usize) -> Option<W> {
        let nrs = self.num_coded_symbols as usize;
        let n = self.last_codeword_plus_one.len();
        let mut idx: usize = 0;
        for curr in 0..n {
            // SAFETY: curr is bounded by the loop range.
            let lcp1 = unsafe { *self.last_codeword_plus_one.get_unchecked(curr) };
            idx += (lcp1 <= value) as usize;
        }
        debug_assert!(idx < n);
        unsafe {
            let lcp1 = *self.last_codeword_plus_one.get_unchecked(idx);
            let bi = self.block_info.get_unchecked(idx);
            let off = (value >> bi.shift).wrapping_sub(lcp1 >> bi.shift);
            let sym_idx = off.wrapping_add(bi.how_many_up_to_block as usize);
            if sym_idx < nrs {
                Some(*self.symbol.get_unchecked(sym_idx))
            } else {
                None
            }
        }
    }
}

fn entropy<W: PrimitiveInteger>(frequencies: &HashMap<W, usize>) -> f64 {
    // The Coder contract bounds only the positivity of frequencies, not
    // their sum, so accumulate in u128 like the weighted-length
    // accumulators: two usize::MAX frequencies would overflow u64.
    let total: u128 = frequencies.values().map(|&x| x as u128).sum();

    // Entropy of an empty set or a single category is 0
    if total <= 1 {
        return 0.0;
    }

    let total_f = total as f64;

    // Calculate the sum of (count * log2(count))
    let sum_clogc: f64 = frequencies
        .values()
        .filter(|&&c| c > 0)
        .map(|c| {
            let c_f = *c as f64;
            c_f * c_f.log2()
        })
        .sum();

    // H = log2(N) - (1/N * sum)
    total_f.log2() - (sum_clogc / total_f)
}

// ── Huffman code construction ──────────────────────────────────────

fn build_huffman_coder<W: PrimitiveInteger + Hash>(
    frequencies: &HashMap<W, usize>,
    max_decoding_table_len: usize,
    entropy_threshold: f64,
) -> HuffmanCoder<W> {
    let size = frequencies.len();
    if size == 0 {
        return HuffmanCoder {
            codeword: Box::new([]),
            codeword_len: Box::new([]),
            symbol: Box::new([]),
            symbol_to_rank: HashMap::new(),
            escaped_symbols_len: 0,
            escape_codeword_len: 0,
            entropy: 0.0,
        };
    }

    // Sort symbols by frequency (most frequent first).
    let mut symbol: Vec<W> = frequencies.keys().copied().collect();
    symbol.sort_unstable_by(|a, b| frequencies[b].cmp(&frequencies[a]).then(a.cmp(b)));

    // Moffat–Katajainen builds depths in place on a frequency array sorted
    // *ascending*. The array is reused to store parent-pointers, so it needs to
    // be u64-wide regardless of W.
    let mut a: Vec<u64> = vec![0; size];
    for i in 0..size {
        a[size - 1 - i] = frequencies[&symbol[i]] as u64;
    }

    // Weighted length totals are sum(depth * frequency); with frequencies up to
    // usize::MAX (the public Coder contract bounds only positivity, not the sum)
    // a u64 total overflows. u128 holds any realistic alphabet.
    let mut overall_length: u128 = 0;
    if size > 1 {
        // First pass, left to right: build sibling pointers.
        a[0] = a[0].wrapping_add(a[1]);
        let mut root: usize = 0;
        let mut leaf: usize = 2;
        for next in 1..size - 1 {
            // Select first item for a pairing.
            if leaf >= size || a[root] < a[leaf] {
                a[next] = a[root];
                a[root] = next as u64;
                root += 1;
            } else {
                a[next] = a[leaf];
                leaf += 1;
            }
            // Add on the second item.
            if leaf >= size || (root < next && a[root] < a[leaf]) {
                a[next] = a[next].wrapping_add(a[root]);
                a[root] = next as u64;
                root += 1;
            } else {
                a[next] = a[next].wrapping_add(a[leaf]);
                leaf += 1;
            }
        }

        // Second pass, right to left: internal node depths.
        // When size == 2 the tree has no internal nodes; skip.
        a[size - 2] = 0;
        for next in (0..size.saturating_sub(2)).rev() {
            a[next] = a[a[next] as usize] + 1;
        }

        // Third pass, right to left: leaf depths.
        let mut available: i64 = 1;
        let mut used: i64 = 0;
        let mut depth: u64 = 0;
        let mut root_i: i64 = (size as i64) - 2;
        let mut next_i: i64 = (size as i64) - 1;

        while available > 0 {
            while root_i >= 0 && a[root_i as usize] == depth {
                used += 1;
                root_i -= 1;
            }
            while available > used {
                let symbol_index = (size as i64 - next_i - 1) as usize;
                // usize -> u128 is lossless widening.
                overall_length += u128::from(depth) * frequencies[&symbol[symbol_index]] as u128;
                a[next_i as usize] = depth;
                next_i -= 1;
                available -= 1;
            }
            available = 2 * used;
            depth += 1;
            used = 0;
        }
    } else {
        a[0] = 1;
    }

    // Reverse depths into a per-rank length array. We allocate one
    // extra slot for the escape codeword.
    let mut length: Vec<u32> = vec![0; size + 1];
    for i in 0..size {
        length[size - 1 - i] = a[i] as u32;
    }

    // Truncate the table at the cutpoint where adding the next length
    // class would either exceed the table size cap or push us past the
    // cumulative-entropy threshold.
    let mut accumulated: u128 = 0;
    let mut current_length = length[0];
    let mut d = 1usize;
    let mut cutpoint = 0usize;
    while cutpoint < size {
        // Codewords are assembled in a usize buffer and the decoder reads a
        // full usize window, so a length beyond usize::BITS - 2 cannot be
        // represented. Truncate here and escape the remaining (deeper)
        // symbols instead of overflowing the shift in canonical assignment.
        if length[cutpoint] > usize::BITS - 2 {
            break;
        }
        if current_length != length[cutpoint] {
            d += 1;
            if d >= max_decoding_table_len {
                break;
            }
            // f64 ratio of two u128 weighted totals is an intended approximation.
            if overall_length != 0
                && (accumulated as f64) / (overall_length as f64) > entropy_threshold
            {
                break;
            }
            current_length = length[cutpoint];
        }
        // usize -> u128 is lossless widening (see overall_length).
        accumulated += u128::from(length[cutpoint]) * frequencies[&symbol[cutpoint]] as u128;
        cutpoint += 1;
    }

    let has_escape = cutpoint < size;

    // Assign canonical codewords for the kept symbols.
    let codeword_len = if has_escape { cutpoint + 1 } else { cutpoint };
    let mut codeword: Vec<usize> = vec![0; codeword_len];
    let mut value: usize = 0;
    let mut current_length = length[0];
    codeword[0] = 0; // Length stays 0 only when cutpoint == 0.

    for i in 1..cutpoint {
        if length[i] == current_length {
            value += 1;
        } else {
            value += 1;
            value <<= length[i] - current_length;
            current_length = length[i];
        }
        // Store the codeword in append-order: bit 0 is the MSB of the
        // canonical codeword.
        codeword[i] = value.reverse_bits() >> (usize::BITS - current_length);
    }

    if has_escape {
        // Escape codeword: all-ones in current_length bits.
        if current_length == 0 {
            codeword[cutpoint] = 0;
        } else {
            codeword[cutpoint] = usize::MAX >> (usize::BITS - current_length);
        }
        length[cutpoint] = current_length;
    }

    // Maximum literal width across the escaped symbols.
    let mut max_length_escaped: u32 = 0;
    for &s in &symbol[cutpoint..] {
        let bits = if s == W::default() {
            0
        } else {
            W::BITS - s.leading_zeros()
        };
        max_length_escaped = max_length_escaped.max(bits);
    }

    // Symbol → rank for the kept symbols.
    let mut symbol_to_rank: HashMap<W, usize> = HashMap::with_capacity(cutpoint);
    for (i, &s) in symbol.iter().take(cutpoint).enumerate() {
        symbol_to_rank.insert(s, i);
    }

    let mut symbol_kept: Vec<W> = Vec::with_capacity(codeword_len);
    symbol_kept.extend_from_slice(&symbol[..cutpoint]);
    if has_escape {
        symbol_kept.push(W::default());
    }

    let escape_codeword_len = if has_escape { length[cutpoint] } else { 0 };

    HuffmanCoder {
        codeword: codeword.into_boxed_slice(),
        codeword_len: length[..codeword_len].to_vec().into_boxed_slice(),
        symbol: symbol_kept.into_boxed_slice(),
        symbol_to_rank,
        escaped_symbols_len: max_length_escaped,
        escape_codeword_len,
        entropy: entropy(frequencies),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_no_escape_codeword_count() {
        let f: HashMap<u64, usize> = [(10, 5), (20, 3), (30, 1)].into_iter().collect();
        let coder: HuffmanCoder<u64> = HuffmanConf::new().build_coder(&f);
        assert_eq!(coder.codeword.len(), 3);
        assert_eq!(coder.codeword_len.len(), 3);
        assert_eq!(coder.symbol.len(), 3);
        assert_eq!(coder.escape_codeword_len, 0);
        assert_eq!(coder.escaped_symbols_len, 0);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn build_coder_handles_large_frequencies_without_overflow() {
        // sum(depth * frequency) can exceed u64 even when the total frequency
        // fits usize: depths [1, 2, 2] give overall_length == usize::MAX + 2 on a
        // 64-bit target. Building must not overflow (pre-fix: debug panic /
        // release wrap of the u64 weighted-length accumulators). unlimited()
        // disables the entropy cut so both overall_length and accumulated consume
        // all three terms; the total frequency stays usize::MAX so entropy()'s
        // u64 count sum is unaffected.
        let f: HashMap<u64, usize> = [(1u64, usize::MAX - 2), (2, 1), (3, 1)]
            .into_iter()
            .collect();
        let coder: HuffmanCoder<u64> = HuffmanConf::unlimited().build_coder(&f);
        assert!(!coder.codeword.is_empty());
    }
}
