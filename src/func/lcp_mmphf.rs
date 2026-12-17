/*
 * SPDX-FileCopyrightText: 2026 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#![allow(clippy::type_complexity)]

//! LCP-based monotone minimal perfect hash functions.
//!
//! Given *n* keys in sorted order, a monotone minimal perfect hash function
//! maps each key to its rank (0 to *n* − 1). Querying a key not in the
//! original set returns an arbitrary value (same contract as
//! [`VFunc::get`]).
//!
//! [`LcpMmphfInt`] works with any primitive integer type, whereas [`LcpMmphf`]
//! works with any byte-sequence key type (`K: AsRef<[u8]>`). Type aliases
//! [`LcpMmphfStr`] and [`LcpMmphfSliceU8`] are provided for convenience. For
//! the byte-sequence variant, keys must not contain zeros, as a virtual zero
//! byte is appended internally to ensure prefix-freeness. Alternatively,
//! they must be prefix-free, in which case they can contain zeros.
//!
//! These structures implement the [`TryIntoUnaligned`] trait, allowing them to
//! be converted into (usually faster) structures using unaligned access.
//!
//! # Implementation details
//!
//! The keys are divided into buckets. For each bucket, the longest common
//! bit-level prefix (LCP) shared by all consecutive pairs within the bucket is
//! computed. The rank of a key is then reconstructed as `bucket * bucket_size +
//! offset`, where the bucket is determined by the LCP (computed from its
//! length) and the offset is stored directly. The mapping from a key to the
//! length of the prefix of its bucket and its offset within the bucket is
//! stored in a [`VFunc`]. Another [`VFunc`] maps each LCP bit-prefix to its
//! bucket index. The use of ε-cost sharding in this context has been described
//! by Sebastiano Vigna in “[ε–Cost Sharding: Scaling Hypergraph–Based Data
//! Structures to Trillions of Keys]”, 2026.
//!
//! # References
//!
//! Djamal Belazzougui, Paolo Boldi, Rasmus Pagh, and Sebastiano Vigna.
//! [Monotone minimal perfect hashing: Searching a sorted table with O(1)
//! accesses]. In *Proceedings of the 20th Annual ACM-SIAM Symposium On
//! Discrete Mathematics (SODA)*, pages 785–794, New York, 2009. ACM Press.
//!
//! [Monotone minimal perfect hashing: Searching a sorted table with O(1) accesses]: https://dl.acm.org/doi/10.5555/1496770.1496856
//! [ε–Cost Sharding: Scaling Hypergraph–Based Data Structures to Trillions of Keys]: https://arxiv.org/abs/2503.18397

use crate::bits::BitFieldVec;
use crate::func::VFunc;
use crate::func::shard_edge::{FuseAug3Shards, ShardEdge};
use crate::traits::TryIntoUnaligned;
use crate::traits::Unaligned;
use crate::utils::*;
use mem_dbg::*;
use num_primitive::PrimitiveInteger;
use std::borrow::Borrow;
use value_traits::slices::SliceByValue;
use xxhash_rust::xxh3;

/// A bit-level prefix of an integer, used as key for the LCP-to-bucket
/// mapping.
///
/// This type is public only because it appears in the signatures of
/// [`LcpMmphfInt`] and [`Lcp2MmphfInt`](crate::func::Lcp2MmphfInt).
///
/// Stores the original integer value and a bit length. The [`ToSig`]
/// implementation hashes only the top `bit_len` bits (by masking out
/// the bottom bits) followed by the bit length, directly on the stack
/// with no allocation.
#[derive(Debug, Clone, Copy, MemSize, MemDbg)]
#[mem_size(flat)]
#[cfg_attr(
    feature = "epserde",
    derive(epserde::Epserde),
    epserde(checkable, no_bit_scan, no_utf8_scan)
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IntBitPrefix<K> {
    /// The original integer value.
    value: K,
    /// Number of significant leading bits.
    bit_len: usize,
}

impl<K: PrimitiveInteger> IntBitPrefix<K> {
    /// Creates a new integer bit prefix.
    #[inline]
    pub fn new(value: K, bit_len: usize) -> Self {
        debug_assert!(bit_len <= K::BITS as usize);
        Self { value, bit_len }
    }

    /// Returns the value with the bottom `K::BITS - bit_len` bits
    /// masked out. When `bit_len == 0` (shift by `K::BITS` would
    /// overflow), returns `K::MIN`; this is harmless because the hash
    /// includes `bit_len` for disambiguation.
    ///
    /// Uses `K::MIN | K::MAX` as the all-ones value so that the mask
    /// is correct for both signed types (where `K::MAX` lacks the MSB)
    /// and unsigned types (where `K::MIN | K::MAX == K::MAX`).
    ///
    /// The `match` on `checked_shl` should compile to a branchless
    /// conditional move.
    #[inline]
    fn masked_value(&self) -> K {
        let all_ones = K::MIN | K::MAX;
        match all_ones.checked_shl(K::BITS - self.bit_len as u32) {
            Some(m) => self.value & m,
            None => K::MIN, // bit_len == 0
        }
    }
}

/// Returns the bit length of a byte key including its virtual trailing NUL,
/// i.e. `(bytes.len() + 1) * 8`, with overflow checking.
///
/// On 32-bit targets an enormous single key could otherwise wrap the `usize`
/// multiplication and produce a bogus LCP length.
// Only the rayon-gated build modules of this file and lcp2_mmphf call this.
#[cfg(feature = "rayon")]
#[inline]
pub(crate) fn checked_full_key_bits(bytes: &[u8]) -> anyhow::Result<usize> {
    bytes
        .len()
        .checked_add(1)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(|| anyhow::anyhow!("byte-key bit length overflows usize"))
}

/// Packs significant bits and bit_len into a contiguous stack buffer
/// for one-shot xxh3 hashing. Returns the number of bytes written.
/// Buffer must be at least `size_of::<K>() + size_of::<usize>()` bytes.
#[inline]
pub(crate) fn pack_int_bit_prefix<K: PrimitiveInteger>(
    bp: &IntBitPrefix<K>,
    buf: &mut [u8],
) -> usize {
    let val: K::Bytes = bp.masked_value().to_ne_bytes();
    let val = val.borrow() as &[u8];
    let len = bp.bit_len.to_ne_bytes();
    let n = val.len() + len.len();
    buf[..val.len()].copy_from_slice(val);
    buf[val.len()..n].copy_from_slice(&len);
    n
}

impl<K: PrimitiveInteger, S: Sig> ToSig<S> for IntBitPrefix<K> {
    #[inline]
    fn to_sig(key: impl Borrow<Self>, seed: u64) -> S {
        let mut buf = [0u8; 24];
        let n = pack_int_bit_prefix(key.borrow(), &mut buf);
        S::from_bytes(&buf[..n], seed)
    }
}

#[cfg(feature = "rayon")]
mod build {
    use std::ops::{BitXor, BitXorAssign};

    use super::*;
    use crate::func::VBuilder;
    use anyhow::{Result, bail};
    use dsi_progress_logger::ProgressLog;
    use lender::*;
    use rdst::RadixKey;

    /// Returns the number of leading bits shared by two integers of the same
    /// type, compared MSB-first (big-endian bit order).
    #[inline(always)]
    fn lcp_bits<K: PrimitiveInteger>(a: K, b: K) -> usize {
        (a ^ b).leading_zeros() as usize
    }

    /// Computes the log2 of bucket size from *n*.
    fn log2_bucket_size(n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        let ln_n = (n as f64).ln();
        let theoretical = 1.0 + 1.11 * f64::ln(2.0) + ln_n - (1.0 + ln_n).ln();
        let theoretical = theoretical.ceil().max(1.0) as usize;
        theoretical.next_power_of_two().ilog2() as usize
    }

    /// Returns the base-2 logarithm of the bucket size and the number of
    /// buckets for `n` keys, logging them.
    pub(crate) fn bucket_layout(n: usize, pl: &mut impl ProgressLog) -> (usize, usize) {
        let log2_bs = log2_bucket_size(n);
        let bucket_size = 1usize << log2_bs;
        let num_buckets = n.div_ceil(bucket_size);
        pl.info(format_args!(
            "LCP bucket size: 2^{log2_bs} = {bucket_size} ({num_buckets} buckets for {n} keys)"
        ));
        (log2_bs, num_buckets)
    }

    /// Logs the number of bits per key of a structure with `n` keys.
    pub(crate) fn log_bits_per_key(pl: &mut impl ProgressLog, structure: &impl MemSize, n: usize) {
        let total_bits = structure.mem_size(SizeFlags::default()) * 8;
        let log2n = (n as f64).log2();
        pl.info(format_args!(
            "Bits/key: {:.3} ({:+.3}% with respect to log₂n ≈ {:.3})",
            total_bits as f64 / n as f64,
            100.0 * (total_bits as f64 / n as f64 / log2n - 1.0),
            log2n
        ));
    }

    /// Logs the completion of a construction of `n` keys started at `start`.
    fn log_completion(pl: &mut impl ProgressLog, start: std::time::Instant, n: usize) {
        let elapsed = start.elapsed();
        pl.info(format_args!(
            "Construction completed in {:.3} seconds ({} keys, {:.3} ns/key)",
            elapsed.as_secs_f64(),
            n,
            elapsed.as_nanos() as f64 / n as f64
        ));
    }

    /// Packs the LCP bit length of the bucket of a key with the offset of the
    /// key in the bucket.
    fn pack(lcp_bit_len: usize, log2_bs: usize, offset: usize) -> usize {
        // A checked multiplication: a very long common prefix could make the
        // shift wrap, in particular on 32-bit targets, silently corrupting
        // the packed value.
        lcp_bit_len
            .checked_mul(1 << log2_bs)
            .expect("LCP bit length overflows usize when packed with the offset")
            | offset
    }

    /// Stores an LCP bit length in a bucket array.
    fn store_lcp<L: TryFrom<usize>>(lcp_bit_lens: &mut Vec<L>, lcp: usize) -> Result<usize> {
        lcp_bit_lens.push(
            L::try_from(lcp)
                .map_err(|_| anyhow::anyhow!("LCP length of {lcp} bits exceeds the maximum"))?,
        );
        Ok(lcp)
    }

    /// Computes incrementally the bit-level LCP of each bucket of a strictly
    /// increasing sequence of integer keys.
    ///
    /// The LCP of a bucket is the minimum number of leading bits shared by
    /// consecutive keys of the bucket; the LCP bit lengths are stored as
    /// values of type `L`.
    pub(crate) struct IntLcpScan<K, L = usize> {
        bucket_mask: usize,
        num_keys: usize,
        prev_key: Option<K>,
        curr_lcp_bits: usize,
        /// The first key of each bucket.
        pub(crate) bucket_first_keys: Vec<K>,
        /// The LCP bit length of each closed bucket.
        pub(crate) lcp_bit_lens: Vec<L>,
    }

    impl<K: PrimitiveInteger + std::fmt::Debug, L: TryFrom<usize>> IntLcpScan<K, L> {
        pub(crate) fn new(log2_bs: usize, num_buckets: usize) -> Self {
            Self {
                bucket_mask: (1 << log2_bs) - 1,
                num_keys: 0,
                prev_key: None,
                curr_lcp_bits: 0,
                bucket_first_keys: Vec::with_capacity(num_buckets),
                lcp_bit_lens: Vec::with_capacity(num_buckets),
            }
        }

        /// Returns the number of keys scanned so far.
        pub(crate) fn num_keys(&self) -> usize {
            self.num_keys
        }

        /// Scans the next key; if the key starts a new bucket, closes the
        /// previous one and returns its LCP bit length.
        pub(crate) fn push(&mut self, key: K) -> Result<Option<usize>> {
            let i = self.num_keys;
            let mut closed = None;
            if let Some(prev) = self.prev_key {
                if key <= prev {
                    bail!(
                        "Keys are not in strictly increasing order at \
                         position {i}: {prev:?} >= {key:?}"
                    );
                }
            }

            if i & self.bucket_mask == 0 {
                // First key of a new bucket.
                if i > 0 {
                    closed = Some(store_lcp(&mut self.lcp_bit_lens, self.curr_lcp_bits)?);
                }
                self.bucket_first_keys.push(key);
                // Initialize to full bit width (integers have fixed
                // width, so no prefix-freeness issue).
                self.curr_lcp_bits = K::BITS as usize;
            } else {
                // Subsequent key: minimize LCP.
                self.curr_lcp_bits = self
                    .curr_lcp_bits
                    .min(lcp_bits(key, self.prev_key.unwrap()));
            }

            self.prev_key = Some(key);
            self.num_keys += 1;
            Ok(closed)
        }

        /// Closes the last bucket and returns its LCP bit length.
        ///
        /// At least one key must have been scanned.
        pub(crate) fn finish(&mut self) -> Result<usize> {
            store_lcp(&mut self.lcp_bit_lens, self.curr_lcp_bits)
        }
    }

    /// Computes incrementally the bit-level LCP of each bucket of a strictly
    /// increasing (in lexicographical order) sequence of byte-sequence keys.
    ///
    /// The LCP of a bucket is the minimum number of leading bits shared by
    /// consecutive keys of the bucket, after appending a virtual NUL to each
    /// key; the LCP bit lengths are stored as values of type `L`.
    pub(crate) struct BytesLcpScan<L = usize> {
        bucket_mask: usize,
        num_keys: usize,
        prev_key: Vec<u8>,
        curr_lcp_bits: usize,
        curr_start: usize,
        /// First key of each bucket (plus virtual NUL), truncated to the
        /// bytes covered by the bucket's LCP once the bucket is closed, and
        /// packed in a single arena.
        pub(crate) first_keys_arena: Vec<u8>,
        pub(crate) first_keys_bounds: Vec<usize>,
        /// The LCP bit length of each closed bucket.
        pub(crate) lcp_bit_lens: Vec<L>,
    }

    impl<L: TryFrom<usize>> BytesLcpScan<L> {
        pub(crate) fn new(log2_bs: usize, num_buckets: usize) -> Self {
            let mut first_keys_bounds = Vec::with_capacity(num_buckets + 1);
            first_keys_bounds.push(0);
            Self {
                bucket_mask: (1 << log2_bs) - 1,
                num_keys: 0,
                prev_key: Vec::new(),
                curr_lcp_bits: 0,
                curr_start: 0,
                first_keys_arena: Vec::new(),
                first_keys_bounds,
                lcp_bit_lens: Vec::with_capacity(num_buckets),
            }
        }

        /// Returns the number of keys scanned so far.
        pub(crate) fn num_keys(&self) -> usize {
            self.num_keys
        }

        /// Scans the next key; if the key starts a new bucket, closes the
        /// previous one and returns its LCP bit length.
        pub(crate) fn push(&mut self, key: &[u8]) -> Result<Option<usize>> {
            let i = self.num_keys;
            let mut closed = None;
            if i > 0 && key <= self.prev_key.as_slice() {
                bail!(
                    "Keys are not in strictly increasing lexicographic \
                     order at position {i}"
                );
            }

            // Validate the key length up front so both this bucket-start
            // computation and lcp_bits_nul's internal len * 8 cannot
            // overflow on 32-bit targets.
            let full_key_bits = checked_full_key_bits(key)?;

            if i & self.bucket_mask == 0 {
                // First key of a new bucket.
                if i > 0 {
                    let lcp = store_lcp(&mut self.lcp_bit_lens, self.curr_lcp_bits)?;
                    self.first_keys_arena.truncate(self.curr_start + lcp.div_ceil(8));
                    self.first_keys_bounds.push(self.first_keys_arena.len());
                    closed = Some(lcp);
                }
                self.curr_start = self.first_keys_arena.len();
                self.first_keys_arena.extend_from_slice(key);
                self.first_keys_arena.push(0x00);
                // Initialize to full key bit-length (including virtual NUL).
                self.curr_lcp_bits = full_key_bits;
            } else {
                // Subsequent key: minimize LCP.
                self.curr_lcp_bits = self
                    .curr_lcp_bits
                    .min(lcp_bits_nul::<true>(key, &self.prev_key));
            }

            self.prev_key.clear();
            self.prev_key.extend_from_slice(key);
            self.num_keys += 1;
            Ok(closed)
        }

        /// Closes the last bucket and returns its LCP bit length.
        ///
        /// At least one key must have been scanned.
        pub(crate) fn finish(&mut self) -> Result<usize> {
            let lcp = store_lcp(&mut self.lcp_bit_lens, self.curr_lcp_bits)?;
            self.first_keys_arena.truncate(self.curr_start + lcp.div_ceil(8));
            self.first_keys_bounds.push(self.first_keys_arena.len());
            // Vec growth is geometric, so the arena can hold slack capacity;
            // release the slack before the large VFunc builds.
            self.first_keys_arena.shrink_to_fit();
            Ok(lcp)
        }
    }

    /// Builds the function mapping the LCP of each bucket of integer keys to
    /// the index of the bucket.
    pub(crate) fn build_int_lcp_to_bucket<
        K: PrimitiveInteger,
        L: PrimitiveInteger,
        S1: Sig + Send + Sync,
        E1: ShardEdge<S1, 3> + MemSize + FlatType,
    >(
        bucket_first_keys: &[K],
        lcp_bit_lens: &[L],
        builder: VBuilder<BitFieldVec<Box<[usize]>>, S1, E1>,
        pl: &mut (impl ProgressLog + Clone + Send + Sync),
    ) -> Result<VFunc<IntBitPrefix<K>, BitFieldVec<Box<[usize]>>, S1, E1>>
    where
        IntBitPrefix<K>: ToSig<S1>,
        SigVal<S1, usize>: RadixKey,
        SigVal<E1::LocalSig, usize>: BitXor + BitXorAssign,
    {
        let num_buckets = lcp_bit_lens.len();
        pl.push_log_target(" ▸ lcp_to_bucket");
        pl.info(format_args!("Building LCP → bucket function..."));
        // Sequential: num_buckets is small and we avoid materializing the key set
        let lcp_to_bucket =
            <VFunc<IntBitPrefix<K>, BitFieldVec<Box<[usize]>>, S1, E1>>::try_new_with_builder(
                FromCloneableIntoIterator::new((0..num_buckets).map(|b| {
                    // XOR with K::MIN maps signed numeric order to
                    // bit-lexicographic order
                    IntBitPrefix::new(bucket_first_keys[b] ^ K::MIN, lcp_bit_lens[b].as_to())
                })),
                FromCloneableIntoIterator::new(0..num_buckets),
                builder.expected_num_keys(num_buckets),
                pl,
            );
        // Pop before propagating errors, or the caller's logger would keep
        // the target
        pl.pop_log_target();
        lcp_to_bucket
    }

    /// Builds the function mapping the LCP of each bucket of byte-sequence
    /// keys to the index of the bucket.
    ///
    /// The LCP of a bucket is a [`BitPrefix`] of the first key of the bucket
    /// extended with a virtual NUL.
    pub(crate) fn build_bytes_lcp_to_bucket<
        L: PrimitiveInteger,
        S1: Sig + Send + Sync,
        E1: ShardEdge<S1, 3> + MemSize + FlatType,
    >(
        first_keys_arena: &[u8],
        first_keys_bounds: &[usize],
        lcp_bit_lens: &[L],
        builder: VBuilder<BitFieldVec<Box<[usize]>>, S1, E1>,
        pl: &mut (impl ProgressLog + Clone + Send + Sync),
    ) -> Result<VFunc<BitPrefix, BitFieldVec<Box<[usize]>>, S1, E1>>
    where
        BitPrefix: ToSig<S1>,
        SigVal<S1, usize>: RadixKey,
        SigVal<E1::LocalSig, usize>: BitXor + BitXorAssign,
    {
        let num_buckets = lcp_bit_lens.len();
        pl.push_log_target(" ▸ lcp_to_bucket");
        pl.info(format_args!("Building LCP → bucket function..."));

        // Sequential: num_buckets is small and we avoid materializing the key set
        let lcp_to_bucket =
            <VFunc<BitPrefix, BitFieldVec<Box<[usize]>>, S1, E1>>::try_new_with_builder(
                FromCloneableIntoIterator::new((0..num_buckets).map(|b| {
                    BitPrefix::new(
                        &first_keys_arena[first_keys_bounds[b]..first_keys_bounds[b + 1]],
                        lcp_bit_lens[b].as_to(),
                    )
                })),
                FromCloneableIntoIterator::new(0..num_buckets),
                builder.expected_num_keys(num_buckets),
                pl,
            );
        // Pop before propagating errors, or the caller's logger would keep
        // the target
        pl.pop_log_target();
        lcp_to_bucket
    }

    impl<
        K: PrimitiveInteger + ToSig<S0> + std::fmt::Debug + Send + Sync + Copy + Ord,
        S0: Sig + Send + Sync,
        E0: ShardEdge<S0, 3> + MemSize + FlatType,
        S1: Sig + Send + Sync,
        E1: ShardEdge<S1, 3> + MemSize + FlatType,
    > LcpMmphfInt<K, BitFieldVec<Box<[usize]>>, S0, E0, S1, E1>
    where
        IntBitPrefix<K>: ToSig<S1>,
        SigVal<S0, usize>: RadixKey,
        SigVal<E0::LocalSig, usize>: BitXor + BitXorAssign,
        SigVal<S1, usize>: RadixKey,
        SigVal<E1::LocalSig, usize>: BitXor + BitXorAssign,
    {
        /// Creates a new LCP-based monotone minimal perfect hash function
        /// for integers using default [`VBuilder`] settings.
        ///
        /// This is a convenience wrapper around [`try_new_with_builder`].
        /// Use that method if you need to configure construction parameters
        /// such as offline mode, thread count, or sharding overhead.
        ///
        /// The keys must be provided in strictly increasing order.
        ///
        /// Keys must be provided as a [`FallibleRewindableLender`]. The [`lenders`]
        /// module provides easy ways to build such lenders. The argument `n`
        /// must be the number of keys returned by the lender: a mismatch
        /// causes an error.
        ///
        /// If keys are available as a slice, [`try_par_new`] parallelizes
        /// the hash computation for faster construction.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::LcpMmphfInt;
        /// # use sux::traits::TryIntoUnaligned;
        /// # use dsi_progress_logger::no_logs;
        /// # use sux::utils::FromSlice;
        /// let keys: Vec<u64> = vec![10, 20, 30, 40, 50];
        /// let func =
        ///     LcpMmphfInt::<u64>::try_new(FromSlice::new(&keys), keys.len(), no_logs![])?.try_into_unaligned()?;
        ///
        /// for (i, &key) in keys.iter().enumerate() {
        ///     assert_eq!(func.get(key), i);
        /// }
        /// # Ok(())
        /// # }
        /// # #[cfg(not(feature = "rayon"))]
        /// # fn main() {}
        /// ```
        ///
        /// [`try_new_with_builder`]: Self::try_new_with_builder
        /// [`try_par_new`]: Self::try_par_new
        pub fn try_new(
            keys: impl FallibleRewindableLender<
                RewindError: std::error::Error + Send + Sync + 'static,
                Error: std::error::Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend K>,
            n: usize,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self> {
            Self::try_new_with_builder(keys, n, VBuilder::default(), pl)
        }

        /// Creates a new LCP-based monotone minimal perfect hash function
        /// for integers using the given [`VBuilder`] configuration.
        ///
        /// The builder controls construction parameters such as [offline
        /// mode], [thread count], [sharding overhead], and [PRNG seed].
        ///
        /// The keys must be provided in strictly increasing order.
        ///
        /// Keys must be provided as a [`FallibleRewindableLender`]. The [`lenders`]
        /// module provides easy ways to build such lenders. The argument `n`
        /// must be the number of keys returned by the lender: a mismatch
        /// causes an error.
        ///
        /// See also [`try_par_new_with_builder`] for parallel hash
        /// computation from slices.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::{LcpMmphfInt, VBuilder};
        /// # use sux::traits::TryIntoUnaligned;
        /// # use dsi_progress_logger::no_logs;
        /// # use sux::utils::FromSlice;
        /// let keys: Vec<u64> = vec![10, 20, 30, 40, 50];
        /// let func = LcpMmphfInt::<u64>::try_new_with_builder(
        ///     FromSlice::new(&keys),
        ///     keys.len(),
        ///     VBuilder::default().offline(true),
        ///     no_logs![],
        /// )?.try_into_unaligned()?;
        ///
        /// for (i, &key) in keys.iter().enumerate() {
        ///     assert_eq!(func.get(key), i);
        /// }
        /// # Ok(())
        /// # }
        /// # #[cfg(not(feature = "rayon"))]
        /// # fn main() {}
        /// ```
        ///
        /// [offline mode]: VBuilder::offline
        /// [thread count]: VBuilder::max_num_threads
        /// [sharding overhead]: VBuilder::eps
        /// [PRNG seed]: VBuilder::seed
        /// [`try_par_new_with_builder`]: Self::try_par_new_with_builder
        pub fn try_new_with_builder(
            keys: impl FallibleRewindableLender<
                RewindError: std::error::Error + Send + Sync + 'static,
                Error: std::error::Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend K>,
            n: usize,
            builder: VBuilder<BitFieldVec<Box<[usize]>>, S0, E0>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self> {
            Self::try_new_inner(keys, n, builder, pl).map(|(mmphf, _)| mmphf)
        }

        /// Internal constructor accepting a [`VBuilder`] and returning
        /// the keys lender (for rewinding).
        pub(crate) fn try_new_inner<
            L: FallibleRewindableLender<
                    RewindError: std::error::Error + Send + Sync + 'static,
                    Error: std::error::Error + Send + Sync + 'static,
                > + for<'lend> FallibleLending<'lend, Lend = &'lend K>,
        >(
            mut keys: L,
            n: usize,
            builder: VBuilder<BitFieldVec<Box<[usize]>>, S0, E0>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<(Self, L)> {
            let total_start = std::time::Instant::now();
            if n == 0 {
                anyhow::ensure!(keys.next()?.is_none(), "Expected 0 keys but got at least 1");
                return Ok((Self::empty(), keys));
            }

            let (log2_bs, num_buckets) = bucket_layout(n, pl);
            let lcp_to_bucket_builder = VBuilder::default().set_from(&builder);

            // -- First pass: compute bit-level LCPs --

            let mut scan = IntLcpScan::new(log2_bs, num_buckets);
            while let Some(&key) = keys.next()? {
                scan.push(key)?;
            }
            anyhow::ensure!(
                scan.num_keys() == n,
                "Expected {n} keys but got {}",
                scan.num_keys()
            );
            scan.finish()?;

            // -- Build lcp_len_offset VFunc --

            let keys = keys.rewind()?;
            pl.push_log_target(" ▸ lcp_len_offset");
            pl.info(format_args!("Building key → lcp_len | offset function..."));
            let lcp_bit_lens = &scan.lcp_bit_lens;
            let bucket_mask = (1 << log2_bs) - 1;
            let result = builder.expected_num_keys(n).try_build_func::<K, K, _, _>(
                keys,
                FromCloneableIntoIterator::new(
                    (0..n).map(|i| pack(lcp_bit_lens[i >> log2_bs], log2_bs, i & bucket_mask)),
                ),
                BitFieldVec::new_padded,
                pl,
            );
            // Pop before propagating errors, or the caller's logger would
            // keep the target
            pl.pop_log_target();
            let (lcp_len_offset, keys) = result?;

            let lcp_to_bucket = build_int_lcp_to_bucket(
                &scan.bucket_first_keys,
                &scan.lcp_bit_lens,
                lcp_to_bucket_builder,
                pl,
            )?;

            Ok((
                Self::assemble(n, log2_bs, lcp_len_offset, lcp_to_bucket, total_start, pl),
                keys,
            ))
        }

        /// Returns a function with no keys.
        fn empty() -> Self {
            Self {
                n: 0,
                log2_bucket_size: 0,
                lcp_len_offset: VFunc::empty(),
                lcp_to_bucket: VFunc::empty(),
            }
        }

        /// Assembles a function from its components, logging statistics.
        fn assemble(
            n: usize,
            log2_bs: usize,
            lcp_len_offset: VFunc<K, BitFieldVec<Box<[usize]>>, S0, E0>,
            lcp_to_bucket: VFunc<IntBitPrefix<K>, BitFieldVec<Box<[usize]>>, S1, E1>,
            start: std::time::Instant,
            pl: &mut impl ProgressLog,
        ) -> Self {
            let result = Self {
                n,
                log2_bucket_size: log2_bs,
                lcp_len_offset,
                lcp_to_bucket,
            };
            log_bits_per_key(pl, &result, n);
            log_completion(pl, start, n);
            result
        }

        /// Creates a new LCP-based monotone minimal perfect hash function
        /// for integers from a slice, using parallel hash computation and
        /// default [`VBuilder`] settings.
        ///
        /// This is the parallel counterpart of [`try_new`]. It is a
        /// convenience wrapper around [`try_par_new_with_builder`] with
        /// `VBuilder::default()`.
        ///
        /// The keys must be provided in strictly increasing order.
        ///
        /// If keys are produced sequentially (e.g., from a file), use
        /// [`try_new`] instead.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::LcpMmphfInt;
        /// # use sux::traits::TryIntoUnaligned;
        /// # use dsi_progress_logger::no_logs;
        /// let keys: Vec<u64> = vec![10, 20, 30, 40, 50];
        /// let func =
        ///     LcpMmphfInt::<u64>::try_par_new(&keys, no_logs![])?.try_into_unaligned()?;
        ///
        /// for (i, &key) in keys.iter().enumerate() {
        ///     assert_eq!(func.get(key), i);
        /// }
        /// # Ok(())
        /// # }
        /// # #[cfg(not(feature = "rayon"))]
        /// # fn main() {}
        /// ```
        ///
        /// [`try_new`]: Self::try_new
        /// [`try_par_new_with_builder`]: Self::try_par_new_with_builder
        pub fn try_par_new(
            keys: &[K],
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self> {
            Self::try_par_new_with_builder(keys, VBuilder::default(), pl)
        }

        /// Creates a new LCP-based monotone minimal perfect hash function
        /// for integers from a slice, using parallel hash computation and
        /// the given [`VBuilder`] configuration.
        ///
        /// This is the parallel counterpart of [`try_new_with_builder`].
        ///
        /// The keys must be provided in strictly increasing order.
        ///
        /// If keys are produced sequentially (e.g., from a file), use
        /// [`try_new_with_builder`] instead.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::{LcpMmphfInt, VBuilder};
        /// # use sux::traits::TryIntoUnaligned;
        /// # use dsi_progress_logger::no_logs;
        /// let keys: Vec<u64> = vec![10, 20, 30, 40, 50];
        /// let func = LcpMmphfInt::<u64>::try_par_new_with_builder(
        ///     &keys,
        ///     VBuilder::default(),
        ///     no_logs![],
        /// )?.try_into_unaligned()?;
        ///
        /// for (i, &key) in keys.iter().enumerate() {
        ///     assert_eq!(func.get(key), i);
        /// }
        /// # Ok(())
        /// # }
        /// # #[cfg(not(feature = "rayon"))]
        /// # fn main() {}
        /// ```
        ///
        /// [`try_new_with_builder`]: Self::try_new_with_builder
        pub fn try_par_new_with_builder(
            keys: &[K],
            builder: VBuilder<BitFieldVec<Box<[usize]>>, S0, E0>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self> {
            let total_start = std::time::Instant::now();
            let n = keys.len();
            if n == 0 {
                return Ok(Self::empty());
            }

            let (log2_bs, num_buckets) = bucket_layout(n, pl);
            let lcp_to_bucket_builder = VBuilder::default().set_from(&builder);

            // -- Sequential pass: compute bit-level LCPs --

            let mut scan = IntLcpScan::new(log2_bs, num_buckets);
            for &key in keys {
                scan.push(key)?;
            }
            scan.finish()?;

            // -- Build lcp_len_offset VFunc (parallel) --

            pl.push_log_target(" ▸ lcp_len_offset");
            pl.info(format_args!("Building key → lcp_len | offset function..."));
            let lcp_bit_lens = &scan.lcp_bit_lens;
            let bucket_mask = (1 << log2_bs) - 1;
            let result = builder.try_par_build_func(
                keys,
                &|i| pack(lcp_bit_lens[i >> log2_bs], log2_bs, i & bucket_mask),
                BitFieldVec::new_padded,
                pl,
            );
            // Pop before propagating errors, or the caller's logger would
            // keep the target
            pl.pop_log_target();
            let lcp_len_offset = result?;

            let lcp_to_bucket = build_int_lcp_to_bucket(
                &scan.bucket_first_keys,
                &scan.lcp_bit_lens,
                lcp_to_bucket_builder,
                pl,
            )?;

            Ok(Self::assemble(
                n,
                log2_bs,
                lcp_len_offset,
                lcp_to_bucket,
                total_start,
                pl,
            ))
        }
    }

    use crate::utils::lcp_len;

    /// Returns the number of leading bits that are identical in two byte
    /// slices, after conceptually appending a NUL byte to each. Since keys
    /// must not contain NUL, two distinct prefix-related strings are
    /// guaranteed to diverge at the NUL position.
    ///
    /// The implementation first compares the string bytes (using the
    /// vectorized [`lcp_len`]). If one string is a prefix of the other, the
    /// virtual NUL (0x00) XOR the next byte of the longer string yields that
    /// byte itself, and `leading_zeros` gives the additional shared bits.
    ///
    /// If `DISTINCT` is `true`, the two strings are assumed to be distinct
    /// and the identical-string case is skipped (calling with identical
    /// strings panics: a debug assertion in debug builds, a bounds-check
    /// panic in release builds). If `DISTINCT` is `false`, identical
    /// strings return `len * 8 + 8` (all bits match, including the
    /// virtual NUL).
    fn lcp_bits_nul<const DISTINCT: bool>(a: &[u8], b: &[u8]) -> usize {
        let min_len = a.len().min(b.len());
        let pos = lcp_len(&a[..min_len], &b[..min_len]);

        if pos < min_len {
            // Mismatch within the common part: fast path.
            return pos * 8 + (a[pos] ^ b[pos]).leading_zeros() as usize;
        }

        if !DISTINCT && a.len() == b.len() {
            // Identical keys (including virtual NUL). The virtual NUL is
            // 0x00 for both, so all bits match.
            return min_len * 8 + 8;
        }

        // One string is a proper prefix of the other. The virtual NUL
        // after the shorter string diverges from the next byte of the
        // longer string (which is guaranteed non-NUL).
        let longer = if a.len() > b.len() { a } else { b };
        debug_assert!(longer.len() > min_len);
        min_len * 8 + longer[min_len].leading_zeros() as usize
    }

    impl<
        K: ?Sized + AsRef<[u8]> + ToSig<S0> + std::fmt::Debug,
        S0: Sig + Send + Sync,
        E0: ShardEdge<S0, 3> + MemSize + FlatType,
        S1: Sig + Send + Sync,
        E1: ShardEdge<S1, 3> + MemSize + FlatType,
    > LcpMmphf<K, BitFieldVec<Box<[usize]>>, S0, E0, S1, E1>
    where
        BitPrefix: ToSig<S1>,
        SigVal<S0, usize>: RadixKey,
        SigVal<E0::LocalSig, usize>: BitXor + BitXorAssign,
        SigVal<S1, usize>: RadixKey,
        SigVal<E1::LocalSig, usize>: BitXor + BitXorAssign,
    {
        /// Creates a new LCP-based monotone minimal perfect hash function for
        /// byte-sequence keys using default [`VBuilder`] settings.
        ///
        /// This is a convenience wrapper around [`try_new_with_builder`].
        /// Use that method if you need to configure construction parameters
        /// such as offline mode, thread count, or sharding overhead.
        ///
        /// The keys must be in strictly increasing lexicographic order.
        /// The lender may yield references to any type `B` that borrows
        /// as `K` (e.g., `&String` for `K = str`, `&Vec<u8>` for
        /// `K = [u8]`).
        ///
        /// Keys must be provided as a [`FallibleRewindableLender`]. The [`lenders`]
        /// module provides easy ways to build such lenders. The argument `n`
        /// must be the number of keys returned by the lender: a mismatch
        /// causes an error.
        ///
        /// If keys are available as a slice, [`try_par_new`] parallelizes
        /// the hash computation for faster construction.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::LcpMmphfStr;
        /// # use sux::traits::TryIntoUnaligned;
        /// # use dsi_progress_logger::no_logs;
        /// # use sux::utils::FromSlice;
        /// let keys = vec!["a", "b", "c", "d", "e"];
        /// let func =
        ///     <LcpMmphfStr>::try_new(FromSlice::new(&keys), keys.len(), no_logs![])?.try_into_unaligned()?;
        ///
        /// for (i, &key) in keys.iter().enumerate() {
        ///     assert_eq!(func.get(key), i);
        /// }
        /// # Ok(())
        /// # }
        /// # #[cfg(not(feature = "rayon"))]
        /// # fn main() {}
        /// ```
        ///
        /// [`try_new_with_builder`]: Self::try_new_with_builder
        /// [`try_par_new`]: Self::try_par_new
        pub fn try_new<B: ?Sized + AsRef<[u8]> + Borrow<K>>(
            keys: impl FallibleRewindableLender<
                RewindError: std::error::Error + Send + Sync + 'static,
                Error: std::error::Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
            n: usize,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self> {
            Self::try_new_with_builder(keys, n, VBuilder::default(), pl)
        }

        /// Creates a new LCP-based monotone minimal perfect hash function for
        /// byte-sequence keys using the given [`VBuilder`] configuration.
        ///
        /// The builder controls construction parameters such as [offline
        /// mode], [thread count], [sharding overhead], and [PRNG seed].
        ///
        /// The keys must be in strictly increasing lexicographic order.
        ///
        /// Keys must be provided as a [`FallibleRewindableLender`]. The [`lenders`]
        /// module provides easy ways to build such lenders. The argument `n`
        /// must be the number of keys returned by the lender: a mismatch
        /// causes an error.
        ///
        /// See also [`try_par_new_with_builder`] for parallel hash
        /// computation from slices.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::{LcpMmphfStr, VBuilder};
        /// # use sux::traits::TryIntoUnaligned;
        /// # use dsi_progress_logger::no_logs;
        /// # use sux::utils::FromSlice;
        /// let keys = vec!["a", "b", "c", "d", "e"];
        /// let func = <LcpMmphfStr>::try_new_with_builder(
        ///     FromSlice::new(&keys),
        ///     keys.len(),
        ///     VBuilder::default().offline(true),
        ///     no_logs![],
        /// )?.try_into_unaligned()?;
        ///
        /// for (i, &key) in keys.iter().enumerate() {
        ///     assert_eq!(func.get(key), i);
        /// }
        /// # Ok(())
        /// # }
        /// # #[cfg(not(feature = "rayon"))]
        /// # fn main() {}
        /// ```
        ///
        /// [offline mode]: VBuilder::offline
        /// [thread count]: VBuilder::max_num_threads
        /// [sharding overhead]: VBuilder::eps
        /// [PRNG seed]: VBuilder::seed
        /// [`try_par_new_with_builder`]: Self::try_par_new_with_builder
        pub fn try_new_with_builder<B: ?Sized + AsRef<[u8]> + Borrow<K>>(
            keys: impl FallibleRewindableLender<
                RewindError: std::error::Error + Send + Sync + 'static,
                Error: std::error::Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
            n: usize,
            builder: VBuilder<BitFieldVec<Box<[usize]>>, S0, E0>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self> {
            Self::try_new_inner(keys, n, builder, pl).map(|(mmphf, _)| mmphf)
        }

        /// Internal constructor accepting a [`VBuilder`] and returning
        /// the keys lender (for rewinding).
        pub(crate) fn try_new_inner<
            B: ?Sized + AsRef<[u8]> + Borrow<K>,
            L: FallibleRewindableLender<
                    RewindError: std::error::Error + Send + Sync + 'static,
                    Error: std::error::Error + Send + Sync + 'static,
                > + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
        >(
            mut keys: L,
            n: usize,
            builder: VBuilder<BitFieldVec<Box<[usize]>>, S0, E0>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<(Self, L)> {
            let total_start = std::time::Instant::now();
            if n == 0 {
                anyhow::ensure!(keys.next()?.is_none(), "Expected 0 keys but got at least 1");
                return Ok((Self::empty(), keys));
            }

            let (log2_bs, num_buckets) = bucket_layout(n, pl);
            let lcp_to_bucket_builder = VBuilder::default().set_from(&builder);

            // -- First pass: compute bit-level LCPs --

            let mut scan = BytesLcpScan::new(log2_bs, num_buckets);
            while let Some(key) = keys.next()? {
                scan.push(key.as_ref())?;
            }
            anyhow::ensure!(
                scan.num_keys() == n,
                "Expected {n} keys but got {}",
                scan.num_keys()
            );
            scan.finish()?;

            // -- Build lcp_len_offset VFunc --

            let keys = keys.rewind()?;
            pl.push_log_target(" ▸ lcp_len_offset");
            pl.info(format_args!("Building key → lcp_len | offset function..."));
            let lcp_bit_lens = &scan.lcp_bit_lens;
            let bucket_mask = (1 << log2_bs) - 1;
            let result = builder.expected_num_keys(n).try_build_func::<K, B, _, _>(
                keys,
                FromCloneableIntoIterator::new(
                    (0..n).map(|i| pack(lcp_bit_lens[i >> log2_bs], log2_bs, i & bucket_mask)),
                ),
                BitFieldVec::new_padded,
                pl,
            );
            // Pop before propagating errors, or the caller's logger would
            // keep the target
            pl.pop_log_target();
            let (lcp_len_offset, keys) = result?;

            let lcp_to_bucket = build_bytes_lcp_to_bucket(
                &scan.first_keys_arena,
                &scan.first_keys_bounds,
                &scan.lcp_bit_lens,
                lcp_to_bucket_builder,
                pl,
            )?;

            Ok((
                Self::assemble(n, log2_bs, lcp_len_offset, lcp_to_bucket, total_start, pl),
                keys,
            ))
        }

        /// Returns a function with no keys.
        fn empty() -> Self {
            Self {
                n: 0,
                log2_bucket_size: 0,
                lcp_len_offset: VFunc::empty(),
                lcp_to_bucket: VFunc::empty(),
            }
        }

        /// Assembles a function from its components, logging statistics.
        fn assemble(
            n: usize,
            log2_bs: usize,
            lcp_len_offset: VFunc<K, BitFieldVec<Box<[usize]>>, S0, E0>,
            lcp_to_bucket: VFunc<BitPrefix, BitFieldVec<Box<[usize]>>, S1, E1>,
            start: std::time::Instant,
            pl: &mut impl ProgressLog,
        ) -> Self {
            let result = Self {
                n,
                log2_bucket_size: log2_bs,
                lcp_len_offset,
                lcp_to_bucket,
            };
            log_bits_per_key(pl, &result, n);
            log_completion(pl, start, n);
            result
        }

        /// Creates a new LCP-based monotone minimal perfect hash function for
        /// byte-sequence keys from a slice, using parallel hash computation and
        /// default [`VBuilder`] settings.
        ///
        /// This is the parallel counterpart of [`try_new`]. It is a
        /// convenience wrapper around [`try_par_new_with_builder`] with
        /// `VBuilder::default()`.
        ///
        /// The keys must be in strictly increasing lexicographic order.
        ///
        /// If keys are produced sequentially (e.g., from a file), use
        /// [`try_new`] instead.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::LcpMmphfStr;
        /// # use sux::traits::TryIntoUnaligned;
        /// # use dsi_progress_logger::no_logs;
        /// let keys = vec!["a", "b", "c", "d", "e"];
        /// let func =
        ///     <LcpMmphfStr>::try_par_new(&keys, no_logs![])?.try_into_unaligned()?;
        ///
        /// for (i, &key) in keys.iter().enumerate() {
        ///     assert_eq!(func.get(key), i);
        /// }
        /// # Ok(())
        /// # }
        /// # #[cfg(not(feature = "rayon"))]
        /// # fn main() {}
        /// ```
        ///
        /// [`try_new`]: Self::try_new
        /// [`try_par_new_with_builder`]: Self::try_par_new_with_builder
        pub fn try_par_new<B: AsRef<[u8]> + Borrow<K> + Sync>(
            keys: &[B],
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self>
        where
            K: Sync,
        {
            Self::try_par_new_with_builder(keys, VBuilder::default(), pl)
        }

        /// Creates a new LCP-based monotone minimal perfect hash function for
        /// byte-sequence keys from a slice, using parallel hash computation and the
        /// given [`VBuilder`] configuration.
        ///
        /// This is the parallel counterpart of [`try_new_with_builder`].
        ///
        /// The keys must be in strictly increasing lexicographic order.
        ///
        /// If keys are produced sequentially (e.g., from a file), use
        /// [`try_new_with_builder`] instead.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::{LcpMmphfStr, VBuilder};
        /// # use sux::traits::TryIntoUnaligned;
        /// # use dsi_progress_logger::no_logs;
        /// let keys = vec!["a", "b", "c", "d", "e"];
        /// let func = <LcpMmphfStr>::try_par_new_with_builder(
        ///     &keys,
        ///     VBuilder::default(),
        ///     no_logs![],
        /// )?.try_into_unaligned()?;
        ///
        /// for (i, &key) in keys.iter().enumerate() {
        ///     assert_eq!(func.get(key), i);
        /// }
        /// # Ok(())
        /// # }
        /// # #[cfg(not(feature = "rayon"))]
        /// # fn main() {}
        /// ```
        ///
        /// [`try_new_with_builder`]: Self::try_new_with_builder
        pub fn try_par_new_with_builder<B: AsRef<[u8]> + Borrow<K> + Sync>(
            keys: &[B],
            builder: VBuilder<BitFieldVec<Box<[usize]>>, S0, E0>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self>
        where
            K: Sync,
        {
            let total_start = std::time::Instant::now();
            let n = keys.len();
            if n == 0 {
                return Ok(Self::empty());
            }

            let (log2_bs, num_buckets) = bucket_layout(n, pl);
            let lcp_to_bucket_builder = VBuilder::default().set_from(&builder);

            // -- Sequential pass: compute bit-level LCPs --

            let mut scan = BytesLcpScan::new(log2_bs, num_buckets);
            for key in keys {
                scan.push(key.as_ref())?;
            }
            scan.finish()?;

            // -- Build lcp_len_offset VFunc (parallel) --

            pl.push_log_target(" ▸ lcp_len_offset");
            pl.info(format_args!("Building key → lcp_len | offset function..."));
            let lcp_bit_lens = &scan.lcp_bit_lens;
            let bucket_mask = (1 << log2_bs) - 1;
            let result = builder.try_par_build_func(
                keys,
                &|i| pack(lcp_bit_lens[i >> log2_bs], log2_bs, i & bucket_mask),
                BitFieldVec::new_padded,
                pl,
            );
            // Pop before propagating errors, or the caller's logger would
            // keep the target
            pl.pop_log_target();
            let lcp_len_offset = result?;

            // -- Build lcp_to_bucket VFunc (sequential, small) --
            pl.push_log_target(" ▸ lcp_to_bucket");
            pl.info(format_args!("Building LCP → bucket function..."));
            // Sequential: num_buckets is small and we avoid materializing the key set
            let lcp_to_bucket = build_bytes_lcp_to_bucket(
                &scan.first_keys_arena,
                &scan.first_keys_bounds,
                &scan.lcp_bit_lens,
                lcp_to_bucket_builder,
                pl,
            )?;
            pl.pop_log_target();

            Ok(Self::assemble(
                n,
                log2_bs,
                lcp_len_offset,
                lcp_to_bucket,
                total_start,
                pl,
            ))
        }
    }
} // mod build

#[cfg(feature = "rayon")]
pub(crate) use build::{
    BytesLcpScan, IntLcpScan, bucket_layout, build_bytes_lcp_to_bucket, build_int_lcp_to_bucket,
    log_bits_per_key,
};

/// A monotone minimal perfect hash function for sorted integer keys based
/// on longest common bit-prefixes (LCPs).
///
/// See the [module documentation] for the algorithmic description.
///
/// Instances of this structure are immutable; they are built using [`try_new`]
/// or one of its variants, and can be serialized using [ε-serde] or [`serde`].
/// The construction can be configured by passing a [`VBuilder`] to the
/// `*_with_builder` constructors. Since signatures are computed from the
/// native representation of keys (see [`ToSig`]), a serialized function
/// must be queried on a machine with the same endianness.
///
/// This structure implements the [`TryIntoUnaligned`] trait, allowing it to be
/// converted into (usually faster) structures using unaligned access.
///
/// The `lcp_mmphf` binary (`cli` feature) builds and serializes instances of
/// this structure.
///
/// # Alternatives
///
/// - [`Lcp2MmphfInt`] uses less space, at the cost of slightly slower queries.
///
/// - [`PHastR`] is faster and uses less space if any bijection between the
///   keys and [0 . . *n*) is sufficient.
///
/// - A [`SignedFunc`] wrapping this structure rejects (with high
///   probability) keys outside the original set.
///
/// - [`VFunc`] and [`PHunc`] store arbitrary values instead of ranks.
///
/// # Type parameters
///
/// - `K`: the integer key type; it must implement [`ToSig`] (see the
///   [`VFunc`] documentation).
/// - `D`: the backing store for [`VFunc`] data (e.g.,
///   [`BitFieldVec`]).
/// - `S0`: the [signature type] for the key map
///   (`lcp_len_offset`).
/// - `E0`: the [`ShardEdge`] for the key map.
/// - `S1`: the [signature type] for the prefix-to-bucket map
///   (`lcp_to_bucket`).
/// - `E1`: the [`ShardEdge`] for the prefix-to-bucket map.
///
/// With more than ten billion keys, all inner functions should use full
/// signatures, as the `--full-sigs` option of the `lcp_mmphf` CLI utility
/// does (e.g.,
/// [`FuseAug3FullSigs`](crate::func::shard_edge::FuseAug3FullSigs); see the
/// [`VFunc`] documentation): the key map needs them beyond ten billion keys,
/// and the prefix-to-bucket map, which has a key per bucket, beyond about
/// 3 · 10¹¹ keys.
///
/// # Examples
///
/// See [`try_new`].
///
/// [module documentation]: self
/// [signature type]: Sig
/// [`try_new`]: LcpMmphfInt::try_new
/// [ε-serde]: https://crates.io/crates/epserde
/// [`serde`]: https://crates.io/crates/serde
/// [`VBuilder`]: crate::func::VBuilder
/// [`Lcp2MmphfInt`]: crate::func::Lcp2MmphfInt
/// [`PHastR`]: crate::func::PHastR
/// [`SignedFunc`]: crate::func::SignedFunc
/// [`PHunc`]: crate::func::PHunc
#[doc(alias("monotone", "mmphf"))]
#[derive(Debug, Clone, MemSize, MemDbg)]
#[cfg_attr(
    feature = "epserde",
    derive(epserde::Epserde),
    epserde(checkable, no_bit_scan, no_utf8_scan),
    epserde(phantom(K, S0, S1))
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LcpMmphfInt<
    K,
    D = BitFieldVec<Box<[usize]>>,
    S0 = [u64; 2],
    E0 = FuseAug3Shards,
    S1 = [u64; 2],
    E1 = FuseAug3Shards,
> {
    /// Number of keys.
    pub(crate) n: usize,
    /// Log2 of bucket size.
    pub(crate) log2_bucket_size: usize,
    /// Maps each key to `(lcp_bit_len << log2_bucket_size) | offset`.
    pub(crate) lcp_len_offset: VFunc<K, D, S0, E0>,
    /// Maps each LCP bit-prefix to its bucket index.
    pub(crate) lcp_to_bucket: VFunc<IntBitPrefix<K>, D, S1, E1>,
}

impl<K, D, S0, E0, S1, E1> LcpMmphfInt<K, D, S0, E0, S1, E1> {
    /// Returns the number of keys.
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` if the function contains no keys.
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Returns the seed used to compute the signatures of the keys.
    pub const fn seed(&self) -> u64 {
        self.lcp_len_offset.seed
    }
}

impl<
    K: PrimitiveInteger + ToSig<S0>,
    D: SliceByValue<Value = usize>,
    S0: Sig,
    E0: ShardEdge<S0, 3>,
    S1: Sig,
    E1: ShardEdge<S1, 3>,
> LcpMmphfInt<K, D, S0, E0, S1, E1>
where
    IntBitPrefix<K>: ToSig<S1>,
{
    /// Returns the rank (0-based position) of the given key in the
    /// original sorted sequence.
    ///
    /// If the key was not in the original set, the result is arbitrary
    /// (same contract as [`VFunc::get`]).
    #[inline]
    pub fn get(&self, key: K) -> usize {
        let sig = K::to_sig(key, self.lcp_len_offset.seed);
        self.get_by_sig(key, sig)
    }

    #[inline]
    pub(crate) fn get_by_sig(&self, key: K, sig: S0) -> usize {
        let packed = self.lcp_len_offset.get_by_sig(sig);
        // Absent keys yield an arbitrary packed value; clamp the decoded LCP
        // length to the key width so IntBitPrefix::new cannot overflow. Present
        // keys always have lcp_bit_len <= K::BITS, so this is a no-op for them.
        let lcp_bit_len = (packed >> self.log2_bucket_size).min(K::BITS as usize);
        let offset = packed & ((1 << self.log2_bucket_size) - 1);
        // XOR with K::MIN maps signed numeric order to bit-lexicographic
        // order by flipping the sign bit; for unsigned types K::MIN is 0,
        // so this is a no-op.
        let prefix = IntBitPrefix::new(key ^ K::MIN, lcp_bit_len);
        let bucket = self.lcp_to_bucket.get(prefix);
        (bucket << self.log2_bucket_size) + offset
    }
}

/// A bit-level prefix of a byte slice, used as key for the LCP-to-bucket
/// mapping during construction.
///
/// This type is public only because it appears in the signatures of
/// [`LcpMmphf`] and [`Lcp2Mmphf`](crate::func::Lcp2Mmphf).
///
/// Holds an owned copy of the relevant bytes and a bit length. The
/// [`ToSig`] implementation hashes only the first `bit_len` bits,
/// masking out unused bits in the last partial byte.
///
/// This type is used only at construction time (to build the `lcp_to_bucket`
/// VFunc). At query time, signatures are computed directly from the key
/// bytes, avoiding any allocation.
#[derive(Debug, Clone, MemSize, MemDbg)]
#[cfg_attr(
    feature = "epserde",
    derive(epserde::Epserde),
    epserde(checkable, no_bit_scan, no_utf8_scan)
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BitPrefix {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BitPrefix {
    /// Creates a new bit prefix from a byte slice and a bit length.
    ///
    /// `bytes` must contain at least `ceil(bit_len / 8)` bytes.
    #[inline]
    pub fn new(bytes: &[u8], bit_len: usize) -> Self {
        debug_assert!(bytes.len() * 8 >= bit_len);
        let needed = bit_len.div_ceil(8);
        Self {
            bytes: bytes[..needed].to_vec(),
            bit_len,
        }
    }
}

/// Feeds a bit prefix (given as raw bytes + bit length) into an [`Xxh3`]
/// hasher: the full bytes, the masked partial byte (if any), and the bit
/// length. Including the bit length distinguishes prefixes that differ
/// only by trailing zero bits.
///
/// [`Xxh3`]: xxh3::Xxh3
#[inline]
pub(crate) fn hash_bit_prefix_raw(hasher: &mut xxh3::Xxh3, bytes: &[u8], bit_len: usize) {
    let full_bytes = bit_len / 8;
    let extra_bits = bit_len % 8;
    hasher.update(&bytes[..full_bytes]);
    if extra_bits > 0 {
        let mask = !((1u8 << (8 - extra_bits)) - 1);
        hasher.update(&[bytes[full_bytes] & mask]);
    }
    hasher.update(&bit_len.to_ne_bytes());
}

/// Computes a signature from raw bytes and a bit length,
/// matching the [`BitPrefix`] [`ToSig`] implementation but
/// without allocating a `BitPrefix`.
#[inline]
pub(crate) fn bit_prefix_sig<S: Sig>(bytes: &[u8], bit_len: usize, seed: u64) -> S {
    let mut hasher = xxh3::Xxh3::with_seed(seed);
    hash_bit_prefix_raw(&mut hasher, bytes, bit_len);
    S::from_hasher(&hasher)
}

impl<S: Sig> ToSig<S> for BitPrefix {
    #[inline]
    fn to_sig(key: impl Borrow<Self>, seed: u64) -> S {
        let bp = key.borrow();
        bit_prefix_sig(&bp.bytes, bp.bit_len, seed)
    }
}

/// A monotone minimal perfect hash function for sorted byte-sequence keys based
/// on longest common prefixes (LCPs).
///
/// See the [module documentation] for the algorithmic description.
/// See [`LcpMmphfStr`] and [`LcpMmphfSliceU8`] for common instantiations,
/// and [`LcpMmphfInt`] for integer keys.
///
/// Instances of this structure are immutable; they are built using [`try_new`]
/// or one of its variants, and can be serialized using [ε-serde] or [`serde`].
/// The construction can be configured by passing a [`VBuilder`] to the
/// `*_with_builder` constructors. Since signatures are computed from the
/// native representation of data (see [`ToSig`]), a serialized function must
/// be queried on a machine with the same endianness.
///
/// This structure implements the [`TryIntoUnaligned`] trait, allowing it to be
/// converted into (usually faster) structures using unaligned access.
///
/// The `lcp_mmphf` binary (`cli` feature) builds and serializes instances of
/// [`LcpMmphfStr`].
///
/// # Alternatives
///
/// - [`Lcp2Mmphf`] uses less space, at the cost of slightly slower queries.
///
/// - [`PHastR`] is faster and uses less space if any bijection between the
///   keys and [0 . . *n*) is sufficient.
///
/// - A [`SignedFunc`] wrapping this structure rejects (with high
///   probability) keys outside the original set.
///
/// - [`VFunc`] and [`PHunc`] store arbitrary values instead of ranks.
///
/// # Type parameters
///
/// - `K`: the key type; it must implement [`ToSig`] and `AsRef<[u8]>` (e.g.,
///   `str` or `[u8]`).
/// - `D`: the backing store for [`VFunc`] data (e.g.,
///   [`BitFieldVec`]).
/// - `S0`: the [signature type] for the key map
///   (`lcp_len_offset`).
/// - `E0`: the [`ShardEdge`] for the key map.
/// - `S1`: the [signature type] for the prefix-to-bucket map
///   (`lcp_to_bucket`).
/// - `E1`: the [`ShardEdge`] for the prefix-to-bucket map.
///
/// With more than ten billion keys, all inner functions should use full
/// signatures, as the `--full-sigs` option of the `lcp_mmphf` CLI utility
/// does (e.g.,
/// [`FuseAug3FullSigs`](crate::func::shard_edge::FuseAug3FullSigs); see the
/// [`VFunc`] documentation): the key map needs them beyond ten billion keys,
/// and the prefix-to-bucket map, which has a key per bucket, beyond about
/// 3 · 10¹¹ keys.
///
/// # Examples
///
/// See [`try_new`]. See also [`LcpMmphfStr`] and [`LcpMmphfSliceU8`]
/// for common instantiations.
///
/// [module documentation]: self
/// [signature type]: Sig
/// [`try_new`]: LcpMmphf::try_new
/// [ε-serde]: https://crates.io/crates/epserde
/// [`serde`]: https://crates.io/crates/serde
/// [`VBuilder`]: crate::func::VBuilder
/// [`Lcp2Mmphf`]: crate::func::Lcp2Mmphf
/// [`PHastR`]: crate::func::PHastR
/// [`SignedFunc`]: crate::func::SignedFunc
/// [`PHunc`]: crate::func::PHunc
#[doc(alias("monotone", "mmphf"))]
#[derive(Debug, MemSize, MemDbg)]
#[cfg_attr(
    feature = "epserde",
    derive(epserde::Epserde),
    epserde(checkable, no_bit_scan, no_utf8_scan),
    epserde(phantom(K, S0, S1))
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "VFunc<K, D, S0, E0>: serde::Serialize, VFunc<BitPrefix, D, S1, E1>: serde::Serialize",
        deserialize = "VFunc<K, D, S0, E0>: serde::Deserialize<'de>, VFunc<BitPrefix, D, S1, E1>: serde::Deserialize<'de>"
    ))
)]
pub struct LcpMmphf<
    K: ?Sized,
    D = BitFieldVec<Box<[usize]>>,
    S0 = [u64; 2],
    E0 = FuseAug3Shards,
    S1 = [u64; 2],
    E1 = FuseAug3Shards,
> {
    /// Number of keys.
    pub(crate) n: usize,
    /// Log2 of bucket size.
    pub(crate) log2_bucket_size: usize,
    /// Maps each key to `(lcp_bit_len << log2_bucket_size) | offset`.
    pub(crate) lcp_len_offset: VFunc<K, D, S0, E0>,
    /// Maps each LCP bit-prefix to its bucket index.
    pub(crate) lcp_to_bucket: VFunc<BitPrefix, D, S1, E1>,
}

// Clone is implemented by hand, as a derived implementation would require K
// to implement Clone, too (e.g., str is not Clone)
impl<K: ?Sized, D: Clone, S0, E0: Clone, S1, E1: Clone> Clone for LcpMmphf<K, D, S0, E0, S1, E1> {
    fn clone(&self) -> Self {
        Self {
            n: self.n,
            log2_bucket_size: self.log2_bucket_size,
            lcp_len_offset: self.lcp_len_offset.clone(),
            lcp_to_bucket: self.lcp_to_bucket.clone(),
        }
    }
}

/// A [`LcpMmphf`] for `str` keys.
///
/// This structure implements the [`TryIntoUnaligned`] trait, allowing it to be
/// converted into (usually faster) structures using unaligned access.
///
/// # Examples
///
/// ```rust
/// # #[cfg(feature = "rayon")]
/// # fn main() -> anyhow::Result<()> {
/// # use dsi_progress_logger::no_logs;
/// # use sux::func::LcpMmphfStr;
/// # use sux::traits::TryIntoUnaligned;
/// # use sux::utils::FromSlice;
/// let keys = vec![
///     "alpha".to_owned(),
///     "beta".to_owned(),
///     "delta".to_owned(),
///     "gamma".to_owned(),
/// ];
///
/// let func =
///     <LcpMmphfStr>::try_new(FromSlice::new(&keys), keys.len(), no_logs![])?.try_into_unaligned()?;
///
/// for (i, key) in keys.iter().enumerate() {
///     assert_eq!(func.get(key.as_str()), i);
/// }
/// # Ok(())
/// # }
/// # #[cfg(not(feature = "rayon"))]
/// # fn main() {}
/// ```
pub type LcpMmphfStr<
    D = BitFieldVec<Box<[usize]>>,
    S0 = [u64; 2],
    E0 = FuseAug3Shards,
    S1 = [u64; 2],
    E1 = FuseAug3Shards,
> = LcpMmphf<str, D, S0, E0, S1, E1>;

/// A [`LcpMmphf`] for `[u8]` keys.
///
/// This structure implements the [`TryIntoUnaligned`] trait, allowing it to be
/// converted into (usually faster) structures using unaligned access.
///
/// # Examples
///
/// ```rust
/// # #[cfg(feature = "rayon")]
/// # fn main() -> anyhow::Result<()> {
/// # use dsi_progress_logger::no_logs;
/// # use sux::func::LcpMmphfSliceU8;
/// # use sux::traits::TryIntoUnaligned;
/// # use sux::utils::FromSlice;
/// let keys: Vec<Vec<u8>> = vec![
///     b"alpha".to_vec(),
///     b"beta".to_vec(),
///     b"delta".to_vec(),
///     b"gamma".to_vec(),
/// ];
///
/// let func = <LcpMmphfSliceU8>::try_new(
///     FromSlice::new(&keys),
///     keys.len(),
///     no_logs![],
/// )?.try_into_unaligned()?;
///
/// for (i, key) in keys.iter().enumerate() {
///     assert_eq!(func.get(key.as_slice()), i);
/// }
/// # Ok(())
/// # }
/// # #[cfg(not(feature = "rayon"))]
/// # fn main() {}
/// ```
pub type LcpMmphfSliceU8<
    D = BitFieldVec<Box<[usize]>>,
    S0 = [u64; 2],
    E0 = FuseAug3Shards,
    S1 = [u64; 2],
    E1 = FuseAug3Shards,
> = LcpMmphf<[u8], D, S0, E0, S1, E1>;

impl<K: ?Sized, D, S0, E0, S1, E1> LcpMmphf<K, D, S0, E0, S1, E1> {
    /// Returns the number of keys.
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` if the function contains no keys.
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Returns the seed used to compute the signatures of the keys.
    pub const fn seed(&self) -> u64 {
        self.lcp_len_offset.seed
    }
}

impl<
    K: ?Sized + AsRef<[u8]> + ToSig<S0>,
    D: SliceByValue<Value = usize>,
    S0: Sig,
    E0: ShardEdge<S0, 3>,
    S1: Sig,
    E1: ShardEdge<S1, 3>,
> LcpMmphf<K, D, S0, E0, S1, E1>
where
    BitPrefix: ToSig<S1>,
{
    /// Returns the rank (0-based position) of the given key in the
    /// original sorted sequence.
    ///
    /// If the key was not in the original set, the result is arbitrary
    /// (same contract as [`VFunc::get`]).
    #[inline]
    pub fn get(&self, key: &K) -> usize {
        let sig = K::to_sig(key, self.lcp_len_offset.seed);
        self.get_by_sig(key, sig)
    }

    #[inline]
    pub(crate) fn get_by_sig(&self, key: &K, sig: S0) -> usize {
        let packed = self.lcp_len_offset.get_by_sig(sig);
        let lcp_bit_len = packed >> self.log2_bucket_size;
        let offset = packed & ((1 << self.log2_bucket_size) - 1);
        // Compute the lcp_to_bucket signature directly from the key bytes
        // without allocating a BitPrefix.
        let key_bytes: &[u8] = key.as_ref();
        let seed = self.lcp_to_bucket.seed;
        let sig: S1 = if lcp_bit_len <= key_bytes.len().saturating_mul(8) {
            bit_prefix_sig(key_bytes, lcp_bit_len, seed)
        } else {
            // Rare: LCP extends into the virtual NUL (at most 8 extra bits).
            // Since the NUL byte is 0x00, masking is a no-op, so we can
            // just hash all key bytes + the NUL + the bit length.
            let mut hasher = xxh3::Xxh3::with_seed(seed);
            hasher.update(key_bytes);
            hasher.update(&[0u8]);
            hasher.update(&lcp_bit_len.to_ne_bytes());
            S1::from_hasher(&hasher)
        };
        let bucket = self.lcp_to_bucket.get_by_sig(sig);
        (bucket << self.log2_bucket_size) + offset
    }
}

// ── Aligned ↔ Unaligned conversions ──────────────────────────────────

// -- LcpMmphfInt --

impl<K, S0: Sig, E0: ShardEdge<S0, 3>, S1: Sig, E1: ShardEdge<S1, 3>>
    From<Unaligned<LcpMmphfInt<K, BitFieldVec<Box<[usize]>>, S0, E0, S1, E1>>>
    for LcpMmphfInt<K, BitFieldVec<Box<[usize]>>, S0, E0, S1, E1>
{
    fn from(f: Unaligned<LcpMmphfInt<K, BitFieldVec<Box<[usize]>>, S0, E0, S1, E1>>) -> Self {
        LcpMmphfInt {
            n: f.n,
            log2_bucket_size: f.log2_bucket_size,
            lcp_len_offset: f.lcp_len_offset.into(),
            lcp_to_bucket: f.lcp_to_bucket.into(),
        }
    }
}

impl<K, S0: Sig, E0: ShardEdge<S0, 3>, S1: Sig, E1: ShardEdge<S1, 3>> TryIntoUnaligned
    for LcpMmphfInt<K, BitFieldVec<Box<[usize]>>, S0, E0, S1, E1>
{
    type Unaligned = LcpMmphfInt<K, Unaligned<BitFieldVec<Box<[usize]>>>, S0, E0, S1, E1>;
    fn try_into_unaligned(
        self,
    ) -> Result<Self::Unaligned, crate::traits::UnalignedConversionError> {
        Ok(LcpMmphfInt {
            n: self.n,
            log2_bucket_size: self.log2_bucket_size,
            lcp_len_offset: self.lcp_len_offset.try_into_unaligned()?,
            lcp_to_bucket: self.lcp_to_bucket.try_into_unaligned()?,
        })
    }
}

// -- LcpMmphf --

impl<K: ?Sized, S0: Sig, E0: ShardEdge<S0, 3>, S1: Sig, E1: ShardEdge<S1, 3>>
    From<Unaligned<LcpMmphf<K, BitFieldVec<Box<[usize]>>, S0, E0, S1, E1>>>
    for LcpMmphf<K, BitFieldVec<Box<[usize]>>, S0, E0, S1, E1>
{
    fn from(f: Unaligned<LcpMmphf<K, BitFieldVec<Box<[usize]>>, S0, E0, S1, E1>>) -> Self {
        LcpMmphf {
            n: f.n,
            log2_bucket_size: f.log2_bucket_size,
            lcp_len_offset: f.lcp_len_offset.into(),
            lcp_to_bucket: f.lcp_to_bucket.into(),
        }
    }
}

impl<K: ?Sized, S0: Sig, E0: ShardEdge<S0, 3>, S1: Sig, E1: ShardEdge<S1, 3>> TryIntoUnaligned
    for LcpMmphf<K, BitFieldVec<Box<[usize]>>, S0, E0, S1, E1>
{
    type Unaligned = LcpMmphf<K, Unaligned<BitFieldVec<Box<[usize]>>>, S0, E0, S1, E1>;
    fn try_into_unaligned(
        self,
    ) -> Result<Self::Unaligned, crate::traits::UnalignedConversionError> {
        Ok(LcpMmphf {
            n: self.n,
            log2_bucket_size: self.log2_bucket_size,
            lcp_len_offset: self.lcp_len_offset.try_into_unaligned()?,
            lcp_to_bucket: self.lcp_to_bucket.try_into_unaligned()?,
        })
    }
}
