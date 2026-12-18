/*
 * SPDX-FileCopyrightText: 2026 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

//! PHastR: minimal perfect hashing with rotated layouts.
//!
//! See [`PHastR`] for a description of the structure, of its construction,
//! and of when to change the default parameters.
//!
//! # Implementation Notes
//!
//! A function is built a level at a time. The signatures of the keys of a
//! level are distributed into parts of consecutive buckets; a sweep then
//! goes through the buckets, roughly in order of index, and assigns to each
//! bucket a seed mapping its keys to free slots, or bumps it; the keys of
//! the bumped buckets form the following level. The last level is small,
//! and it is built without bumping. Finally, the outputs of the levels after
//! the first one are remapped to the slots that the first level left free.
//!
//! The code is split among private modules:
//!
//! - `builder` contains the builder, the geometry of a level, the
//!   construction from a slice of keys, and the code assembling a function
//!   from its levels;
//!
//! - `sigs` contains the signatures of the keys of a level kept in memory,
//!   which are used by the construction from a slice and by the last level;
//!
//! - `stream` contains the construction from a lender, which keeps a record
//!   for each key in memory or on disk;
//!
//! - `sweep` contains the sweep assigning seeds to buckets, which reads the
//!   signatures through a trait implemented in `sigs` and in `stream`;
//!
//! - `seeds` contains the storage of the seeds.

use core::error::Error;
use std::borrow::Borrow;

use anyhow::Result;
use dsi_progress_logger::ProgressLog;
use lender::{FallibleLender, FallibleLending};
use mem_dbg::*;
use value_traits::slices::SliceByValue;

use crate::bits::BitVec;
// For documentation
#[cfg(doc)]
use crate::bits::BitFieldVec;
use crate::dict::elias_fano::EliasFano;
use crate::rank_sel::SelectAdaptConst;
use crate::traits::{TryIntoUnaligned, Unaligned, UnalignedConversionError};
use crate::utils::ToSig;

mod builder;
pub use builder::PHastRBuilder;

mod seeds;
pub use seeds::*;

mod sigs;
mod stream;
mod sweep;

/// The base-2 logarithm of the distance in bits between the offsets of two
/// consecutive layouts with the default number of layouts (four).
const DEFAULT_LAYOUT_SHIFT: u32 = 4;

/// The scale of large levels with the default parameters (8-bit seeds and
/// slices of length 1024).
const DEFAULT_SCALE: u32 = 2;

/// The number of keys that [`PHastR::get_batch`] processes at a time.
const BATCH_CHUNK: usize = 64;

/// The value combined with the seed of the function to obtain the seed of
/// the second hash of a key (see [`level_sig`]).
const SECOND_HASH: u64 = 0x5851_F42D_4C95_7F2D;

/// The value combined with the seed of the function to obtain the seed of
/// the hash used to tell apart keys with the same signature when detecting
/// duplicates.
const THIRD_HASH: u64 = 0xD6E8_FEB8_6659_FD93;

/// The value combined with the second hash of a key to obtain the multiplier
/// of [`level_sig`].
const LEVEL_SIG: u64 = 0xE703_7ED1_A0B4_28DB;

/// Returns the most significant 64 bits of the 128-bit product of `a` and
/// `b`.
#[inline(always)]
const fn mul_hi(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) >> 64) as u64
}

/// Returns the upper half of the 128-bit product of `a` and `b` xored with
/// the lower half.
#[inline(always)]
const fn folded_multiply(a: u64, b: u64) -> u64 {
    let p = a as u128 * b as u128;
    (p >> 64) as u64 ^ p as u64
}

/// Returns whether bit `i` of a bit vector, given as a slice of words, is
/// set.
#[inline(always)]
const fn bit(bits: &[u64], i: usize) -> bool {
    bits[i / 64] >> (i % 64) & 1 != 0
}

/// Returns the signature of a key for a level after the first one, given
/// its signature for the first level, a second hash of the key, and the salt
/// of the level.
///
/// Keys with the same signature for the first level have, with high
/// probability, different signatures for the following ones, as the second
/// hash is independent from the first one; on the other hand, the key
/// itself is not necessary after computing the two hashes, and this makes
/// it possible to handle the keys bumped from the first level out of line
/// without keeping the key around.
#[inline(always)]
const fn level_sig(h: u64, second: u64, salt: u64) -> u64 {
    folded_multiply(h ^ salt, second ^ LEVEL_SIG)
}

/// Returns, in its lowest 16 bits, the field of `lo` of layout *r* = *s* mod
/// 4 with four layouts (the default), that is, bits [16*r* . . 16*r* + 16)
/// of `lo`; the higher bits of the result are arbitrary.
///
/// The result agrees in its lowest 16 bits with that of shifting `lo` right
/// by 16*s* (as shifts are taken modulo 64, see [`LevelParams::pos`]), but a
/// variable shift whose count depends on the seed, and thus on a cache miss,
/// reduces memory-level parallelism: we read instead the field from memory
/// (the load is satisfied by store-to-load forwarding). On 10⁹ keys,
/// this makes queries about 10% faster.
#[inline(always)]
fn default_layout_field(lo: u64, s: u64) -> u64 {
    #[cfg(target_endian = "little")]
    {
        let buf = [lo];
        // SAFETY: s & 3 < 4, and buf is aligned for u16
        unsafe { buf.as_ptr().cast::<u16>().add((s & 3) as usize).read() as u64 }
    }
    #[cfg(not(target_endian = "little"))]
    lo.wrapping_shr((s << DEFAULT_LAYOUT_SHIFT) as u32)
}

/// The default remapping sequence of a [`PHastR`]: an Elias–Fano whose
/// parameters are fixed, so the serialization format does not depend on the
/// defaults of [`EfSeq`].
///
/// [`EfSeq`]: crate::dict::elias_fano::EfSeq
pub type Remap = EliasFano<usize, SelectAdaptConst<BitVec<Box<[usize]>>, Box<[usize]>, 12, 3>>;

/// The parameters of a level.
///
/// This type is opaque: it is public only because it appears in the type
/// parameter `P` of [`PHastR`] (e.g., `&[LevelParams]` after ε-serde
/// deserialization).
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
pub struct LevelParams {
    /// The number of buckets (always odd).
    buckets: u64,
    /// The number of possible slice starts (the output range minus the slice
    /// length, plus one).
    num_slices: u64,
    /// The slice length minus one.
    l_mask: u64,
    /// The base-2 logarithm of the amount *u* by which a unit increase of
    /// the seed moves the keys of a bucket.
    scale: u64,
    /// The offset of the outputs of this level in the remapping sequence.
    offset: u64,
    /// The salt used to compute the signatures of the keys of this level
    /// from their hashes (unused for the first level).
    salt: u64,
    /// The index of the first seed of this level in the seed storage.
    first_seed: u64,
}

impl LevelParams {
    /// Returns the output of a key in this level, given its signature *h*
    /// for the level, the lower half `lo` of the product of *h* and the
    /// number of buckets (whose upper half is the bucket of the key), the
    /// seed of the bucket, the base-2 logarithm of the width *f* of the field
    /// of each layout in `lo`, and the base-2 logarithm of the amount *u* by
    /// which a unit increase of the seed moves a key (the scale of the
    /// level, which is an argument so that queries can pass a constant; see
    /// [`PHastR::pos0`]).
    ///
    /// The layout *r* is given by the lowest bits of the seed *s*, and its
    /// in-slice offset is in field *r* of `lo`, which starts at bit *rf*:
    /// since *sf* mod 64 = *rf* and shifts are taken modulo 64, shifting `lo`
    /// right by *sf* yields the offset without extracting the layout.
    #[inline(always)]
    const fn pos(&self, h: u64, lo: u64, seed: usize, layout_shift: u32, scale: u32) -> usize {
        let s = seed as u64;
        let offset = lo
            .wrapping_shr((s << layout_shift) as u32)
            .wrapping_add(s << scale);
        mul_hi(h, self.num_slices) as usize + (offset & self.l_mask) as usize
    }

    /// Returns the output of a key in this level with the default shifts, as
    /// [`pos`] does with layout shift [`DEFAULT_LAYOUT_SHIFT`] and scale
    /// [`DEFAULT_SCALE`], but extracting the field of the layout with
    /// [`default_layout_field`] (since the slice length is at most 2^16, the
    /// bits of `lo` beyond the field are irrelevant).
    ///
    /// [`pos`]: Self::pos
    #[inline(always)]
    fn pos_default(&self, h: u64, lo: u64, seed: usize) -> usize {
        let s = seed as u64;
        let offset = default_layout_field(lo, s).wrapping_add(s << DEFAULT_SCALE);
        mul_hi(h, self.num_slices) as usize + (offset & self.l_mask) as usize
    }
}

/// A bucket-placement minimal perfect hash function with rotated layouts.
///
/// [`PHastR`] is a *minimal perfect hash function*, which maps bijectively a
/// set of *n* keys to the integers in [0 . . *n*): querying a key outside of
/// the original set will lead to an arbitrary result (wrap the function in
/// a [`SignedFunc`] to detect such keys with high probability). It was
/// introduced by Sebastiano Vigna in “[PHastR: Minimal Perfect Hashing with
/// Rotated Layouts]”, 2026.
///
/// To associate a value with each key, use a [`PHunc`], which stores the
/// values in an array indexed by a [`PHastR`].
///
/// Like [PHast], it is based on *bucket placement*: keys are hashed to buckets,
/// and each bucket stores a fixed-width *seed* that maps each key of the bucket
/// to a slot of the output range so that no two keys collide. For almost all
/// keys, a query needs just the computation of a signature and the access to a
/// seed. Details can be found in the [PHastR paper].
///
/// With the default parameters (8-bit seeds, four layouts, slices of length
/// 1024, and an expected bucket size of 4.25 keys) space is about 1.94 bits per
/// key, and PHastR is one of the fastest minimal perfect hash functions
/// available, both to build and to query.
///
/// Seeds are stored by default in a `Box<[u8]>`, which provides the fastest
/// queries; seeds of more than eight bits must be stored in a
/// [`BitFieldVec`] (see [`SeedStore`]).
///
/// [`PHastR`] implements the [`TryIntoUnaligned`] trait, allowing it to be
/// converted into (usually faster) structures using unaligned access: this is
/// useful for seeds stored in a [`BitFieldVec`], which are then accessed with
/// [unaligned reads].
///
/// Functions can be serialized with [ε-serde], which makes it possible to map
/// them in memory, or with [`serde`].
///
/// # Structure
///
/// Each key is hashed, using the *hash seed*, to a 64-bit *signature*, which
/// determines its *bucket* and its *slice*, a window of consecutive slots of
/// the output range (by default, of 1024 slots). The *seed* of a bucket
/// selects one of the *layouts* (by default, four), which give each key an
/// offset in its slice, and a rotation of the offsets; seeds are chosen so
/// that no two keys have the same slot. Seed zero marks the buckets that
/// could not be placed, whose keys are *bumped* to the following *level*, a
/// smaller function whose slots are remapped to the free slots of the first
/// level.
///
/// # Construction
///
/// To build a function from a slice of keys, use [`PHastR::try_par_new`],
/// which computes their signatures in parallel; to read the keys from a
/// [lender] (for example, from a file), use [`PHastR::try_new`], which reads
/// them just once. Their variants [`PHastR::try_par_new_with_builder`] and
/// [`PHastR::try_new_with_builder`] make it possible to configure the
/// construction using a [`PHastRBuilder`]. Construction uses the threads of
/// the current [rayon] pool. The function built does not depend on the
/// constructor, and it depends on the pool only through the number of chunks
/// in which levels are swept in parallel, which by default is the number of
/// threads of the pool: to build the same function with pools of any size,
/// set the [number of sweep chunks].
///
/// Construction from a slice of keys needs about 10 bytes per key besides
/// the keys with one thread, and about 12 with eight threads. Construction
/// from a lender keeps instead a *record* of sixteen bytes for each key,
/// containing two 64-bit signatures of the key (computed with different hash
/// seeds) from which its signatures for all levels are computed: in memory,
/// construction needs between 16 and 32 bytes per key, depending on the
/// number of keys, as records are collected in vectors whose capacity
/// doubles (plus the overhead of the allocator); in [offline mode], records
/// are kept in temporary files, which take about sixteen bytes per key of
/// disk space, and on large key sets construction needs in memory less than
/// half a byte per key with a few threads, besides buffers that take
/// 256 MiB up to about 8.6 · 10⁹ keys, and then about a sixteenth of a byte
/// per key (at most 16 GiB). With one thread offline construction is only
/// slightly slower than construction in memory, but it does not scale as
/// well with the number of threads.
///
/// # Changing the defaults
///
/// The defaults are an excellent choice for basically all uses, but you
/// might want to change:
///
/// - the [number of bits of a seed]: for example, with 10-bit seeds stored in a
///   [`BitFieldVec`], slices of length 2048, and an expected bucket size of
///   5.75, space is about 1.82 bits per key, but construction takes about 60%
///   more time, and queries are about a quarter slower, even after converting
///   the function with [`TryIntoUnaligned::try_into_unaligned`] (see
///   [`PHastR::try_par_new_with_builder`] for an example);
///
/// - the [expected bucket size]: a larger size reduces space and makes
///   construction faster, but more keys are bumped from the first level to
///   the following ones, and queries for such keys are slower (with 8-bit
///   seeds and a size of 4.5, space decreases by about 0.04 bits per key, but
///   queries on large key sets are about 8% slower); a smaller size makes
///   queries slightly faster, but it increases space significantly;
///
/// - the [hash seed], if you need different functions on the same keys;
///
/// - the [number of sweep chunks], if you need the same function whatever
///   the number of threads of the construction.
///
/// # Generics
///
/// * `K` - the type of the keys, which must be hashable to 64-bit signatures
///   (see [`ToSig`]).
///
/// * `D` - the storage of the seeds (see [`SeedStore`]). The default is
///   `Box<[u8]>`, which supports seeds of at most eight bits, and provides
///   the fastest queries.
///
/// * `P` - the parameters of the following levels. The default is
///   `Box<[LevelParams]>`.
///
/// * `R` - the remapping, which maps the slots of the following levels to
///   the holes of the first one, that is, to the slots left free by its
///   bumped keys. The default is [`Remap`].
///
/// The last three parameters make it possible to deserialize with ε-serde
/// without copying: for example, [`deserialize_eps`] on a `PHastR<K>`
/// returns a structure whose seeds are a `&[u8]`, whose parameters are a
/// `&[LevelParams]`, and whose remapping sequence is an Elias–Fano sequence
/// whose components are `&[usize]`.
///
/// # Command-line utility
///
/// The `phastr` binary (feature `cli`) builds a function on the lines of a
/// file (option `-f`), or on the integers [0 . . *n*) (option `-n` alone),
/// and stores it with ε-serde. The type to load is `PHastR<str>` in the
/// first case, and `PHastR<usize>` in the second case; with `--seed-bits`
/// larger than eight seeds are stored in a bit-field vector (e.g.,
/// `PHastR<str, BitFieldVec<Box<[usize]>>>`); with `--hash-type`, the
/// function is signed (e.g., `SignedFunc<PHastR<str>, Box<[u16]>>` with
/// `--hash-type u16`); and with `--unaligned` the function is stored in
/// unaligned form (e.g., `Unaligned<PHastR<str>>`; see [`Unaligned`]).
///
/// # Examples
///
/// We build a function on a slice of strings, we store it, and we map it in
/// memory using ε-serde (see also [`try_new`] for reading the keys from a
/// lender):
///
/// ```rust
/// # #[cfg(feature = "mmap")]
/// # fn main() -> anyhow::Result<()> {
/// # use dsi_progress_logger::no_logs;
/// use epserde::prelude::*;
/// use sux::func::PHastR;
/// use sux::traits::{TryIntoUnaligned, Unaligned};
///
/// let keys: Vec<String> = (0..100_000).map(|i| format!("key{i}")).collect();
/// let phf = <PHastR<str>>::try_par_new(&keys, no_logs![])?;
///
/// let mut seen = vec![false; keys.len()];
/// for key in &keys {
///     let v = phf.get(key.as_str());
///     assert!(!seen[v]);
///     seen[v] = true;
/// }
///
/// let file = tempfile::NamedTempFile::new()?;
/// phf.store_checked(file.path())?;
/// // SAFETY: the file is not modified while it is mapped
/// let mapped = unsafe { <PHastR<str>>::mmap_checked(file.path(), Flags::empty()) }?;
/// let mapped = mapped.uncase();
/// for key in &keys {
///     assert_eq!(mapped.get(key.as_str()), phf.get(key.as_str()));
/// }
///
/// // After conversion to unaligned reads, the type changes
/// let phf = phf.try_into_unaligned()?;
/// phf.store_checked(file.path())?;
/// let loaded = <Unaligned<PHastR<str>>>::load_full_checked(file.path())?;
/// for key in &keys {
///     assert_eq!(loaded.get(key.as_str()), phf.get(key.as_str()));
/// }
/// # Ok(())
/// # }
/// # #[cfg(not(feature = "mmap"))]
/// # fn main() {}
/// ```
///
/// To reject keys outside the original set with high probability, wrap the
/// function in a [`SignedFunc`] using one of the [constructors for
/// `PHastR`]:
///
/// ```rust
/// # #[cfg(feature = "rayon")]
/// # fn main() -> anyhow::Result<()> {
/// # use dsi_progress_logger::no_logs;
/// use sux::func::{PHastR, SignedFunc};
///
/// let keys: Vec<String> = (0..100_000).map(|i| format!("key{i}")).collect();
/// // 16-bit verification hashes: false positives happen with probability 2⁻¹⁶
/// let func =
///     <SignedFunc<PHastR<str>, Box<[u16]>>>::try_par_new(&keys, no_logs![])?;
///
/// for key in &keys {
///     assert!(func.get(key.as_str()).is_some());
/// }
/// assert_eq!(func.get("foo"), None);
/// # Ok(())
/// # }
/// # #[cfg(not(feature = "rayon"))]
/// # fn main() {}
/// ```
///
/// [PHast]: https://doi.org/10.1137/1.9781611978957.1
/// [PHastR: Minimal Perfect Hashing with Rotated Layouts]: https://arxiv.org/abs/2610.17833
/// [PHastR paper]: https://arxiv.org/abs/2610.17833
/// [`SignedFunc`]: crate::func::SignedFunc
/// [`PHunc`]: crate::func::PHunc
/// [constructors for `PHastR`]: crate::func::SignedFunc#supported-combinations
/// [lender]: crate::utils::lenders
/// [rayon]: https://docs.rs/rayon
/// [offline mode]: PHastRBuilder::offline
/// [ε-serde]: https://crates.io/crates/epserde
/// [`serde`]: https://crates.io/crates/serde
/// [number of bits of a seed]: PHastRBuilder::seed_bits
/// [expected bucket size]: PHastRBuilder::bucket_size
/// [hash seed]: PHastRBuilder::seed
/// [number of sweep chunks]: PHastRBuilder::sweep_chunks
/// [unaligned reads]: BitFieldVec::get_unaligned
/// [`try_new`]: PHastR::try_new
/// [`deserialize_eps`]: https://docs.rs/epserde/latest/epserde/deser/trait.Deserialize.html#tymethod.deserialize_eps
#[doc(alias = "mphf")]
#[doc(alias = "minimal")]
#[doc(alias = "perfect")]
#[derive(MemSize, MemDbg)]
#[cfg_attr(
    feature = "epserde",
    derive(epserde::Epserde),
    epserde(checkable, no_bit_scan, no_utf8_scan),
    epserde(phantom(K))
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PHastR<K: ?Sized, D = Box<[u8]>, P = Box<[LevelParams]>, R = Remap> {
    /// The seed used to compute signatures.
    pub(crate) seed: u64,
    /// The number of keys.
    num_keys: usize,
    /// The base-2 logarithm of the distance in bits between the offsets of
    /// two consecutive layouts (i.e., six minus the base-2 logarithm of
    /// the number of layouts).
    layout_shift: u32,
    /// Whether the shifts of the first level are those of the default
    /// parameters (see [`DEFAULT_LAYOUT_SHIFT`] and [`DEFAULT_SCALE`]), in
    /// which case queries use constants.
    default_shifts: bool,
    /// The scale of the first level plus one, if there are four layouts
    /// and the scale is at most three, in which case queries use constants
    /// even if the shifts are not the default ones; zero otherwise.
    fast_scale: u8,
    /// The parameters of the first level.
    params0: LevelParams,
    /// The seeds of the first level.
    seeds0: D,
    /// The parameters of the following levels.
    params: P,
    /// The seeds of the following levels, concatenated.
    seeds: D,
    /// The remapping, which maps the slots of the following levels to the
    /// holes of the first one.
    remap: R,
    // A function-pointer marker does not own K, so the auto traits depend
    // only on the other fields, and it works for unsized K
    _marker: std::marker::PhantomData<fn() -> K>,
}

// Clone and Debug are implemented by hand, as derived implementations would
// require K to implement them, too (e.g., str is not Clone)

impl<K: ?Sized, D: Clone, P: Clone, R: Clone> Clone for PHastR<K, D, P, R> {
    fn clone(&self) -> Self {
        Self {
            seed: self.seed,
            num_keys: self.num_keys,
            layout_shift: self.layout_shift,
            default_shifts: self.default_shifts,
            fast_scale: self.fast_scale,
            params0: self.params0,
            seeds0: self.seeds0.clone(),
            params: self.params.clone(),
            seeds: self.seeds.clone(),
            remap: self.remap.clone(),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<K: ?Sized, D: core::fmt::Debug, P: core::fmt::Debug, R: core::fmt::Debug> core::fmt::Debug
    for PHastR<K, D, P, R>
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PHastR")
            .field("seed", &self.seed)
            .field("num_keys", &self.num_keys)
            .field("layout_shift", &self.layout_shift)
            .field("default_shifts", &self.default_shifts)
            .field("fast_scale", &self.fast_scale)
            .field("params0", &self.params0)
            .field("seeds0", &self.seeds0)
            .field("params", &self.params)
            .field("seeds", &self.seeds)
            .field("remap", &self.remap)
            .finish()
    }
}

impl<K: ?Sized, D, P, R> PHastR<K, D, P, R> {
    /// Returns the number of keys.
    pub const fn len(&self) -> usize {
        self.num_keys
    }

    /// Returns `true` if the function contains no keys.
    pub const fn is_empty(&self) -> bool {
        self.num_keys == 0
    }

    /// Makes queries use the generic code, rather than the code with
    /// constant shifts used with four layouts (for benchmarking, so that
    /// structures with different numbers of layouts are queried by the
    /// same code).
    #[doc(hidden)]
    pub fn generic_queries(mut self) -> Self {
        self.default_shifts = false;
        self.fast_scale = 0;
        self
    }

    /// Returns the output of a key in the first level (see
    /// [`LevelParams::pos`]).
    ///
    /// With the default shifts we use constants, so that the compiler can
    /// fuse the scaling of the seed with the addition (the test is on a
    /// dedicated field because a test on the shifts themselves would be
    /// optimized away; queries in a loop perform it just once), and we
    /// extract the field of the layout with a load (see
    /// [`default_layout_field`]). We use constants also for the other scales
    /// that can be fused when there are four layouts (e.g., with 10-bit
    /// seeds and slices of length 2048), albeit in this case the test is not
    /// moved out of loops; for these scales, extracting the field with a
    /// load makes queries slower.
    ///
    /// The code of this method must stay small, or [`get`] might not be
    /// inlined in loops.
    ///
    /// [`get`]: Self::get
    #[inline(always)]
    fn pos0(&self, h: u64, lo: u64, seed: usize) -> usize {
        let lv = &self.params0;
        if self.default_shifts {
            return lv.pos_default(h, lo, seed);
        }
        match self.fast_scale {
            1 => lv.pos(h, lo, seed, DEFAULT_LAYOUT_SHIFT, 0),
            2 => lv.pos(h, lo, seed, DEFAULT_LAYOUT_SHIFT, 1),
            4 => lv.pos(h, lo, seed, DEFAULT_LAYOUT_SHIFT, 3),
            _ => lv.pos(h, lo, seed, self.layout_shift, lv.scale as u32),
        }
    }
}

impl<K: ?Sized, D, P: AsRef<[LevelParams]>, R> PHastR<K, D, P, R> {
    /// Returns the number of levels.
    pub fn num_levels(&self) -> usize {
        self.params.as_ref().len() + 1
    }
}

impl<
    K: ?Sized + ToSig<[u64; 1]>,
    D: SeedStore,
    P: AsRef<[LevelParams]>,
    R: SliceByValue<Value = usize>,
> PHastR<K, D, P, R>
{
    /// Returns the value associated with the given key.
    ///
    /// The returned value is in the range [0 . . *n*), where *n* is the
    /// number of keys, and different keys of the original set are mapped to
    /// different values. If the key was not in the original set, the result
    /// is arbitrary (but still in [0 . . *n*), unless the function is
    /// empty, in which case it is zero).
    #[inline(always)]
    pub fn get(&self, key: impl Borrow<K>) -> usize {
        // This is the body of get_by_sig, repeated on purpose: delegating to
        // it changes the code generated for the first-level path (in
        // particular, callers that are not loops save registers before the
        // lookup of the seed)
        let key = key.borrow();
        let h = K::to_sig(key, self.seed)[0];
        let p = h as u128 * self.params0.buckets as u128;
        // SAFETY: the upper half of the product is smaller than the number
        // of buckets, which is the number of seeds
        let s = unsafe { self.seeds0.get_seed((p >> 64) as usize) };
        if s != 0 {
            return self.pos0(h, p as u64, s);
        }
        self.get_slow(h, K::to_sig(key, self.seed ^ SECOND_HASH)[0])
    }

    /// Returns the value associated with the given key, given its signature
    /// (which must be `K::to_sig(key, self.seed)`), as [`get`] does.
    ///
    /// [`SignedFunc`] uses the signature also to compute the verification
    /// hash of the key.
    ///
    /// [`get`]: Self::get
    /// [`SignedFunc`]: crate::func::SignedFunc
    #[inline(always)]
    pub(crate) fn get_by_sig(&self, key: &K, sig: [u64; 1]) -> usize {
        let h = sig[0];
        let p = h as u128 * self.params0.buckets as u128;
        // SAFETY: the upper half of the product is smaller than the number
        // of buckets, which is the number of seeds
        let s = unsafe { self.seeds0.get_seed((p >> 64) as usize) };
        if s != 0 {
            return self.pos0(h, p as u64, s);
        }
        self.get_slow(h, K::to_sig(key, self.seed ^ SECOND_HASH)[0])
    }

    /// Returns the value associated with a key, given its signature for
    /// the first level and its second hash (i.e., `K::to_sig(key, self.seed)`
    /// and `K::to_sig(key, self.seed ^ SECOND_HASH)`), as [`get`] does.
    ///
    /// Constructions from a lender keep these two hashes for each key, so
    /// they can compute the output of a key without reading it again.
    ///
    /// [`get`]: Self::get
    #[cfg(feature = "rayon")]
    #[inline(always)]
    pub(crate) fn get_by_hashes(&self, h: u64, second: u64) -> usize {
        // This is the body of get_by_sig, with the second hash already
        // computed (see the comment in get)
        let p = h as u128 * self.params0.buckets as u128;
        // SAFETY: the upper half of the product is smaller than the number
        // of buckets, which is the number of seeds
        let s = unsafe { self.seeds0.get_seed((p >> 64) as usize) };
        if s != 0 {
            return self.pos0(h, p as u64, s);
        }
        self.get_slow(h, second)
    }

    /// Stores in `values` the values associated with the given keys.
    ///
    /// After the call, `values[i]` is equal to `self.get(&keys[i])` for each
    /// `i`, also for keys that were not in the original set. If the function
    /// does not fit in the cache, however, this method is much faster than
    /// calling [`get`] in a loop, as it prefetches memory. The gain grows with
    /// the number of keys: if possible, pass at least a few hundred keys.
    ///
    /// # Panics
    ///
    /// Panics if `keys` and `values` have different lengths.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # #[cfg(feature = "rayon")]
    /// # fn main() -> anyhow::Result<()> {
    /// # use sux::func::PHastR;
    /// # use dsi_progress_logger::no_logs;
    /// let keys: Vec<u64> = (0..100_000).collect();
    /// let phf = <PHastR<u64>>::try_par_new(&keys, no_logs![])?;
    ///
    /// let mut values = vec![0; 1000];
    /// phf.get_batch(&keys[..1000], &mut values);
    /// for (key, &value) in keys.iter().zip(&values) {
    ///     assert_eq!(value, phf.get(key));
    /// }
    /// # Ok(())
    /// # }
    /// # #[cfg(not(feature = "rayon"))]
    /// # fn main() {}
    /// ```
    ///
    /// # Implementation Notes
    ///
    /// Keys are processed in chunks: the signatures of the keys of a chunk
    /// are computed, and their seeds prefetched, before computing the values
    /// of the previous chunk, so only the first chunk waits for memory. Keys
    /// bumped from the first level are set aside, without branches depending
    /// on the seeds, and handled together, prefetching their seeds for the
    /// second level.
    ///
    /// [`get`]: Self::get
    #[inline]
    pub fn get_batch(&self, keys: &[impl Borrow<K>], values: &mut [usize]) {
        self.get_batch_with::<BATCH_CHUNK>(keys, values);
    }

    /// Like [`get_batch`], but processes `C` keys at a time.
    ///
    /// It is public just to make it possible to benchmark the size of chunks.
    ///
    /// [`get_batch`]: Self::get_batch
    #[doc(hidden)]
    #[inline]
    pub fn get_batch_with<const C: usize>(&self, keys: &[impl Borrow<K>], values: &mut [usize]) {
        const { assert!(C > 0) };
        let n = keys.len();
        assert_eq!(
            n,
            values.len(),
            "the number of keys and the number of values must be the same"
        );

        // Computes the signatures of the chunk of keys starting at the given
        // index, and prefetches their seeds
        let load = |start: usize, sigs: &mut [u64; C]| {
            let chunk = &keys[start.min(n)..(start + C).min(n)];
            for (key, sig) in chunk.iter().zip(sigs) {
                let h = K::to_sig(key.borrow(), self.seed)[0];
                self.seeds0
                    .prefetch_seed(mul_hi(h, self.params0.buckets) as usize);
                *sig = h;
            }
        };

        // The signatures of the current chunk and of the next one
        let (mut curr, mut next) = (&mut [0; C], &mut [0; C]);
        // The indices and the signatures of the bumped keys still to be
        // handled: they are less than C at the start of a chunk, which adds
        // at most C of them
        let mut bumped = [[(0, 0); C]; 2];
        let bumped = bumped.as_flattened_mut();
        let mut num_bumped = 0;

        load(0, curr);
        for start in (0..n).step_by(C) {
            load(start + C, next);
            let chunk = &mut values[start..(start + C).min(n)];
            for (i, (value, &h)) in chunk.iter_mut().zip(&*curr).enumerate() {
                let p = h as u128 * self.params0.buckets as u128;
                // SAFETY: the upper half of the product is smaller than the
                // number of buckets, which is the number of seeds
                let s = unsafe { self.seeds0.get_seed((p >> 64) as usize) };
                // If the key is bumped this is an arbitrary value, which will
                // be overwritten
                *value = self.pos0(h, p as u64, s);
                // SAFETY: num_bumped is less than C at the start of a chunk,
                // and it has been incremented at most i < C times
                unsafe { *bumped.get_unchecked_mut(num_bumped) = (start + i, h) };
                num_bumped += (s == 0) as usize;
            }
            if num_bumped >= C {
                let (full, rest) = bumped[..num_bumped].split_at_mut(C);
                self.get_batch_slow::<C>(keys, values, full);
                full[..rest.len()].copy_from_slice(rest);
                num_bumped -= C;
            }
            std::mem::swap(&mut curr, &mut next);
        }
        self.get_batch_slow::<C>(keys, values, &bumped[..num_bumped]);
    }

    /// Handles at most `C` keys bumped from the first level, given their
    /// indices and their signatures for the first level, storing their
    /// values.
    #[inline(never)]
    fn get_batch_slow<const C: usize>(
        &self,
        keys: &[impl Borrow<K>],
        values: &mut [usize],
        bumped: &[(usize, u64)],
    ) {
        let Some(lv) = self.params.as_ref().first() else {
            // Only keys outside the original set can reach this point
            for &(i, _) in bumped {
                values[i] = 0;
            }
            return;
        };
        // The second hashes and the signatures for the second level
        let mut hashes = [(0, 0); C];
        for (&(i, h), hash) in bumped.iter().zip(&mut hashes) {
            let second = K::to_sig(keys[i].borrow(), self.seed ^ SECOND_HASH)[0];
            let h = level_sig(h, second, lv.salt);
            self.seeds
                .prefetch_seed(lv.first_seed as usize + mul_hi(h, lv.buckets) as usize);
            *hash = (second, h);
        }
        for (&(i, h0), &(second, h)) in bumped.iter().zip(&hashes) {
            let p = h as u128 * lv.buckets as u128;
            // SAFETY: the seeds of the level are stored consecutively
            let s = unsafe {
                self.seeds
                    .get_seed(lv.first_seed as usize + (p >> 64) as usize)
            };
            values[i] = if s != 0 {
                let pos = lv.pos(h, p as u64, s, self.layout_shift, lv.scale as u32);
                // SAFETY: by construction, the remapping sequence contains
                // one entry for each output of each level after the first
                unsafe { self.remap.get_value_unchecked(lv.offset as usize + pos) }
            } else {
                // Very few keys are bumped also from the second level
                self.get_slow(h0, second)
            };
        }
    }

    /// Returns whether the given key is bumped from the first level (for
    /// benchmarking).
    #[doc(hidden)]
    pub fn is_bumped(&self, key: impl Borrow<K>) -> bool {
        let h = K::to_sig(key.borrow(), self.seed)[0];
        // SAFETY: mul_hi(h, buckets) < buckets, which is the number of seeds
        unsafe {
            self.seeds0
                .get_seed(mul_hi(h, self.params0.buckets) as usize)
                == 0
        }
    }

    /// Handles keys bumped from the first level, given the signature for
    /// the first level and the second hash of the key (see [`level_sig`]).
    #[cold]
    #[inline(never)]
    fn get_slow(&self, h: u64, second: u64) -> usize {
        for lv in self.params.as_ref() {
            let h = level_sig(h, second, lv.salt);
            let p = h as u128 * lv.buckets as u128;
            // SAFETY: the seeds of the level are stored consecutively
            let s = unsafe {
                self.seeds
                    .get_seed(lv.first_seed as usize + (p >> 64) as usize)
            };
            if s != 0 {
                let pos = lv.pos(h, p as u64, s, self.layout_shift, lv.scale as u32);
                // SAFETY: by construction, the remapping sequence contains
                // one entry for each output of each level after the first
                return unsafe { self.remap.get_value_unchecked(lv.offset as usize + pos) };
            }
        }
        // Only keys outside the original set can reach this point
        0
    }
}

// ── Constructors ────────────────────────────────────────────────────

impl<K: ?Sized + ToSig<[u64; 1]>, D: SeedStoreBuild + MemSize + FlatType> PHastR<K, D> {
    /// Builds a [`PHastR`] from keys using default [`PHastRBuilder`]
    /// settings.
    ///
    /// This is a convenience wrapper around [`try_new_with_builder`] with
    /// `PHastRBuilder::default()`.
    ///
    /// If you have a slice of keys, [`try_par_new`] computes their
    /// signatures in parallel for faster construction.
    ///
    /// * `keys` - a [`FallibleLender`] returning the keys, which is read just
    ///   once. The [`lenders`] module provides easy ways to build such
    ///   lenders.
    ///
    /// * `pl` - a progress logger, which logs the parameters and the phases
    ///   of the construction.
    ///
    /// # Errors
    ///
    /// Returns an error if there are duplicate keys, if the lender returns
    /// an error, or if there are too many keys for the platform.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # fn main() -> anyhow::Result<()> {
    /// # use sux::func::PHastR;
    /// # use dsi_progress_logger::no_logs;
    /// # use sux::utils::FromCloneableIntoIterator;
    /// let phf = <PHastR<usize>>::try_new(
    ///     FromCloneableIntoIterator::new(0..100_000),
    ///     no_logs![],
    /// )?;
    ///
    /// let mut seen = vec![false; phf.len()];
    /// for key in 0..100_000_usize {
    ///     let v = phf.get(key);
    ///     assert!(!seen[v]);
    ///     seen[v] = true;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [`try_new_with_builder`]: Self::try_new_with_builder
    /// [`try_par_new`]: Self::try_par_new
    /// [`lenders`]: crate::utils::lenders
    pub fn try_new<B: ?Sized + Borrow<K>>(
        keys: impl FallibleLender<Error: Error + Send + Sync + 'static>
        + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
        pl: &mut impl ProgressLog,
    ) -> Result<Self> {
        Self::try_new_with_builder(keys, PHastRBuilder::default(), pl)
    }

    /// Builds a [`PHastR`] from keys using the given [`PHastRBuilder`]
    /// configuration.
    ///
    /// The builder controls construction parameters such as the [number of
    /// bits of a seed], the [slice length], the [expected bucket size], and
    /// [offline mode].
    ///
    /// The two signatures of each key are kept in memory, or on disk in
    /// offline mode, as a record of sixteen bytes (see [`PHastR`] for the
    /// memory used). The function is identical to that built by
    /// [`try_par_new_with_builder`] with the same builder (apart from offline
    /// mode, which that constructor does not support), provided that the
    /// current [rayon] pool has the same number of threads, or that the
    /// builder sets the [number of sweep chunks].
    ///
    /// * `keys` - a [`FallibleLender`] returning the keys, which is read just
    ///   once. The [`lenders`] module provides easy ways to build such
    ///   lenders: for example, a [`LineLender`] reads the keys from a file.
    ///
    /// * `builder` - the configuration of the construction.
    ///
    /// * `pl` - a progress logger, which logs the parameters and the phases
    ///   of the construction.
    ///
    /// # Errors
    ///
    /// Returns an error if the parameters of the builder are not valid, if
    /// there are duplicate keys, if the lender returns an error, if an I/O
    /// error occurs in offline mode, if there are too many keys for the
    /// platform, or if construction fails with the given parameters (which
    /// can happen only with very few bits per seed, very short slices, or
    /// very large buckets).
    ///
    /// # Examples
    ///
    /// ```rust
    /// # fn main() -> anyhow::Result<()> {
    /// # use sux::func::{PHastR, PHastRBuilder};
    /// # use dsi_progress_logger::no_logs;
    /// # use sux::utils::FromCloneableIntoIterator;
    /// let phf = <PHastR<usize>>::try_new_with_builder(
    ///     FromCloneableIntoIterator::new(0..100_000),
    ///     PHastRBuilder::default().offline(true),
    ///     no_logs![],
    /// )?;
    ///
    /// let mut seen = vec![false; phf.len()];
    /// for key in 0..100_000_usize {
    ///     let v = phf.get(key);
    ///     assert!(!seen[v]);
    ///     seen[v] = true;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [number of bits of a seed]: PHastRBuilder::seed_bits
    /// [slice length]: PHastRBuilder::log2_slice_len
    /// [expected bucket size]: PHastRBuilder::bucket_size
    /// [offline mode]: PHastRBuilder::offline
    /// [`try_par_new_with_builder`]: Self::try_par_new_with_builder
    /// [rayon]: https://docs.rs/rayon
    /// [number of sweep chunks]: PHastRBuilder::sweep_chunks
    /// [`lenders`]: crate::utils::lenders
    /// [`LineLender`]: crate::utils::LineLender
    pub fn try_new_with_builder<B: ?Sized + Borrow<K>>(
        keys: impl FallibleLender<Error: Error + Send + Sync + 'static>
        + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
        builder: PHastRBuilder,
        pl: &mut impl ProgressLog,
    ) -> Result<Self> {
        builder.try_build_from_lender(keys, pl)
    }

    /// Builds a [`PHastR`] from a slice of keys, computing their signatures
    /// in parallel, using default [`PHastRBuilder`] settings.
    ///
    /// This is a convenience wrapper around [`try_par_new_with_builder`]
    /// with `PHastRBuilder::default()`.
    ///
    /// If keys are produced sequentially (e.g., from a file), use
    /// [`try_new`] instead.
    ///
    /// * `keys` - the keys.
    ///
    /// * `pl` - a progress logger, which logs the parameters and the phases
    ///   of the construction.
    ///
    /// # Errors
    ///
    /// Returns an error if there are duplicate keys, or if there are too many
    /// keys for the platform.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # fn main() -> anyhow::Result<()> {
    /// # use sux::func::PHastR;
    /// # use dsi_progress_logger::no_logs;
    /// let keys: Vec<u64> = (0..100_000).collect();
    /// let phf = <PHastR<u64>>::try_par_new(&keys, no_logs![])?;
    ///
    /// let mut seen = vec![false; keys.len()];
    /// for key in &keys {
    ///     let v = phf.get(key);
    ///     assert!(!seen[v]);
    ///     seen[v] = true;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [`try_par_new_with_builder`]: Self::try_par_new_with_builder
    /// [`try_new`]: Self::try_new
    pub fn try_par_new(keys: &[impl Borrow<K> + Sync], pl: &mut impl ProgressLog) -> Result<Self>
    where
        K: Sync,
    {
        Self::try_par_new_with_builder(keys, PHastRBuilder::default(), pl)
    }

    /// Builds a [`PHastR`] from a slice of keys, computing their signatures
    /// in parallel, using the given [`PHastRBuilder`] configuration.
    ///
    /// The builder controls construction parameters such as the [number of
    /// bits of a seed], the [slice length], and the [expected bucket size];
    /// [offline mode] is not supported, and an error is returned if it is
    /// set.
    ///
    /// The signatures of the keys are kept in memory, together with a byte
    /// per key recording their part, and the keys bumped from the first level
    /// are hashed again: construction needs about 10 bytes per key besides
    /// the keys with one thread, and about 12 with eight threads.
    ///
    /// If keys are produced sequentially (e.g., from a file), use
    /// [`try_new_with_builder`] instead.
    ///
    /// * `keys` - the keys.
    ///
    /// * `builder` - the configuration of the construction.
    ///
    /// * `pl` - a progress logger, which logs the parameters and the phases
    ///   of the construction.
    ///
    /// # Errors
    ///
    /// Returns an error if the parameters of the builder are not valid (in
    /// particular, if offline mode is set), if there are duplicate keys, if
    /// there are too many keys for the platform, or if construction fails
    /// with the given parameters (which can happen only with very few bits
    /// per seed, very short slices, or very large buckets).
    ///
    /// # Examples
    ///
    /// ```rust
    /// # fn main() -> anyhow::Result<()> {
    /// # use sux::func::{PHastR, PHastRBuilder};
    /// # use sux::bits::BitFieldVec;
    /// # use sux::traits::TryIntoUnaligned;
    /// # use dsi_progress_logger::no_logs;
    /// let keys: Vec<u64> = (0..100_000).collect();
    /// // 10-bit seeds (see "Changing the defaults" in the documentation of
    /// // PHastR)
    /// type Phf = PHastR<u64, BitFieldVec<Box<[usize]>>>;
    /// let phf = Phf::try_par_new_with_builder(
    ///     &keys,
    ///     PHastRBuilder::default()
    ///         .seed_bits(10)
    ///         .log2_slice_len(11)
    ///         .bucket_size(5.75),
    ///     no_logs![],
    /// )?;
    /// // Faster queries using unaligned reads
    /// let phf = phf.try_into_unaligned()?;
    ///
    /// let mut seen = vec![false; keys.len()];
    /// for key in &keys {
    ///     let v = phf.get(key);
    ///     assert!(!seen[v]);
    ///     seen[v] = true;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [number of bits of a seed]: PHastRBuilder::seed_bits
    /// [slice length]: PHastRBuilder::log2_slice_len
    /// [expected bucket size]: PHastRBuilder::bucket_size
    /// [offline mode]: PHastRBuilder::offline
    /// [`try_new_with_builder`]: Self::try_new_with_builder
    pub fn try_par_new_with_builder(
        keys: &[impl Borrow<K> + Sync],
        builder: PHastRBuilder,
        pl: &mut impl ProgressLog,
    ) -> Result<Self>
    where
        K: Sync,
    {
        builder.try_build_from_slice(keys, pl)
    }
}

// ── Aligned ↔ Unaligned conversions ─────────────────────────────────

/// Converts the seed storage and the remapping sequence to [unaligned
/// reads]; this is useful mainly for seeds stored in a [`BitFieldVec`], as
/// slices of bytes are left unchanged, and the remapping sequence is
/// accessed only for keys bumped from the first level.
///
/// The seed storage must implement [`SeedStoreBuild`], whose safety
/// contract guarantees that the converted storage contains the same seeds.
///
/// [unaligned reads]: BitFieldVec::get_unaligned
impl<K: ?Sized, D: SeedStoreBuild + TryIntoUnaligned, P, R: TryIntoUnaligned> TryIntoUnaligned
    for PHastR<K, D, P, R>
{
    type Unaligned = PHastR<K, Unaligned<D>, P, Unaligned<R>>;

    fn try_into_unaligned(self) -> Result<Self::Unaligned, UnalignedConversionError> {
        Ok(PHastR {
            seed: self.seed,
            num_keys: self.num_keys,
            layout_shift: self.layout_shift,
            default_shifts: self.default_shifts,
            fast_scale: self.fast_scale,
            params0: self.params0,
            seeds0: self.seeds0.try_into_unaligned()?,
            params: self.params,
            seeds: self.seeds.try_into_unaligned()?,
            remap: self.remap.try_into_unaligned()?,
            _marker: std::marker::PhantomData,
        })
    }
}

/// Converts back a function using [unaligned reads].
///
/// The seed storage must implement [`SeedStoreBuild`], whose safety
/// contract guarantees that the storage obtained by conversion contains the
/// same seeds.
///
/// [unaligned reads]: BitFieldVec::get_unaligned
impl<K: ?Sized, D: SeedStoreBuild + TryIntoUnaligned + From<Unaligned<D>>, P>
    From<Unaligned<PHastR<K, D, P, Remap>>> for PHastR<K, D, P, Remap>
{
    fn from(f: Unaligned<PHastR<K, D, P, Remap>>) -> Self {
        PHastR {
            seed: f.seed,
            num_keys: f.num_keys,
            layout_shift: f.layout_shift,
            default_shifts: f.default_shifts,
            fast_scale: f.fast_scale,
            params0: f.params0,
            seeds0: f.seeds0.into(),
            params: f.params,
            seeds: f.seeds.into(),
            remap: f.remap.into(),
            _marker: std::marker::PhantomData,
        }
    }
}
