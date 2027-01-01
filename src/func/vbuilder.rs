/*
 * SPDX-FileCopyrightText: 2025 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#![allow(clippy::type_complexity)]
#![allow(clippy::too_many_arguments)]

use crate::bits::*;
use crate::func::{shard_edge::ShardEdge, *};
use crate::traits::bit_field_slice::{BitFieldSlice, BitFieldSliceMut};
use crate::traits::{BitVecOpsMut, Word};
use crate::utils::*;
use core::error::Error;
use derive_setters::*;
use dsi_progress_logger::*;
use lender::FallibleLending;
use mem_dbg::{FlatType, MemSize, SizeFlags};
use num_primitive::PrimitiveNumber;
use rand::rngs::SmallRng;
use rand::{Rng, RngExt, SeedableRng};
use rayon::iter::ParallelIterator;
use rayon::slice::ParallelSlice;
use rdst::*;
use std::any::TypeId;
use std::borrow::Borrow;
use std::marker::PhantomData;
use std::ops::{BitXor, BitXorAssign};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use sync_cell_slice::SyncSlice;
use thread_priority::ThreadPriority;
use value_traits::slices::{SliceByValue, SliceByValueMut};

use super::shard_edge::{FuseAug3Shards, LOG2_MAX_SHARDS};

/// Returns the default maximum number of threads: `min(16, available_parallelism)`.
fn default_max_num_threads() -> usize {
    std::thread::available_parallelism()
        .map(|p| p.get().min(16))
        .unwrap_or(1)
}

/// After this number of keys we check for duplicate local signatures:
/// in the case of filters we remove them, in the case of functions the
/// construction attempt fails.
#[cfg(target_pointer_width = "64")]
const MAX_NO_LOCAL_SIG_CHECK: usize = 1 << 33;
#[cfg(not(target_pointer_width = "64"))]
const MAX_NO_LOCAL_SIG_CHECK: usize = usize::MAX;

/// A builder for static functions, static filters, and the structures based
/// on them.
///
/// A [`VBuilder`] holds the construction parameters of [`VFunc`], [`VFunc2`],
/// [`CompVFunc`], [`VFilter`], [`LcpMmphfInt`], [`LcpMmphf`],
/// [`Lcp2MmphfInt`], [`Lcp2Mmphf`], and of the [`SignedFunc`] wrappers around
/// them. You pass it to the `*_with_builder` constructors of these structures
/// (e.g., [`VFunc::try_new_with_builder`] or
/// [`VFunc::try_par_new_with_builder`]); the other constructors use
/// [`VBuilder::default()`].
///
/// The setters are:
///
/// - [`offline`]: stores signatures and values in on-disk buckets instead of
///   core memory; only sequential constructors support this option;
/// - [`temp_dir`]: the directory of the on-disk buckets of offline mode;
/// - [`eps`]: the target relative space loss due to ε-cost sharding;
/// - [`retry_prob`]: the maximum probability that a construction attempt must
///   be retried;
/// - [`low_mem`]: forces the low-memory (`true`) or the high-memory (`false`)
///   peeler; by default, the builder chooses depending on the number of
///   threads and shards;
/// - [`check_dups`]: checks explicitly for duplicate keys;
/// - [`seed`]: the seed of the generator of the hashing seeds;
/// - [`max_num_threads`]: the maximum number of threads;
/// - [`expected_num_keys`]: an estimate of the number of keys, which speeds up
///   the construction;
/// - [`log2_buckets`]: the base-2 logarithm of the number of buckets of the
///   [`SigStore`].
///
/// # Examples
///
/// ```rust
/// # #[cfg(feature = "rayon")]
/// # fn main() -> anyhow::Result<()> {
/// # use sux::func::{VBuilder, VFunc};
/// # use sux::bits::BitFieldVec;
/// # use dsi_progress_logger::no_logs;
/// # use sux::utils::FromCloneableIntoIterator;
/// let n = 1000;
/// let func = <VFunc<usize, BitFieldVec<Box<[usize]>>>>::try_new_with_builder(
///     FromCloneableIntoIterator::new(0..n),
///     FromCloneableIntoIterator::new(0..n),
///     VBuilder::default()
///         .offline(true)
///         .expected_num_keys(n)
///         .max_num_threads(4),
///     no_logs![],
/// )?;
///
/// for i in 0..n {
///     assert_eq!(func.get(i), i);
/// }
/// # Ok(())
/// # }
/// # #[cfg(not(feature = "rayon"))]
/// # fn main() {}
/// ```
///
/// # Implementation details
///
/// Initially, keys are scanned, turned into signatures, and stored in a
/// [`SigStore`] (in core memory or, in [offline] mode, in on-disk buckets),
/// possibly together with associated values. Sequential constructors take
/// [`FallibleRewindableLender`]s, as the construction might fail and keys
/// might be scanned again; parallel constructors take slices and compute the
/// signatures in parallel.
///
/// Once signatures have been computed, each parallel thread will process a
/// shard of the signature/value pairs. For very large key sets shards will be
/// significantly smaller than the number of keys, so the memory usage, in
/// particular in offline mode, can be significantly reduced. Note that using
/// too many threads might actually be harmful due to memory contention.
///
/// The generic parameters are explained in the [`VFunc`] documentation.
///
/// [`offline`]: VBuilder::offline
/// [offline]: VBuilder::offline
/// [`temp_dir`]: VBuilder::temp_dir
/// [`eps`]: VBuilder::eps
/// [`retry_prob`]: VBuilder::retry_prob
/// [`low_mem`]: VBuilder::low_mem
/// [`check_dups`]: VBuilder::check_dups
/// [`seed`]: VBuilder::seed
/// [`max_num_threads`]: VBuilder::max_num_threads
/// [`expected_num_keys`]: VBuilder::expected_num_keys
/// [`log2_buckets`]: VBuilder::log2_buckets
/// [`VFilter`]: crate::dict::VFilter
#[derive(Setters, Debug)]
#[setters(generate = false)]
pub struct VBuilder<D, S = [u64; 2], E = FuseAug3Shards> {
    /// The expected number of keys.
    ///
    /// While this setter is optional, setting this value to a reasonable bound
    /// on the actual number of keys will significantly speed up the
    /// construction.
    ///
    /// If this value is larger than
    /// [`MAX_LOCAL_SIG_FUNC_KEYS`](crate::func::shard_edge::MAX_LOCAL_SIG_FUNC_KEYS),
    /// the construction of a function using local signatures shorter than
    /// the signatures fails immediately, before computing signatures.
    #[setters(generate = true, strip_option)]
    expected_num_keys: Option<usize>,

    /// Overrides the value used to size the sharding step.
    ///
    /// Normally [`set_up_shards`](ShardEdge::set_up_shards) is called
    /// with the number of keys, which is correct for a construction
    /// where each key produces exactly one hyperedge (VFunc). When
    /// each key produces *multiple* hyperedges (as in
    /// [`CompVFunc`], where each key's
    /// Huffman-encoded value contributes one edge per codeword bit),
    /// the graph actually has ≈ entropy × num_keys equations.
    /// Sizing the shards for the smaller key count leaves every
    /// shard oversized relative to the sharding strategy's intent.
    ///
    /// If this field is `Some(n)`, `n` is passed to
    /// [`set_up_shards`](ShardEdge::set_up_shards) instead of the
    /// runtime key count. CompVFunc sets this to the total edge
    /// count after building the Huffman coder.
    pub(crate) shard_size_hint: Option<usize>,

    /// The maximum number of parallel threads to use for both the population
    /// and solve phases. The default is `min(16, available_parallelism)`.
    #[setters(generate = true)]
    pub(crate) max_num_threads: usize,

    /// Uses disk-based buckets to reduce core memory usage at construction
    /// time. Only the sequential constructors honor this; the parallel
    /// constructors return an error if it is set.
    #[setters(generate = true)]
    offline: bool,

    /// The directory in which [offline] mode creates the directory of its
    /// buckets.
    ///
    /// By default, the default temporary directory (see
    /// [`tempfile::env::temp_dir`]; on Unix, the directory specified by the
    /// environment variable `TMPDIR`, if set). Libraries should use this
    /// setting to let their users choose where temporary files are written,
    /// as the default temporary directory can be changed only process-wide.
    ///
    /// [offline]: Self::offline
    #[setters(generate = true, strip_option, into)]
    temp_dir: Option<PathBuf>,

    /// Checks for duplicate signatures.
    ///
    /// This is not necessary in general, but if you suspect you might be
    /// feeding duplicate keys, you can enable this check: construction will
    /// then fail with [`BuildError::DuplicateKey`].
    ///
    /// Duplicate keys make a shard unsolvable with every seed. Thus, if this
    /// check is disabled, it is enabled anyway after three consecutive
    /// unsolvable shards (twenty when using augmented peeling, which fails
    /// often by design).
    #[setters(generate = true)]
    check_dups: bool,

    /// Always uses the low-memory peeling visit (true) or the high-memory
    /// peeling visit (false). The former is slightly slower, but it uses much
    /// less memory. Normally [`VBuilder`] uses high-mem and switches to low-mem
    /// if there are more than three threads and more than two shards.
    #[setters(generate = true, strip_option)]
    pub(crate) low_mem: Option<bool>,

    /// The seed for the random number generator.
    #[setters(generate = true)]
    seed: u64,

    /// The base-2 logarithm of buckets of the [`SigStore`]. The default is 8.
    /// This value is automatically overridden, even if set, if you provide an
    /// [expected number of keys].
    ///
    /// [expected number of keys]: VBuilder::expected_num_keys
    #[setters(generate = true, strip_option)]
    log2_buckets: u32,

    /// The target relative space loss due to [ε-cost sharding].
    ///
    /// The value must lie in the open interval (0 . . 1); constructors return an
    /// error otherwise.
    ///
    /// The default is 0.001. Setting a larger target, for example, 0.01, will
    /// increase the space overhead due to sharding, but will provide in general
    /// finer shards. This might not always happen, however, because the ε-cost
    /// bound is just one of the bounds concurring in limiting the amount of
    /// sharding for a specific [`ShardEdge`]. For example, increasing the
    /// target to 0.01 will provide very fine sharding using `Mwhc3Shards`
    /// shard/edge logic, activated by the `mwhc` feature, but will affect only
    /// slightly [`FuseAug3Shards`] or [`FuseAug3FullSigs`].
    ///
    /// [`FuseAug3FullSigs`]: crate::func::shard_edge::FuseAug3FullSigs
    ///
    /// [ε-cost sharding]: https://arxiv.org/abs/2503.18397
    #[setters(generate = true, strip_option)]
    pub(crate) eps: f64,

    /// The maximum probability that a construction attempt must be retried.
    ///
    /// An attempt fails, and must be repeated with a different seed, if two
    /// keys have the same local signature, or if the graph of some shard is
    /// not solvable, usually because it contains two identical hyperedges or
    /// because it is too dense. The number of shards and the size of the
    /// graphs are chosen so that the estimated probability of a failure is at
    /// most this value. With a few hundred keys the estimate is less accurate,
    /// and the actual probability can be higher (e.g., 37% instead of 30%).
    ///
    /// A smaller value makes retries less frequent, but it can increase space
    /// usage, in particular on small key sets, and on large key sets it can
    /// reduce the number of shards. If the value cannot be attained, the
    /// construction proceeds with a larger probability of a retry: this
    /// happens, in particular, with functions so large that duplicate local
    /// signatures are likely (see
    /// [`MAX_LOCAL_SIG_FUNC_KEYS`](crate::func::shard_edge::MAX_LOCAL_SIG_FUNC_KEYS)),
    /// in which case the builder logs a warning.
    ///
    /// The value must lie in the half-open interval (0 . . 1]; constructors
    /// return an error otherwise. Values larger than 1/2 are treated as 1/2
    /// when choosing the size of fuse graphs.
    ///
    /// The default depends on the shard/edge logic and on the number of keys
    /// (see [`ShardEdge::default_retry_prob`]): it is 0.05, except for logics
    /// using augmented peeling, which use 0.3 up to 2 · 10⁷ keys.
    #[setters(generate = true, strip_option)]
    pub(crate) retry_prob: Option<f64>,

    /// The edge generator.
    pub(crate) shard_edge: E,
    /// The number of keys.
    pub(crate) num_keys: usize,
    /// The ratio between the number of vertices and the number of edges
    /// (i.e., between the number of variables and the number of equations).
    pub(crate) c: f64,
    /// Whether we should solve shards by augmented peeling (see
    /// [`ShardEdge::set_up_graphs`]).
    pub(crate) aug: bool,
    /// The number of threads to use.
    pub(crate) num_threads: usize,
    /// Fast-stop for failed attempts.
    pub(crate) failed: AtomicBool,
    #[doc(hidden)]
    _marker: PhantomData<(D, S)>,
}

impl<D, S, E: Default> Default for VBuilder<D, S, E> {
    fn default() -> Self {
        Self {
            expected_num_keys: None,
            shard_size_hint: None,
            max_num_threads: default_max_num_threads(),
            offline: false,
            temp_dir: None,
            check_dups: false,
            low_mem: None,
            seed: 0,
            log2_buckets: 8,
            eps: 0.001,
            retry_prob: None,
            shard_edge: E::default(),
            num_keys: 0,
            c: 0.0,
            aug: false,
            num_threads: 0,
            failed: AtomicBool::new(false),
            _marker: PhantomData,
        }
    }
}

impl<D: BitFieldSlice<Value: Word + BinSafe> + Send + Sync, S: Sig, E: ShardEdge<S, 3>>
    VBuilder<D, S, E>
{
    /// Copies behavioral configuration from another builder into `self`,
    /// regardless of the other builder's type parameters.
    ///
    /// The copied fields are: [`max_num_threads`], [`offline`],
    /// [`temp_dir`], [`check_dups`], [`low_mem`], [`eps`], and
    /// [`retry_prob`].
    /// Data-dependent fields
    /// ([`expected_num_keys`], [`seed`], [`log2_buckets`]) and internal
    /// construction state are left at their defaults.
    ///
    /// [`max_num_threads`]: Self::max_num_threads
    /// [`offline`]: Self::offline
    /// [`temp_dir`]: Self::temp_dir
    /// [`check_dups`]: Self::check_dups
    /// [`low_mem`]: Self::low_mem
    /// [`eps`]: Self::eps
    /// [`retry_prob`]: Self::retry_prob
    /// [`expected_num_keys`]: Self::expected_num_keys
    /// [`seed`]: Self::seed
    /// [`log2_buckets`]: Self::log2_buckets
    pub fn set_from<D2, S2, E2>(mut self, other: &VBuilder<D2, S2, E2>) -> Self {
        self.max_num_threads = other.max_num_threads;
        self.offline = other.offline;
        self.temp_dir = other.temp_dir.clone();
        self.check_dups = other.check_dups;
        self.low_mem = other.low_mem;
        self.eps = other.eps;
        self.retry_prob = other.retry_prob;
        self
    }
}

/// Fatal build errors.
#[derive(thiserror::Error, Debug)]
pub enum BuildError {
    /// A duplicate key was detected with high probability (multiple
    /// construction attempts with different seeds found duplicate 128-bit
    /// signatures).
    #[error("Duplicate key")]
    DuplicateKey,
    /// Multiple construction attempts found duplicate local signatures, or a
    /// function with more than
    /// [`MAX_LOCAL_SIG_FUNC_KEYS`](crate::func::shard_edge::MAX_LOCAL_SIG_FUNC_KEYS)
    /// keys was requested using local signatures shorter than the signatures
    /// (e.g., using the default [`FuseAug3Shards`]). In both cases, the remedy
    /// is to use full signatures, e.g., by using
    /// [`FuseAug3FullSigs`](crate::func::shard_edge::FuseAug3FullSigs), or
    /// [`Fuse3FullSigs`](crate::func::shard_edge::Fuse3FullSigs) for a
    /// [`CompVFunc`].
    #[error(
        "Duplicate local signatures found or too likely: use full signatures (FuseAug3FullSigs, or Fuse3FullSigs for CompVFunc)"
    )]
    DuplicateLocalSignatures,
    /// The largest shard was too large with respect to the average shard
    /// size on 100 construction attempts; a larger [ε](VBuilder::eps) might
    /// help.
    #[error("Max shard too big after multiple attempts: try a larger eps")]
    MaxShardTooBig,
    /// A shard was unsolvable on 100 construction attempts (1000 when using
    /// augmented peeling).
    #[error("Unsolvable shard after multiple attempts")]
    UnsolvableShard,
    /// The number of values is different from the number of keys.
    ///
    /// Slice-based constructors compare the lengths exactly. Lender-based
    /// constructors detect the mismatch lazily, so the reported counts might
    /// be lower bounds; moreover, they detect only a values lender that is
    /// exhausted before the keys: by contract, a values lender may return
    /// more values than keys (in particular, it may be infinite), and the
    /// extra values are ignored.
    #[error("Mismatch between number of keys ({num_keys}) and number of values ({num_values})")]
    MismatchedKeysAndValues {
        /// The number of keys.
        num_keys: usize,
        /// The number of values.
        num_values: usize,
    },
}

/// Transient error during the build, leading to trying with a different seed.
#[derive(thiserror::Error, Debug)]
pub(crate) enum SolveError {
    /// A duplicate signature was detected.
    #[error("Duplicate signature")]
    DuplicateSignature,
    /// A duplicate local signature was detected.
    #[error("Duplicate local signature")]
    DuplicateLocalSignature,
    /// The maximum shard is too big relative to the average shard.
    #[error("Max shard too big")]
    MaxShardTooBig,
    /// A shard cannot be solved.
    #[error("Unsolvable shard")]
    UnsolvableShard,
}

/// Returns [`BuildError::MismatchedKeysAndValues`] if the number of keys
/// and the number of values of a slice-based constructor differ.
pub(crate) fn check_num_values(num_keys: usize, num_values: usize) -> anyhow::Result<()> {
    if num_keys != num_values {
        return Err(BuildError::MismatchedKeysAndValues {
            num_keys,
            num_values,
        }
        .into());
    }
    Ok(())
}

/// Returns `true` when the largest shard deviates pathologically from the
/// target ε-cost. All build paths use this predicate so their acceptance
/// thresholds cannot drift apart.
///
/// The size of a shard is its number of edges, that is, its number of keys,
/// unless keys have several edges. In that case `clump` is the ratio between
/// the sum of the squares of the number of edges of each key and the overall
/// number of edges; otherwise, it is one.
///
/// The tolerance is the maximum of the ε-cost term `5·eps` times the average
/// shard size and the statistical term `2.5·√(clump·avg·ln S)`, which covers
/// the natural fluctuation of the maximum of `S` shard sizes (about
/// `√(2·clump·avg·ln S)` above the average): all edges of a key are in the
/// same shard, so the variance of the size of a shard is about `clump·avg`.
pub(crate) fn max_shard_too_big(
    max_shard: usize,
    num_edges: usize,
    num_shards: usize,
    clump: f64,
    eps: f64,
) -> bool {
    // f64 comparison; the usize->f64 precision loss is irrelevant at
    // these magnitudes and matches the surrounding cost model.
    let avg = num_edges as f64 / num_shards as f64;
    let tolerance =
        (5.0 * eps * avg).max(2.5 * (clump * avg * (num_shards as f64).ln().max(1.0)).sqrt());
    max_shard as f64 > avg + tolerance
}

/// An iterator over segments of data associated with each shard.
type ShardDataIter<'a, D> = <D as SliceByValueMut>::ChunksMut<'a>;
/// A segment of data associated with a specific shard.
type ShardData<'a, D> = <ShardDataIter<'a, D> as Iterator>::Item;

impl<W: Word + BinSafe, S: Sig + Send + Sync, E: ShardEdge<S, 3> + MemSize + FlatType>
    VBuilder<BitFieldVec<Box<[W]>>, S, E>
where
    BitFieldVec<Box<[W]>>: MemSize + FlatType,
    SigVal<S, W>: RadixKey,
    SigVal<E::LocalSig, W>: BitXor + BitXorAssign,
{
    /// Builds a new function by reusing an existing [`ShardStore`] with
    /// remapped values.
    ///
    /// This avoids re-hashing the keys: the store already contains the
    /// signatures from a previous build. A `get_val` closure transforms
    /// each stored [`SigVal`] into the new output value.
    ///
    /// # Preconditions
    ///
    /// * `seed` and `shard_edge` **must** be the exact values used when
    ///   the store was populated; passing mismatched values produces a
    ///   silently corrupt function.
    /// * Every value produced by `get_val` must fit in the bit width
    ///   implied by `max_value`.
    /// * `get_val` must be deterministic: the store is iterated multiple
    ///   times and different results for the same input would silently
    ///   corrupt the function.
    pub(crate) fn try_build_func_with_store<
        K: ?Sized + ToSig<S>,
        V: BinSafe + Default + Send + Sync,
    >(
        &mut self,
        seed: u64,
        shard_edge: E,
        max_value: W,
        shard_store: &mut (impl ShardStore<S, V> + ?Sized),
        get_val: &(impl Fn(&E, SigVal<E::LocalSig, V>) -> W + Send + Sync),
        pl: &mut (impl ProgressLog + Clone + Send + Sync),
    ) -> anyhow::Result<VFunc<K, BitFieldVec<Box<[W]>>, S, E>>
    where
        SigVal<S, V>: RadixKey,
        SigVal<E::LocalSig, V>: BitXor + BitXorAssign,
        for<'a> ShardDataIter<'a, BitFieldVec<Box<[W]>>>: Send,
        for<'a> <ShardDataIter<'a, BitFieldVec<Box<[W]>>> as Iterator>::Item: Send,
    {
        self.try_build_func_with_store_and_inspect(
            seed,
            shard_edge,
            max_value,
            shard_store,
            get_val,
            &|_| {},
            pl,
        )
    }

    /// Like [`try_build_func_with_store`], but calls `inspect` on each
    /// [`SigVal`] during the peeling phase.
    ///
    /// [`try_build_func_with_store`]: Self::try_build_func_with_store
    fn try_build_func_with_store_and_inspect<
        K: ?Sized + ToSig<S>,
        V: BinSafe + Default + Send + Sync,
    >(
        &mut self,
        seed: u64,
        shard_edge: E,
        max_value: W,
        shard_store: &mut (impl ShardStore<S, V> + ?Sized),
        get_val: &(impl Fn(&E, SigVal<E::LocalSig, V>) -> W + Send + Sync),
        inspect: &(impl Fn(&SigVal<S, V>) + Send + Sync),
        pl: &mut (impl ProgressLog + Clone + Send + Sync),
    ) -> anyhow::Result<VFunc<K, BitFieldVec<Box<[W]>>, S, E>>
    where
        SigVal<S, V>: RadixKey,
        SigVal<E::LocalSig, V>: BitXor + BitXorAssign,
        for<'a> ShardDataIter<'a, BitFieldVec<Box<[W]>>>: Send,
        for<'a> <ShardDataIter<'a, BitFieldVec<Box<[W]>>> as Iterator>::Item: Send,
    {
        self.shard_edge = shard_edge;
        self.num_keys = shard_store.len();
        self.check_local_sigs::<V>(self.num_keys, pl)?;

        // The shard structure is fixed by the store (set at into_shard_store
        // time). We only reconfigure graph parameters (c, aug, segment size,
        // vertex count) for the actual key count and shard sizes.
        let max_shard = shard_store.shard_sizes().max().unwrap_or(0);
        let retry_prob = self.graph_retry_prob::<V>(self.num_keys, shard_store.shard_sizes());
        (self.c, self.aug) = self
            .shard_edge
            .set_up_graphs(self.num_keys, max_shard, retry_prob);

        pl.info(format_args!("Max value: {max_value}"));

        self.try_build_from_shard_iter(
            seed,
            max_value.bit_len() as usize,
            BitFieldVec::new_padded,
            shard_store.iter(),
            get_val,
            inspect,
            pl,
        )
        .map_err(Into::into)
    }

    /// Builds the first function of a two-step construction (see
    /// [`VFunc2`]) from a populated [`ShardStore`].
    ///
    /// The function maps each key to `get_val` of its value, and is built
    /// as in [`try_build_func_with_store`], with the same preconditions.
    /// Besides the function, this method returns, for each shard of the
    /// store at its [maximum granularity], the number of keys whose value
    /// satisfies `escaped`; [`try_build_escaped_func`] uses the counts to
    /// build the second function.
    ///
    /// [`try_build_func_with_store`]: Self::try_build_func_with_store
    /// [`try_build_escaped_func`]: Self::try_build_escaped_func
    /// [maximum granularity]: ShardStore::max_shard_high_bits
    pub(crate) fn try_build_first_func<K: ?Sized + ToSig<S>, V: BinSafe + Default + Send + Sync>(
        &mut self,
        seed: u64,
        shard_edge: E,
        max_value: W,
        store: &mut (impl ShardStore<S, V> + ?Sized),
        get_val: &(impl Fn(V) -> W + Send + Sync),
        escaped: &(impl Fn(V) -> bool + Send + Sync),
        pl: &mut (impl ProgressLog + Clone + Send + Sync),
    ) -> anyhow::Result<(VFunc<K, BitFieldVec<Box<[W]>>, S, E>, Vec<usize>)>
    where
        SigVal<S, V>: RadixKey,
        SigVal<E::LocalSig, V>: BitXor + BitXorAssign,
    {
        // The counters are kept at maximum granularity, so they can be
        // re-aggregated to the sharding of the second function.
        let max_shard_high_bits = store.max_shard_high_bits();
        let max_shard_mask = (1u64 << max_shard_high_bits) - 1;
        let mut escaped_counts = vec![0usize; 1 << max_shard_high_bits];
        let sync_counts = escaped_counts.as_sync_slice();

        let func = self.try_build_func_with_store_and_inspect(
            seed,
            shard_edge,
            max_value,
            store,
            &|_, sig_val| get_val(sig_val.val),
            &|sig_val: &SigVal<S, V>| {
                if escaped(sig_val.val) {
                    let shard = sig_val.sig.high_bits(max_shard_high_bits, max_shard_mask) as usize;
                    // SAFETY: each shard is processed by exactly one
                    // thread, so no two threads access the same counter.
                    unsafe {
                        let count = sync_counts[shard].get();
                        sync_counts[shard].set(count + 1);
                    }
                }
            },
            pl,
        )?;

        Ok((func, escaped_counts))
    }

    /// Builds the second function of a two-step construction (see
    /// [`VFunc2`]) on the keys of a populated [`ShardStore`] whose value
    /// satisfies `escaped`.
    ///
    /// The function maps each such key to `get_val` of its value.
    /// `escaped_counts` must be the counts returned by
    /// [`try_build_first_func`] for the same store and predicate.
    ///
    /// The sharding of the function is set up for the number of escaped keys
    /// using the [ε] and the [retry probability] of this builder, and the
    /// function is built by a builder with the [same configuration].
    ///
    /// [`try_build_first_func`]: Self::try_build_first_func
    /// [ε]: Self::eps
    /// [retry probability]: Self::retry_prob
    /// [same configuration]: Self::set_from
    pub(crate) fn try_build_escaped_func<
        K: ?Sized + ToSig<S>,
        V: BinSafe + Default + Send + Sync,
        F: ShardEdge<S, 3> + MemSize + FlatType,
    >(
        &self,
        seed: u64,
        store: &mut (impl ShardStore<S, V> + ?Sized),
        escaped_counts: &[usize],
        escaped: &(impl Fn(V) -> bool + Send + Sync),
        max_value: W,
        get_val: &(impl Fn(V) -> W + Send + Sync),
        pl: &mut (impl ProgressLog + Clone + Send + Sync),
    ) -> anyhow::Result<VFunc<K, BitFieldVec<Box<[W]>>, S, F>>
    where
        SigVal<S, V>: RadixKey,
        SigVal<F::LocalSig, V>: BitXor + BitXorAssign,
        SigVal<F::LocalSig, W>: BitXor + BitXorAssign,
    {
        let mut shard_edge = F::default();
        let num_escaped = escaped_counts.iter().sum();
        let retry_prob = self
            .retry_prob
            .unwrap_or_else(|| F::default_retry_prob(num_escaped));
        shard_edge.set_up_shards(num_escaped, self.eps, retry_prob);
        let shard_high_bits = shard_edge.shard_high_bits();

        // Aggregate the counters to the sharding of the function
        let filtered_shard_sizes: Vec<usize> = escaped_counts
            .chunks(escaped_counts.len() >> shard_high_bits)
            .map(|chunk| chunk.iter().sum())
            .collect();

        let mut filtered_store = FilteredShardStore::new(
            store,
            shard_high_bits,
            |sig_val: &SigVal<S, V>| escaped(sig_val.val),
            filtered_shard_sizes,
        );

        VBuilder::<BitFieldVec<Box<[W]>>, S, F>::default()
            .set_from(self)
            .try_build_func_with_store(
                seed,
                shard_edge,
                max_value,
                &mut filtered_store,
                &|_, sig_val| get_val(sig_val.val),
                pl,
            )
    }
}

/// State for the retry loop of [`VBuilder::try_with_retries`].
///
/// Create with [`VBuilder::retry_state`], then call
/// [`handle_solve_result`] after each attempt.
///
/// [`handle_solve_result`]: RetryState::handle_solve_result
struct RetryState {
    prng: SmallRng,
    dup_count: u32,
    local_dup_count: u32,
    max_shard_too_big: u32,
    unsolvable_count: u32,
}

impl RetryState {
    /// The number of attempts after which a [`SolveError::MaxShardTooBig`]
    /// or a [`SolveError::UnsolvableShard`] becomes fatal.
    const MAX_ATTEMPTS: u32 = 100;

    /// The number of attempts after which a [`SolveError::UnsolvableShard`]
    /// becomes fatal when using augmented peeling.
    ///
    /// Augmented peeling is used on small shards, whose graphs are sized so
    /// that a construction attempt succeeds with probability about 70%; the
    /// larger bound is a safety margin for tiny key sets, on which the
    /// estimate of the success probability is less accurate.
    const MAX_AUG_ATTEMPTS: u32 = 1000;

    /// The number of [`SolveError::UnsolvableShard`] failures after which
    /// the check for duplicate signatures is forced (see
    /// [`VBuilder::check_dups`]).
    ///
    /// Large shards are unsolvable with very small probability, so a few
    /// consecutive failures almost surely mean duplicate keys, whose edges
    /// are the same for every seed.
    const DUP_CHECK_ATTEMPTS: u32 = 3;

    /// The number of [`SolveError::UnsolvableShard`] failures after which
    /// the check for duplicate signatures is forced when using augmented
    /// peeling.
    ///
    /// Augmented peeling fails with probability about 30%, so twenty
    /// consecutive failures happen by chance with probability about
    /// 3·10⁻¹¹. Forcing the check by mistake costs just a sort per shard.
    const DUP_CHECK_AUG_ATTEMPTS: u32 = 20;

    /// Returns whether the failures so far are enough to force the check
    /// for duplicate signatures; `aug` tells whether the last attempt used
    /// augmented peeling.
    fn forces_dup_check(&self, aug: bool) -> bool {
        self.unsolvable_count
            >= if aug {
                Self::DUP_CHECK_AUG_ATTEMPTS
            } else {
                Self::DUP_CHECK_ATTEMPTS
            }
    }

    /// Returns the next seed to try.
    fn next_seed(&mut self) -> u64 {
        self.prng.random()
    }

    /// Handles the result of a construction attempt; `aug` tells whether the
    /// attempt used augmented peeling.
    ///
    /// On success, returns `Ok(Some(r))`. On retryable error, logs a
    /// warning and returns `Ok(None)` (the caller should rewind its
    /// lenders and retry). On fatal error, returns `Err(e)`.
    fn handle_solve_result<R>(
        &mut self,
        result: anyhow::Result<R>,
        aug: bool,
        pl: &mut impl ProgressLog,
    ) -> anyhow::Result<Option<R>> {
        match result {
            Ok(r) => Ok(Some(r)),
            Err(error) => match error.downcast::<SolveError>() {
                Ok(vfunc_error) => match vfunc_error {
                    SolveError::DuplicateSignature => {
                        if self.dup_count >= 2 {
                            pl.error(format_args!("Duplicate keys (duplicate 128-bit signatures with three different seeds)"));
                            return Err(BuildError::DuplicateKey.into());
                        }
                        pl.warn(format_args!(
                            "Duplicate 128-bit signature, trying again with a different seed..."
                        ));
                        self.dup_count += 1;
                        Ok(None)
                    }
                    SolveError::DuplicateLocalSignature => {
                        if self.local_dup_count >= 2 {
                            pl.error(format_args!("Duplicate local signatures with three different seeds: use full signatures (FuseAug3FullSigs, or Fuse3FullSigs for CompVFunc)"));
                            return Err(BuildError::DuplicateLocalSignatures.into());
                        }
                        pl.warn(format_args!(
                            "Duplicate local signature (full signatures, e.g., FuseAug3FullSigs or Fuse3FullSigs for CompVFunc, avoid this), trying again with a different seed..."
                        ));
                        self.local_dup_count += 1;
                        Ok(None)
                    }
                    SolveError::MaxShardTooBig => {
                        self.max_shard_too_big += 1;
                        if self.max_shard_too_big >= Self::MAX_ATTEMPTS {
                            pl.error(format_args!(
                                "The maximum shard was too big on {} attempts",
                                Self::MAX_ATTEMPTS
                            ));
                            return Err(BuildError::MaxShardTooBig.into());
                        }
                        pl.warn(format_args!(
                            "The maximum shard is too big, trying again with a different seed..."
                        ));
                        Ok(None)
                    }
                    SolveError::UnsolvableShard => {
                        self.unsolvable_count += 1;
                        let max_attempts = if aug {
                            Self::MAX_AUG_ATTEMPTS
                        } else {
                            Self::MAX_ATTEMPTS
                        };
                        if self.unsolvable_count >= max_attempts {
                            pl.error(format_args!(
                                "A shard was unsolvable on {max_attempts} attempts"
                            ));
                            return Err(BuildError::UnsolvableShard.into());
                        }
                        pl.info(format_args!(
                            "Unsolvable shard, trying again with a different seed..."
                        ));
                        Ok(None)
                    }
                },
                Err(error) => Err(error),
            },
        }
    }
}

impl<
    D: BitFieldSlice<Value: Word + BinSafe> + Send + Sync,
    S: Sig + Send + Sync,
    E: ShardEdge<S, 3>,
> VBuilder<D, S, E>
{
    /// Builds a new [`VFunc`], draining the shard store during
    /// construction to free memory as shards are consumed.
    ///
    /// This is a low-level method that requires a thorough understanding
    /// of the builder's internal state.
    ///
    /// `new_data(bit_width, len)` allocates the backend storage of the
    /// given bit width and length.
    ///
    /// The store is drained (freed) during construction. If you need
    /// to keep the store for building signed wrappers or secondary
    /// structures, use [`try_build_func_and_store`] instead.
    ///
    /// [`try_build_func_and_store`]: Self::try_build_func_and_store
    pub(crate) fn try_build_func<
        K: ?Sized + ToSig<S> + std::fmt::Debug,
        B: ?Sized + Borrow<K>,
        P: ProgressLog + Clone + Send + Sync,
        L: FallibleRewindableLender<
                RewindError: Error + Send + Sync + 'static,
                Error: Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
    >(
        mut self,
        keys: L,
        values: impl FallibleRewindableLender<
            RewindError: Error + Send + Sync + 'static,
            Error: Error + Send + Sync + 'static,
        > + for<'lend> FallibleLending<'lend, Lend = &'lend D::Value>,
        new_data: fn(usize, usize) -> D,
        pl: &mut P,
    ) -> anyhow::Result<(VFunc<K, D, S, E>, L)>
    where
        SigVal<S, D::Value>: RadixKey,
        SigVal<E::LocalSig, D::Value>: BitXor + BitXorAssign,
        D: for<'a> BitFieldSliceMut<ChunksMut<'a>: Iterator<Item: BitFieldSliceMut>>
            + MemSize
            + FlatType,
        E: MemSize + FlatType,
        for<'a> ShardDataIter<'a, D>: Send,
        for<'a> <ShardDataIter<'a, D> as Iterator>::Item: Send,
    {
        self.try_populate_and_build(
            keys,
            values,
            &mut |builder, seed, mut store, max_value, _num_keys, pl: &mut P, _state: &mut ()| {
                pl.info(format_args!("Max value: {max_value}"));
                builder
                    .try_build_from_shard_iter(
                        seed,
                        max_value.bit_len() as usize,
                        new_data,
                        store.drain(),
                        &|_, sig_val| sig_val.val,
                        &|_| {},
                        pl,
                    )
                    .map_err(Into::into)
            },
            pl,
            (),
        )
    }

    /// Builds a new [`VFunc`], preserving the populated shard store for
    /// reuse.
    ///
    /// This is a low-level method that requires a thorough understanding
    /// of the builder's internal state.
    ///
    /// `new_data(bit_width, len)` allocates the backend storage of the
    /// given bit width and length.
    ///
    /// The second element of the returned tuple is the store that was
    /// populated during construction. The caller can pass it to
    /// [`try_build_func_with_store`] to build additional functions
    /// without re-hashing the keys, or simply drop it. The store is
    /// preserved intact (not drained). If you do not need the store,
    /// use [`try_build_func`] instead, which drains the store to free
    /// memory during construction.
    ///
    /// [`try_build_func_with_store`]: Self::try_build_func_with_store
    /// [`try_build_func`]: Self::try_build_func
    pub(crate) fn try_build_func_and_store<
        K: ?Sized + ToSig<S> + std::fmt::Debug,
        B: ?Sized + Borrow<K>,
        P: ProgressLog + Clone + Send + Sync,
        L: FallibleRewindableLender<
                RewindError: Error + Send + Sync + 'static,
                Error: Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
    >(
        mut self,
        keys: L,
        values: impl FallibleRewindableLender<
            RewindError: Error + Send + Sync + 'static,
            Error: Error + Send + Sync + 'static,
        > + for<'lend> FallibleLending<'lend, Lend = &'lend D::Value>,
        new_data: fn(usize, usize) -> D,
        pl: &mut P,
    ) -> anyhow::Result<(
        VFunc<K, D, S, E>,
        Box<dyn ShardStore<S, D::Value> + Send + Sync>,
        L,
    )>
    where
        SigVal<S, D::Value>: RadixKey,
        SigVal<E::LocalSig, D::Value>: BitXor + BitXorAssign,
        D: for<'a> BitFieldSliceMut<ChunksMut<'a>: Iterator<Item: BitFieldSliceMut>>
            + MemSize
            + FlatType,
        E: MemSize + FlatType,
        for<'a> ShardDataIter<'a, D>: Send,
        for<'a> <ShardDataIter<'a, D> as Iterator>::Item: Send,
    {
        self.try_populate_and_build(
            keys,
            values,
            &mut |builder, seed, mut store, max_value, _num_keys, pl: &mut P, _state: &mut ()| {
                pl.info(format_args!("Max value: {max_value}"));
                let func = builder.try_build_from_shard_iter(
                    seed,
                    max_value.bit_len() as usize,
                    new_data,
                    store.iter(),
                    &|_, sig_val| sig_val.val,
                    &|_| {},
                    pl,
                )?;
                Ok((func, store))
            },
            pl,
            (),
        )
        .map(|((func, store), keys)| (func, store, keys))
    }

    /// Builds a new [`VFunc`] from in-memory keys, computing signatures in
    /// parallel.
    ///
    /// This is the parallel counterpart of [`try_build_func`]: the value
    /// associated with `keys[i]` is `val_fn(i)`.
    ///
    /// [`try_build_func`]: Self::try_build_func
    pub(crate) fn try_par_build_func<
        K: ?Sized + ToSig<S> + std::fmt::Debug + Sync,
        B: Borrow<K> + Sync,
        P: ProgressLog + Clone + Send + Sync,
    >(
        mut self,
        keys: &[B],
        val_fn: &(impl Fn(usize) -> D::Value + Send + Sync),
        new_data: fn(usize, usize) -> D,
        pl: &mut P,
    ) -> anyhow::Result<VFunc<K, D, S, E>>
    where
        SigVal<S, D::Value>: RadixKey,
        SigVal<E::LocalSig, D::Value>: BitXor + BitXorAssign,
        D: for<'a> BitFieldSliceMut<ChunksMut<'a>: Iterator<Item: BitFieldSliceMut>>
            + MemSize
            + FlatType,
        E: MemSize + FlatType,
        for<'a> ShardDataIter<'a, D>: Send,
        for<'a> <ShardDataIter<'a, D> as Iterator>::Item: Send,
    {
        self.expected_num_keys = Some(keys.len());
        self.try_par_populate_and_build(
            keys,
            val_fn,
            &mut |builder, seed, mut store, max_value, _num_keys, pl: &mut P, _state: &mut ()| {
                pl.info(format_args!("Max value: {max_value}"));
                builder
                    .try_build_from_shard_iter(
                        seed,
                        max_value.bit_len() as usize,
                        new_data,
                        store.drain(),
                        &|_, sig_val| sig_val.val,
                        &|_| {},
                        pl,
                    )
                    .map_err(Into::into)
            },
            pl,
            (),
        )
    }

    /// Builds a [`VFunc`] suitable for use as a filter backend.
    ///
    /// Unlike [`try_build_func`], this method takes only keys (no values),
    /// uses a caller-specified `bit_width` instead of deriving it from the
    /// maximum value, and derives stored values from signatures via
    /// `get_val`.
    ///
    /// `new_data(bit_width, len)` allocates the backend storage.
    ///
    /// [`try_build_func`]: Self::try_build_func
    pub(crate) fn try_build_filter<
        K: ?Sized + ToSig<S> + std::fmt::Debug,
        B: ?Sized + Borrow<K>,
        P: ProgressLog + Clone + Send + Sync,
        G: Fn(&E, SigVal<E::LocalSig, EmptyVal>) -> D::Value + Send + Sync,
    >(
        mut self,
        keys: impl FallibleRewindableLender<
            RewindError: Error + Send + Sync + 'static,
            Error: Error + Send + Sync + 'static,
        > + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
        bit_width: usize,
        new_data: fn(usize, usize) -> D,
        get_val: &G,
        pl: &mut P,
    ) -> anyhow::Result<VFunc<K, D, S, E>>
    where
        SigVal<S, EmptyVal>: RadixKey,
        SigVal<E::LocalSig, EmptyVal>: BitXor + BitXorAssign,
        D: for<'a> BitFieldSliceMut<ChunksMut<'a>: Iterator<Item: BitFieldSliceMut>>
            + MemSize
            + FlatType,
        E: MemSize + FlatType,
        for<'a> ShardDataIter<'a, D>: Send,
        for<'a> <ShardDataIter<'a, D> as Iterator>::Item: Send,
    {
        self.try_populate_and_build(
            keys,
            FromCloneableIntoIterator::new(std::iter::repeat(EmptyVal::default())),
            &mut |builder, seed, mut store, _max_value, _num_keys, pl: &mut P, _state: &mut ()| {
                builder
                    .try_build_from_shard_iter(
                        seed,
                        bit_width,
                        new_data,
                        store.drain(),
                        get_val,
                        &|_| {},
                        pl,
                    )
                    .map_err(Into::into)
            },
            pl,
            (),
        )
        .map(|(func, _keys)| func)
    }

    /// Builds a [`VFunc`] suitable for use as a filter backend from
    /// in-memory keys, computing signatures in parallel.
    ///
    /// This is the parallel counterpart of [`try_build_filter`].
    ///
    /// [`try_build_filter`]: Self::try_build_filter
    pub(crate) fn try_par_build_filter<
        K: ?Sized + ToSig<S> + std::fmt::Debug + Sync,
        B: Borrow<K> + Sync,
        P: ProgressLog + Clone + Send + Sync,
        G: Fn(&E, SigVal<E::LocalSig, EmptyVal>) -> D::Value + Send + Sync,
    >(
        mut self,
        keys: &[B],
        bit_width: usize,
        new_data: fn(usize, usize) -> D,
        get_val: &G,
        pl: &mut P,
    ) -> anyhow::Result<VFunc<K, D, S, E>>
    where
        SigVal<S, EmptyVal>: RadixKey,
        SigVal<E::LocalSig, EmptyVal>: BitXor + BitXorAssign,
        D: for<'a> BitFieldSliceMut<ChunksMut<'a>: Iterator<Item: BitFieldSliceMut>>
            + MemSize
            + FlatType,
        E: MemSize + FlatType,
        for<'a> ShardDataIter<'a, D>: Send,
        for<'a> <ShardDataIter<'a, D> as Iterator>::Item: Send,
    {
        self.expected_num_keys = Some(keys.len());
        self.try_par_populate_and_build(
            keys,
            &|_| EmptyVal::default(),
            &mut |builder, seed, mut store, _max_value, _num_keys, pl: &mut P, _state: &mut ()| {
                builder
                    .try_build_from_shard_iter(
                        seed,
                        bit_width,
                        new_data,
                        store.drain(),
                        get_val,
                        &|_| {},
                        pl,
                    )
                    .map_err(Into::into)
            },
            pl,
            (),
        )
    }

    /// Validates the configuration, sets up shards from the expected number
    /// of keys, and returns a [`RetryState`] for driving the retry loop.
    fn retry_state(&mut self, pl: &mut impl ProgressLog) -> anyhow::Result<RetryState> {
        // The ε-cost formulas divide by ln(1 - eps): eps == 0 divides by
        // zero and eps >= 1 yields NaN, so only the open interval is
        // meaningful. The range check also rejects NaN and ±∞.
        anyhow::ensure!(
            self.eps > 0.0 && self.eps < 1.0,
            "eps must be in the open interval (0..1), got {}",
            self.eps
        );
        // A retry probability of one is meaningful (accept any amount of
        // risk), but zero cannot be attained and the comparisons below would
        // reject NaN silently.
        if let Some(retry_prob) = self.retry_prob {
            anyhow::ensure!(
                retry_prob > 0.0 && retry_prob <= 1.0,
                "retry_prob must be in the half-open interval (0..1], got {retry_prob}"
            );
        }
        if let Some(expected_num_keys) = self.expected_num_keys {
            let retry_prob = self.actual_retry_prob(expected_num_keys);
            self.shard_edge
                .set_up_shards(expected_num_keys, self.eps, retry_prob);
            self.log2_buckets = self.shard_edge.shard_high_bits();
        }
        pl.info(format_args!(
            "Using a store with 2^{} buckets",
            self.log2_buckets
        ));
        Ok(RetryState {
            prng: SmallRng::seed_from_u64(self.seed),
            dup_count: 0,
            local_dup_count: 0,
            max_shard_too_big: 0,
            unsolvable_count: 0,
        })
    }

    /// Runs construction attempts with different seeds until one succeeds.
    ///
    /// This is a low-level method that requires a thorough understanding
    /// of the builder's internal state.
    ///
    /// After validating the configuration and setting up shards from the
    /// expected number of keys, this method calls `attempt(self, seed,
    /// &mut state, pl)` with seeds drawn from a generator initialized with
    /// the [builder seed]. Retries continue for [`SolveError::UnsolvableShard`]
    /// and [`SolveError::MaxShardTooBig`] (up to 100 attempts, or 1000
    /// attempts for [`SolveError::UnsolvableShard`] when using augmented
    /// peeling, after which [`BuildError::UnsolvableShard`] or
    /// [`BuildError::MaxShardTooBig`], respectively, is returned); if the
    /// third attempt still finds a
    /// duplicate signature, [`BuildError::DuplicateKey`] is returned, and if
    /// it still finds a duplicate local signature,
    /// [`BuildError::DuplicateLocalSignatures`] is returned. Any other error
    /// is propagated immediately.
    ///
    /// After three [`SolveError::UnsolvableShard`] failures (twenty when
    /// using augmented peeling), the following attempts check for duplicate
    /// signatures even if [`check_dups`] is false, so duplicate keys lead to
    /// [`BuildError::DuplicateKey`] instead of a long series of unsolvable
    /// shards. The setting of [`check_dups`] is restored on exit.
    ///
    /// Before each retry, `state` is replaced with `rewind(state)`;
    /// usually, `state` contains the lenders to rewind.
    ///
    /// Returns the result of the successful attempt and the state.
    ///
    /// [builder seed]: Self::seed
    /// [`check_dups`]: Self::check_dups
    pub(crate) fn try_with_retries<T, R, P: ProgressLog>(
        &mut self,
        mut state: T,
        mut attempt: impl FnMut(&mut Self, u64, &mut T, &mut P) -> anyhow::Result<R>,
        mut rewind: impl FnMut(T) -> anyhow::Result<T>,
        pl: &mut P,
    ) -> anyhow::Result<(R, T)> {
        let mut rs = self.retry_state(pl)?;
        let start = Instant::now();
        // The check for duplicate signatures might be forced below: we
        // restore the user's setting on exit
        let check_dups = self.check_dups;

        let result = loop {
            let seed = rs.next_seed();
            let result = attempt(self, seed, &mut state, pl);

            // self.aug has been set by the attempt
            match rs.handle_solve_result(result, self.aug, pl) {
                Ok(Some(r)) => {
                    let elapsed = start.elapsed();
                    pl.info(format_args!(
                        "Construction completed in {:.3} seconds ({} keys, {:.3} ns/key)",
                        elapsed.as_secs_f64(),
                        self.num_keys,
                        elapsed.as_nanos() as f64 / self.num_keys as f64
                    ));
                    break Ok(r);
                }
                Ok(None) => {}
                Err(e) => break Err(e),
            }

            if !self.check_dups && rs.forces_dup_check(self.aug) {
                pl.info(format_args!(
                    "Too many unsolvable shards: checking for duplicate keys from now on"
                ));
                self.check_dups = true;
            }

            state = match rewind(state) {
                Ok(state) => state,
                Err(e) => {
                    self.check_dups = check_dups;
                    return Err(e);
                }
            };
        };

        self.check_dups = check_dups;
        result.map(|r| (r, state))
    }

    /// Populates a shard store from keys and values, then calls a build
    /// closure. If the closure (or the store population) fails with a
    /// [`SolveError`], the process is retried from scratch with a new
    /// seed, as described in [`try_with_retries`].
    ///
    /// This is a low-level method that requires a thorough understanding
    /// of the builder's internal state.
    ///
    /// On each retry the lenders are rewound.
    ///
    /// `build_fn` is called with `(&mut self, seed, store, max_value, num_keys,
    /// pl)`. The builder's `shard_edge`, `c`, and `aug` fields are already set
    /// up when `build_fn` is invoked, so it can call
    /// `try_build_from_shard_iter` directly.
    ///
    /// Returns whatever `build_fn` returns on success.
    ///
    /// [`try_with_retries`]: Self::try_with_retries
    pub(crate) fn try_populate_and_build<
        K: ?Sized + ToSig<S> + std::fmt::Debug,
        B: ?Sized + Borrow<K>,
        V: BinSafe + Default + Send + Sync + Ord,
        R,
        P: ProgressLog + Clone + Send + Sync,
        C,
        L: FallibleRewindableLender<
                RewindError: Error + Send + Sync + 'static,
                Error: Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
    >(
        &mut self,
        keys: L,
        values: impl FallibleRewindableLender<
            RewindError: Error + Send + Sync + 'static,
            Error: Error + Send + Sync + 'static,
        > + for<'lend> FallibleLending<'lend, Lend = &'lend V>,
        build_fn: &mut impl FnMut(
            &mut Self,
            u64,
            Box<dyn ShardStore<S, V> + Send + Sync>,
            V,
            usize,
            &mut P,
            &mut C,
        ) -> anyhow::Result<R>,
        pl: &mut P,
        mut state: C,
    ) -> anyhow::Result<(R, L)>
    where
        SigVal<S, V>: RadixKey,
    {
        // Fail before hashing if we know already that there are too many keys
        if let Some(expected_num_keys) = self.expected_num_keys {
            self.check_local_sigs::<V>(expected_num_keys, pl)?;
        }

        self.try_with_retries(
            (keys, values),
            |builder, seed, (keys, values), pl| {
                let mut populate = |seed: u64,
                                    push: &mut dyn FnMut(SigVal<S, V>) -> anyhow::Result<()>,
                                    pl: &mut P,
                                    _state: &mut C| {
                    let mut maybe_max_value = V::default();
                    let mut num_keys = 0;
                    while let Some(key) = keys.next()? {
                        pl.light_update();
                        num_keys += 1;
                        let &maybe_val =
                            values.next()?.ok_or(BuildError::MismatchedKeysAndValues {
                                num_keys,
                                num_values: num_keys - 1,
                            })?;
                        maybe_max_value = Ord::max(maybe_max_value, maybe_val);
                        push(SigVal {
                            sig: K::to_sig(key.borrow(), seed),
                            val: maybe_val,
                        })?;
                    }
                    Ok(maybe_max_value)
                };

                builder.try_solve_once(seed, &mut populate, build_fn, pl, &mut state)
            },
            |(keys, values)| Ok((keys.rewind()?, values.rewind()?)),
            pl,
        )
        .map(|(r, (keys, _values))| (r, keys))
    }

    /// Like [`try_populate_and_build`], but takes key and value slices and
    /// parallelizes the hash computation and store population.
    ///
    /// This method calls [`SigStoreImpl::par_populate`] to compute signatures and
    /// populate the store in parallel on rayon worker threads.
    ///
    /// [`try_populate_and_build`]: Self::try_populate_and_build
    /// [`SigStoreImpl::par_populate`]: crate::utils::sig_store::SigStoreImpl::par_populate
    pub(crate) fn try_par_populate_and_build<
        K: ?Sized + ToSig<S> + std::fmt::Debug + Sync,
        B: Borrow<K> + Sync,
        V: BinSafe + Default + Send + Sync + Ord + Copy,
        R,
        P: ProgressLog + Clone + Send + Sync,
        C,
        VF: Fn(usize) -> V + Send + Sync,
    >(
        &mut self,
        keys: &[B],
        val_fn: &VF,
        build_fn: &mut impl FnMut(
            &mut Self,
            u64,
            Box<dyn ShardStore<S, V> + Send + Sync>,
            V,
            usize,
            &mut P,
            &mut C,
        ) -> anyhow::Result<R>,
        pl: &mut P,
        mut state: C,
    ) -> anyhow::Result<R>
    where
        SigVal<S, V>: RadixKey,
        S: Send,
    {
        anyhow::ensure!(
            !self.offline,
            "offline mode is not supported by the parallel builder; use the sequential constructor (try_new_with_builder)"
        );
        let n = keys.len();
        // Fail before hashing if there are too many keys
        self.check_local_sigs::<V>(n, pl)?;

        self.try_with_retries(
            (),
            |builder, seed, _, pl| {
                let mut sig_store = sig_store::new_online::<S, V>(
                    builder.log2_buckets,
                    LOG2_MAX_SHARDS,
                    builder.expected_num_keys,
                )?;

                pl.expected_updates(n);
                pl.item_name("key");
                pl.start_with(format_args!(
                    "Computing and storing {}-bit signatures in parallel ({} threads) in RAM using seed 0x{seed:016x}...",
                    std::mem::size_of::<S>() * 8,
                    builder.max_num_threads,
                ));

                let start = Instant::now();

                let max_value =
                    sig_store.par_populate(n, builder.max_num_threads, |i| SigVal {
                        sig: K::to_sig(keys[i].borrow(), seed),
                        val: val_fn(i),
                    })?;

                pl.done();

                builder.try_build_from_sig_store(
                    seed, sig_store, max_value, start, build_fn, pl, &mut state,
                )
            },
            |()| Ok(()),
            pl,
        )
        .map(|(r, ())| r)
    }

    /// Performs a single population-and-build attempt for the given seed.
    ///
    /// Creates a [`SigStore`] (offline or online depending on
    /// `self.offline`), populates it via the `populate` closure, and
    /// completes the attempt as described in [`try_build_from_sig_store`].
    ///
    /// The `populate` closure receives `(seed, push, &mut pl, &mut state)`
    /// where `push` appends a [`SigVal`] to the store. The closure must
    /// iterate the keys, push all signature/value pairs, and return the
    /// maximum value seen. The `build_fn` closure receives the same
    /// `&mut state` as its last argument.
    ///
    /// `state` is a caller-supplied context of type `C` that is threaded
    /// through both closures, allowing them to share mutable data without
    /// interior mutability. Pass `&mut ()` when no shared state is needed.
    ///
    /// Returns the result of `build_fn`, or a [`SolveError`] for the
    /// caller's retry loop to handle.
    ///
    /// [`try_build_from_sig_store`]: Self::try_build_from_sig_store
    pub(crate) fn try_solve_once<
        V: BinSafe + Default + Send + Sync + Ord,
        R,
        P: ProgressLog + Clone + Send + Sync,
        C,
    >(
        &mut self,
        seed: u64,
        populate: &mut impl FnMut(
            u64,
            &mut dyn FnMut(SigVal<S, V>) -> anyhow::Result<()>,
            &mut P,
            &mut C,
        ) -> anyhow::Result<V>,
        build_fn: &mut impl FnMut(
            &mut Self,
            u64,
            Box<dyn ShardStore<S, V> + Send + Sync>,
            V,
            usize,
            &mut P,
            &mut C,
        ) -> anyhow::Result<R>,
        pl: &mut P,
        state: &mut C,
    ) -> anyhow::Result<R>
    where
        SigVal<S, V>: RadixKey,
    {
        if self.offline {
            self.try_solve_once_inner(
                seed,
                match &self.temp_dir {
                    Some(dir) => sig_store::new_offline_in::<S, V>(
                        dir,
                        self.log2_buckets,
                        LOG2_MAX_SHARDS,
                        self.expected_num_keys,
                    )?,
                    None => sig_store::new_offline::<S, V>(
                        self.log2_buckets,
                        LOG2_MAX_SHARDS,
                        self.expected_num_keys,
                    )?,
                },
                populate,
                build_fn,
                pl,
                state,
            )
        } else {
            self.try_solve_once_inner(
                seed,
                sig_store::new_online::<S, V>(
                    self.log2_buckets,
                    LOG2_MAX_SHARDS,
                    self.expected_num_keys,
                )?,
                populate,
                build_fn,
                pl,
                state,
            )
        }
    }

    /// Inner generic implementation of [`try_solve_once`].
    ///
    /// This is generic over `SS` so that the `populate` closure can push
    /// to the concrete store type without dynamic dispatch. The `state`
    /// parameter is forwarded to both `populate` and `build_fn`.
    ///
    /// [`try_solve_once`]: Self::try_solve_once
    fn try_solve_once_inner<
        V: BinSafe + Default + Send + Sync + Ord,
        R,
        P: ProgressLog + Clone + Send + Sync,
        SS: SigStore<S, V, ShardStore: 'static>,
        C,
    >(
        &mut self,
        seed: u64,
        mut sig_store: SS,
        populate: &mut impl FnMut(
            u64,
            &mut dyn FnMut(SigVal<S, V>) -> anyhow::Result<()>,
            &mut P,
            &mut C,
        ) -> anyhow::Result<V>,
        build_fn: &mut impl FnMut(
            &mut Self,
            u64,
            Box<dyn ShardStore<S, V> + Send + Sync>,
            V,
            usize,
            &mut P,
            &mut C,
        ) -> anyhow::Result<R>,
        pl: &mut P,
        state: &mut C,
    ) -> anyhow::Result<R>
    where
        SigVal<S, V>: RadixKey,
    {
        pl.expected_updates(self.expected_num_keys);
        pl.item_name("key");
        match sig_store.temp_dir() {
            Some(dir) => pl.start_with(format_args!(
                "Computing and storing {}-bit signatures sequentially on disk ({}) using seed 0x{:016x}...",
                std::mem::size_of::<S>() * 8,
                dir.path().display(),
                seed
            )),
            None => pl.start_with(format_args!(
                "Computing and storing {}-bit signatures sequentially in RAM using seed 0x{:016x}...",
                std::mem::size_of::<S>() * 8,
                seed
            )),
        }

        let start = Instant::now();

        let max_value = populate(
            seed,
            &mut |sig_val| sig_store.try_push(sig_val).map_err(Into::into),
            pl,
            state,
        )?;

        pl.done();

        self.try_build_from_sig_store(seed, sig_store, max_value, start, build_fn, pl, state)
    }

    /// Returns the maximum probability of a retry for a structure with
    /// `num_keys` keys: it is the value set by the user, if any, or the default
    /// of the shard/edge logic.
    fn actual_retry_prob(&self, num_keys: usize) -> f64 {
        self.retry_prob
            .unwrap_or_else(|| E::default_retry_prob(num_keys))
    }

    /// Returns the probability that two keys in the same shard have the same
    /// local signature.
    fn dup_local_sig_prob(shard_sizes: impl Iterator<Item = usize>) -> f64 {
        let local_sig_bits = (size_of::<E::LocalSig>() * 8) as f64;
        let pairs = shard_sizes
            .map(|m| m as f64 * (m as f64 - 1.0) / 2.0)
            .sum::<f64>();
        -f64::exp_m1(-pairs * (-local_sig_bits).exp2())
    }

    /// Returns the maximum probability with which the graphs can be
    /// unsolvable, given the number of keys and the size of the shards.
    ///
    /// Duplicate local signatures force a new attempt, too, so the graphs can
    /// use only the part of the retry probability that they leave. The
    /// exception are large filters, in which duplicates are removed. If
    /// duplicate local signatures alone exceed the retry probability, there is
    /// no way to satisfy it, and we return it unchanged.
    pub(crate) fn graph_retry_prob<V: 'static>(
        &self,
        num_keys: usize,
        shard_sizes: impl Iterator<Item = usize>,
    ) -> f64 {
        let retry_prob = self.actual_retry_prob(num_keys);
        if TypeId::of::<V>() == TypeId::of::<EmptyVal>() && num_keys > MAX_NO_LOCAL_SIG_CHECK {
            return retry_prob;
        }
        let dup_prob = Self::dup_local_sig_prob(shard_sizes);
        if dup_prob < retry_prob {
            (retry_prob - dup_prob) / (1.0 - dup_prob)
        } else {
            retry_prob
        }
    }

    /// Returns the name of the shard/edge logic with full signatures
    /// suggested in messages (see [`ShardEdge::full_sigs_name`]).
    fn full_sigs_name(&self) -> &'static str {
        E::full_sigs_name().unwrap_or("a shard/edge logic with full signatures")
    }

    /// Returns [`BuildError::DuplicateLocalSignatures`] if we are building a
    /// function with more than [`MAX_LOCAL_SIG_FUNC_KEYS`] keys using local
    /// signatures shorter than the signatures.
    ///
    /// Filters, whose values are [`EmptyVal`], are not affected, as they
    /// remove duplicate local signatures.
    ///
    /// [`MAX_LOCAL_SIG_FUNC_KEYS`]: crate::func::shard_edge::MAX_LOCAL_SIG_FUNC_KEYS
    fn check_local_sigs<V: 'static>(
        &self,
        num_keys: usize,
        pl: &mut impl ProgressLog,
    ) -> anyhow::Result<()> {
        if TypeId::of::<E::LocalSig>() != TypeId::of::<S>()
            && TypeId::of::<V>() != TypeId::of::<EmptyVal>()
            && num_keys as u64 > shard_edge::MAX_LOCAL_SIG_FUNC_KEYS
        {
            pl.error(format_args!(
                "Functions with more than {} keys ({num_keys} requested) need full signatures: use {}",
                shard_edge::MAX_LOCAL_SIG_FUNC_KEYS,
                self.full_sigs_name()
            ));
            return Err(BuildError::DuplicateLocalSignatures.into());
        }
        Ok(())
    }

    /// Completes a construction attempt whose signature/value pairs have
    /// been stored in `sig_store`, starting at time `start`.
    ///
    /// Converts the store into a [`ShardStore`] sharded by `self.shard_edge`
    /// (sized for [`shard_size_hint`], if set, rather than for the number of
    /// keys), rejects the attempt with [`SolveError::MaxShardTooBig`] if the
    /// largest shard deviates pathologically from the average, sets up
    /// `self.shard_edge`, `self.c`, `self.aug`, and `self.num_keys`, boxes
    /// the store into a `dyn` [`ShardStore`], and calls `build_fn`.
    ///
    /// [`shard_size_hint`]: Self::shard_size_hint
    fn try_build_from_sig_store<
        V: BinSafe + Default + Send + Sync + Ord,
        R,
        P: ProgressLog + Clone + Send + Sync,
        SS: SigStore<S, V, ShardStore: 'static>,
        C,
    >(
        &mut self,
        seed: u64,
        sig_store: SS,
        max_value: V,
        start: Instant,
        build_fn: &mut impl FnMut(
            &mut Self,
            u64,
            Box<dyn ShardStore<S, V> + Send + Sync>,
            V,
            usize,
            &mut P,
            &mut C,
        ) -> anyhow::Result<R>,
        pl: &mut P,
        state: &mut C,
    ) -> anyhow::Result<R>
    where
        SigVal<S, V>: RadixKey,
    {
        let num_keys = sig_store.len();

        let elapsed = start.elapsed();
        pl.info(format_args!(
            "Computation of signatures from inputs completed in {:.3} seconds ({} keys, {:.3} ns/key)",
            elapsed.as_secs_f64(),
            num_keys,
            elapsed.as_nanos() as f64 / num_keys as f64
        ));

        self.check_local_sigs::<V>(num_keys, pl)?;
        let full_sigs_name = self.full_sigs_name();

        // When shard_size_hint is set (e.g. by CompVFunc with the total
        // number of edges after building the Huffman coder), the sharding
        // strategy is sized for the hinted workload rather than the raw key
        // count.
        let shard_n = self.shard_size_hint.unwrap_or(num_keys);
        let retry_prob = self.actual_retry_prob(shard_n);
        let shard_edge = &mut self.shard_edge;
        shard_edge.set_up_shards(shard_n, self.eps, retry_prob);

        let shard_store = sig_store.into_shard_store(shard_edge.shard_high_bits())?;
        let max_shard = shard_store.shard_sizes().max().unwrap_or(0);

        if shard_edge.shard_high_bits() != 0 {
            pl.info(format_args!(
                "Max shard / average shard: {:.3}%",
                (100.0 * max_shard as f64) / (num_keys as f64 / shard_edge.num_shards() as f64)
            ));
        }

        // A duplicate local signature forces a new attempt when building a
        // function (filters just remove it), so we warn upfront if its
        // probability exceeds the retry budget: two keys collide if they lie
        // in the same shard and have the same local signature
        if TypeId::of::<E::LocalSig>() != TypeId::of::<S>()
            && TypeId::of::<V>() != TypeId::of::<EmptyVal>()
        {
            let local_sig_bits = size_of::<E::LocalSig>() * 8;
            let dup_prob = Self::dup_local_sig_prob(shard_store.shard_sizes());
            if dup_prob > retry_prob {
                pl.warn(format_args!(
                    "With {num_keys} keys and {local_sig_bits}-bit local signatures, a construction attempt fails because of duplicate local signatures with probability {:.1}%: use full signatures (e.g., {})",
                    100.0 * dup_prob,
                    full_sigs_name
                ));
            }
        }

        // Reject pathological deviation from the target ε-cost. When
        // shard_size_hint is set the sharding is sized for the hinted
        // workload, so the per-key average is meaningless and the check is
        // skipped (CompVFunc performs its own check in edge units).
        if self.shard_size_hint.is_none()
            && max_shard_too_big(max_shard, num_keys, shard_edge.num_shards(), 1.0, self.eps)
        {
            return Err(SolveError::MaxShardTooBig.into());
        }

        let retry_prob = self.graph_retry_prob::<V>(num_keys, shard_store.shard_sizes());
        (self.c, self.aug) = self
            .shard_edge
            .set_up_graphs(num_keys, max_shard, retry_prob);
        self.num_keys = num_keys;

        let store = Box::new(shard_store) as Box<dyn ShardStore<S, V> + Send + Sync>;

        build_fn(self, seed, store, max_value, num_keys, pl, state)
    }
}

impl<
    D: BitFieldSlice<Value: Word + BinSafe>
        + for<'a> BitFieldSliceMut<ChunksMut<'a>: Iterator<Item: BitFieldSliceMut>>
        + Send
        + Sync
        + MemSize
        + FlatType,
    S: Sig + Send + Sync,
    E: ShardEdge<S, 3> + MemSize + FlatType,
> VBuilder<D, S, E>
{
    /// Solves the 3-hypergraph system and returns a new [`VFunc`].
    ///
    /// This is the core solver: it allocates the backend storage with
    /// `new_data(bit_width, len)`, where `len` is the number of vertices
    /// over all shards, peels the hypergraph defined by the shard iterator,
    /// writes the solution into the backend, and returns the assembled
    /// [`VFunc`].
    ///
    /// # Preconditions
    ///
    /// * `seed` must be the seed used during store population.
    ///
    /// * `new_data` must return zero-initialized storage.
    ///
    /// * `self.shard_edge`, `self.c`, `self.aug`, and `self.num_keys` must
    ///   be set up by the caller (typically by [`try_solve_once`]).
    ///
    /// * `get_val` must be deterministic.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::UnsolvableShard`] or
    /// [`SolveError::DuplicateLocalSignature`] if the system cannot be
    /// solved with the current seed.
    ///
    /// The solving algorithm is selected based on `self.aug` and
    /// `self.low_mem`; see the [`low_mem`] field documentation for the
    /// automatic selection heuristic.
    ///
    /// [`try_solve_once`]: Self::try_solve_once
    /// [`low_mem`]: VBuilder::low_mem
    pub(crate) fn try_build_from_shard_iter<
        K: ?Sized + ToSig<S>,
        I,
        P,
        V: BinSafe + Default + Send + Sync,
        G: Fn(&E, SigVal<E::LocalSig, V>) -> D::Value + Send + Sync,
        H: Fn(&SigVal<S, V>) + Send + Sync,
    >(
        &mut self,
        seed: u64,
        bit_width: usize,
        new_data: fn(usize, usize) -> D,
        shard_iter: I,
        get_val: &G,
        inspect: &H,
        pl: &mut P,
    ) -> Result<VFunc<K, D, S, E>, SolveError>
    where
        SigVal<S, V>: RadixKey,
        SigVal<E::LocalSig, V>: BitXor + BitXorAssign,
        P: ProgressLog + Clone + Send + Sync,
        I: Iterator<Item = Arc<Vec<SigVal<S, V>>>> + Send,
        for<'a> ShardDataIter<'a, D>: Send,
        for<'a> <ShardDataIter<'a, D> as Iterator>::Item: Send,
    {
        // Static check that Vertex → usize conversion is lossless
        const {
            assert!(
                size_of::<E::Vertex>() <= size_of::<usize>(),
                "ShardEdge::Vertex must fit in usize without truncation"
            );
        }

        let shard_edge = &self.shard_edge;
        self.num_threads = shard_edge.num_shards().min(self.max_num_threads).max(1);

        let mut data = new_data(
            bit_width,
            shard_edge.num_vertices() * shard_edge.num_shards(),
        );

        pl.info(format_args!(
            "Number of keys: {}; bit width: {}",
            self.num_keys,
            data.bit_width(),
        ));

        pl.info(format_args!(
            "{}; signatures: {}",
            shard_edge,
            core::any::type_name::<S>()
        ));

        pl.info(format_args!(
            "c: {}; overhead: {:+.3}%",
            self.c,
            100. * ((shard_edge.num_vertices() * shard_edge.num_shards()) as f64
                / (self.num_keys as f64)
                - 1.),
        ));

        // main_pl (shard counter) stays at info; per-shard detail at trace.
        // The info level must be restored on the error path too, or a retry
        // after an unsolvable shard would log the following attempts at
        // trace level, making them invisible.
        let mut main_pl = pl.concurrent();
        pl.log_level(log::Level::Trace);

        let solve_result = if self.aug {
            self.par_solve(
                seed,
                shard_iter,
                &mut data,
                0,
                |this, shard_index, shard, data, pl| {
                    this.aug_shard(shard_index, shard, data, get_val, inspect, pl)
                },
                &mut main_pl,
                pl,
            )
        } else if self.low_mem == Some(true)
            || self.low_mem.is_none() && self.num_threads > 3 && shard_edge.num_shards() > 2
        {
            self.par_solve(
                seed,
                shard_iter,
                &mut data,
                0,
                |this, shard_index, shard, data, pl| {
                    this.peel_by_sig_vals_low_mem(shard_index, shard, data, get_val, inspect, pl)
                },
                &mut main_pl,
                pl,
            )
        } else {
            self.par_solve(
                seed,
                shard_iter,
                &mut data,
                0,
                |this, shard_index, shard, data, pl| {
                    this.peel_by_sig_vals_high_mem(shard_index, shard, data, get_val, inspect, pl)
                },
                &mut main_pl,
                pl,
            )
        };

        pl.log_level(log::Level::Info);
        solve_result?;

        let num_keys = self.num_keys;
        Ok(VFunc {
            seed,
            shard_edge: self.shard_edge,
            num_keys,
            data,
            _marker: std::marker::PhantomData,
        })
        .inspect(|result| {
            let bit_size = result.mem_size(SizeFlags::default()) as f64 * 8.0;
            pl.info(format_args!(
                "Bits/key: {:.3} ({:+.3}% with respect to bit width)",
                bit_size / num_keys as f64,
                100.0 * (bit_size / (result.data.bit_width() as f64 * num_keys as f64) - 1.),
            ));
        })
    }
}

// XorGraph, DoubleStack, FastStack, and the remove_edge!
// macro live in [crate::func::peeling] so they can be shared with
// [crate::func::CompVFunc]. VBuilder's peeler bodies are otherwise
// unchanged.
use crate::func::peeling::{DoubleStack, FastStack, IndexedSigVal, XorGraph, remove_edge};

impl<
    D: BitFieldSlice<Value: Word + BinSafe + Send + Sync>
        + for<'a> BitFieldSliceMut<ChunksMut<'a>: Iterator<Item: BitFieldSliceMut>>
        + Send
        + Sync,
    S: Sig + BinSafe,
    E: ShardEdge<S, 3>,
> VBuilder<D, S, E>
{
    /// Stable counting sort of `shard` by [`ShardEdge::sort_key`],
    /// improving memory locality before peeling.
    fn count_sort<V: BinSafe>(&self, data: &mut [SigVal<S, V>]) {
        let num_sort_keys = self.shard_edge.num_sort_keys();
        let mut count = vec![0; num_sort_keys];

        let mut copied = Box::new_uninit_slice(data.len());
        for (&sig_val, copy) in data.iter().zip(copied.iter_mut()) {
            count[self.shard_edge.sort_key(sig_val.sig)] += 1;
            copy.write(sig_val);
        }
        // SAFETY: every element was initialized in the loop above.
        let copied = unsafe { copied.assume_init() };

        count.iter_mut().fold(0, |acc, c| {
            let old = *c;
            *c = acc;
            acc + old
        });

        for &sig_val in copied.iter() {
            let key = self.shard_edge.sort_key(sig_val.sig);
            data[count[key]] = sig_val;
            count[key] += 1;
        }
    }

    /// Solves in parallel shards returned by an iterator, storing
    /// the result in `data`.
    ///
    /// # Arguments
    ///
    /// * `shard_iter`: an iterator returning the shards to solve.
    ///
    /// * `data`: the storage for the solution values.
    ///
    /// * `solve_shard`: a method to solve a shard; it takes the shard index,
    ///   the shard, shard-local data, and a progress logger. It may
    ///   fail by returning an error.
    ///
    /// * `main_pl`: the progress logger for the overall computation.
    ///
    /// * `pl`: a progress logger that will be cloned to display the progress of
    ///   a current shard.
    ///
    /// # Errors
    ///
    /// This method returns an error if one of the shards cannot be solved, or
    /// if duplicates are detected.
    pub(crate) fn par_solve<
        'b,
        V: BinSafe,
        I: IntoIterator<IntoIter: Send, Item = Arc<Vec<SigVal<S, V>>>> + Send,
        SS: Fn(&Self, usize, Arc<Vec<SigVal<S, V>>>, ShardData<'b, D>, &mut P) -> Result<(), ()>
            + Send
            + Sync
            + Copy,
        C: ConcurrentProgressLog + Send + Sync,
        P: ProgressLog + Clone + Send + Sync,
    >(
        &self,
        seed: u64,
        shard_iter: I,
        data: &'b mut D,
        shard_stride_padding: usize,
        solve_shard: SS,
        main_pl: &mut C,
        pl: &mut P,
    ) -> Result<(), SolveError>
    where
        SigVal<S, V>: RadixKey,
        for<'a> ShardDataIter<'a, D>: Send,
        for<'a> <ShardDataIter<'a, D> as Iterator>::Item: Send,
    {
        main_pl
            .item_name("shard")
            .expected_updates(self.shard_edge.num_shards())
            .display_memory(true)
            .start_with(format_args!(
                "Solving shards ({} threads)...",
                self.num_threads
            ));

        self.failed.store(false, Ordering::Relaxed);
        let num_shards = self.shard_edge.num_shards();
        let buffer_size = self.num_threads.ilog2() as usize;

        let (err_send, err_recv) = crossbeam_channel::bounded::<_>(self.num_threads);
        let (data_send, data_recv) = crossbeam_channel::bounded::<(
            usize,
            (Arc<Vec<SigVal<S, V>>>, ShardData<'_, D>),
        )>(buffer_size);

        let result = std::thread::scope(|scope| {
            scope.spawn(move || {
                let _ = thread_priority::set_current_thread_priority(ThreadPriority::Max);
                let shard_stride = self.shard_edge.num_vertices() + shard_stride_padding;
                for val in shard_iter
                    .into_iter()
                    .zip(data.try_chunks_mut(shard_stride).unwrap())
                    .enumerate()
                {
                    if data_send.send(val).is_err() {
                        break;
                    }
                }

                drop(data_send);
            });

            for _thread_id in 0..self.num_threads {
                let mut main_pl = main_pl.clone();
                let mut pl = pl.clone();
                let err_send = err_send.clone();
                let data_recv = data_recv.clone();
                scope.spawn(move || {
                    loop {
                        match data_recv.recv() {
                            Err(_) => return,
                            Ok((shard_index, (shard, mut data))) => {
                                if TypeId::of::<V>() == TypeId::of::<EmptyVal>() {
                                    // For filters, we fill the array with random data,
                                    // otherwise elements with signature 0 would have a
                                    // significantly higher probability of being false
                                    // positives. The fill must happen for empty shards,
                                    // too, or their backing would stay all zero, which
                                    // is exactly the degeneracy we are avoiding; the
                                    // seed is mixed with the shard index so different
                                    // shards get different backgrounds, and it is the
                                    // attempt seed, so retries are not repeatable.
                                    //
                                    // SAFETY: We work around the fact that [usize] does
                                    // not implement Fill.
                                    Mwc192::seed_from_u64(seed ^ mix64(shard_index as u64))
                                        .fill_bytes(unsafe {
                                            data.as_mut_slice().align_to_mut::<u8>().1
                                        });
                                }

                                if shard.is_empty() {
                                    continue;
                                }

                                if self.failed.load(Ordering::Relaxed) {
                                    return;
                                }

                                main_pl.debug(format_args!(
                                    "Analyzing shard {}/{}...",
                                    shard_index + 1,
                                    num_shards
                                ));

                                pl.start_with(format_args!(
                                    "Sorting shard {}/{}...",
                                    shard_index + 1,
                                    num_shards
                                ));

                                {
                                    // SAFETY: The Arc has refcount 1: this thread is the
                                    // sole owner after receiving from the channel.
                                    let shard = unsafe {
                                        &mut *(Arc::as_ptr(&shard) as *mut Vec<SigVal<S, V>>)
                                    };

                                    if self.check_dups {
                                        shard.radix_sort_builder().sort();
                                        if shard.par_windows(2).any(|w| w[0].sig == w[1].sig) {
                                            let _ = err_send.send(SolveError::DuplicateSignature);
                                            return;
                                        }
                                    }

                                    // The second conjunct is always false on 32-bit
                                    // platforms, disabling the check
                                    #[allow(clippy::absurd_extreme_comparisons)]
                                    if TypeId::of::<E::LocalSig>() != TypeId::of::<S>()
                                        && self.num_keys > MAX_NO_LOCAL_SIG_CHECK
                                    {
                                        // Check for duplicate local signatures

                                        // E::SortSig provides a transmutable
                                        // view of SigVal with an implementation
                                        // of RadixKey that is compatible with
                                        // the sort induced by the key returned
                                        // by ShardEdge::sort_key, and equality
                                        // that implies equality of local
                                        // signatures.

                                        // SAFETY: The Arc has refcount 1 at this point
                                        // (this thread is the sole owner after receive),
                                        // so the mutable reference does not violate
                                        // aliasing. The memory layout of SigVal<S, V>
                                        // and E::SortSigVal<V> is guaranteed compatible
                                        // by the ShardEdge trait, so we can view the
                                        // elements of the vector as a slice of the
                                        // latter type (the layout of Vec itself is
                                        // not guaranteed to be independent of the
                                        // element type, so we do not transmute it).
                                        let shard_len = shard.len();
                                        let sort_shard = unsafe {
                                            std::slice::from_raw_parts_mut(
                                                shard.as_mut_ptr() as *mut E::SortSigVal<V>,
                                                shard_len,
                                            )
                                        };

                                        let builder = sort_shard.radix_sort_builder();
                                        if self.max_num_threads == 1 {
                                            builder
                                                .with_single_threaded_tuner()
                                                .with_parallel(false)
                                        } else {
                                            builder
                                        }
                                        .sort();

                                        // In-place deduplication, as in
                                        // Vec::dedup: the first element of each
                                        // run of equal elements is moved to the
                                        // front, and the vector is then truncated
                                        let mut dedup_len = usize::from(shard_len > 0);
                                        for i in 1..shard_len {
                                            if sort_shard[i] != sort_shard[dedup_len - 1] {
                                                sort_shard.swap(dedup_len, i);
                                                dedup_len += 1;
                                            }
                                        }
                                        shard.truncate(dedup_len);

                                        if TypeId::of::<V>() == TypeId::of::<EmptyVal>() {
                                            // Duplicate local signatures on
                                            // large filters can be simply
                                            // removed: they do not change the
                                            // semantics of the filter because
                                            // hashes are computed on
                                            // local signatures.
                                            pl.info(format_args!(
                                                "Removed signatures: {}",
                                                shard_len - dedup_len
                                            ));
                                        } else {
                                            // For function, we have to try again
                                            if shard_len != dedup_len {
                                                let _ = err_send
                                                    .send(SolveError::DuplicateLocalSignature);
                                                return;
                                            }
                                        }
                                    } else if self.shard_edge.num_sort_keys() != 1 {
                                        // Sorting the signatures increases locality
                                        self.count_sort::<V>(shard);
                                    }
                                }

                                pl.done_with_count(shard.len());

                                main_pl.debug(format_args!(
                                    "Solving shard {}/{}...",
                                    shard_index + 1,
                                    num_shards
                                ));

                                if self.failed.load(Ordering::Relaxed) {
                                    return;
                                }

                                if solve_shard(self, shard_index, shard, data, &mut pl).is_err() {
                                    let _ = err_send.send(SolveError::UnsolvableShard);
                                    return;
                                }

                                if self.failed.load(Ordering::Relaxed) {
                                    return;
                                }

                                main_pl.debug(format_args!(
                                    "Completed shard {}/{}",
                                    shard_index + 1,
                                    num_shards
                                ));
                                // update() would keep the count in this
                                // clone of the logger until it reaches a
                                // large threshold, but each thread solves
                                // few shards, so we update the shared count
                                // directly.
                                main_pl.add_to_count(1);
                                main_pl.log_if(Instant::now());
                            }
                        }
                    }
                });
            }

            drop(err_send);
            drop(data_recv);

            if let Some(error) = err_recv.into_iter().next() {
                self.failed.store(true, Ordering::Relaxed);
                return Err(error);
            }

            Ok(())
        });

        main_pl.done();
        result
    }

    /// Peels a shard via signature/value pairs using a stack of peeled
    /// signatures/value pairs.
    ///
    /// This peeler does not need the shard once the [`XorGraph`] is built, so
    /// it drops it immediately after building the graph.
    ///
    /// It uses a [`SigVal`] and a byte per vertex (for the [`XorGraph`]), a
    /// [`ShardEdge::Vertex`] per vertex (for visit stack, albeit usually the stack
    /// never contains more than a third of the vertices), and a [`SigVal`] and
    /// a byte per key (for the stack of peeled edges).
    ///
    /// This is the fastest and more memory-consuming peeler. It has however
    /// just a small advantage during assignment with respect to
    /// [`peel_by_sig_vals_low_mem`], which uses almost half the memory. It
    /// is the peeler of choice for low levels of parallelism.
    ///
    /// This peeler cannot be used in conjunction with [augmented peeling], as
    /// after a failed peeling it is not possible to retrieve information about
    /// the signature/value pairs in the shard.
    ///
    /// [`peel_by_sig_vals_low_mem`]: VBuilder::peel_by_sig_vals_low_mem
    /// [augmented peeling]: VBuilder::aug_shard
    fn peel_by_sig_vals_high_mem<
        V: BinSafe,
        G: Fn(&E, SigVal<E::LocalSig, V>) -> D::Value + Send + Sync,
        H: Fn(&SigVal<S, V>) + Send + Sync,
    >(
        &self,
        shard_index: usize,
        shard: Arc<Vec<SigVal<S, V>>>,
        data: ShardData<'_, D>,
        get_val: &G,
        inspect: &H,
        pl: &mut impl ProgressLog,
    ) -> Result<(), ()>
    where
        SigVal<E::LocalSig, V>: BitXor + BitXorAssign + Default,
    {
        let shard_edge = &self.shard_edge;
        let num_vertices = shard_edge.num_vertices();
        let num_shards = shard_edge.num_shards();
        let shard_len = shard.len();

        pl.start_with(format_args!(
            "Generating graph for shard {}/{}...",
            shard_index + 1,
            num_shards
        ));

        let mut xor_graph = XorGraph::<SigVal<E::LocalSig, V>>::new(num_vertices);
        for &sig_val in shard.iter() {
            inspect(&sig_val);
            let local_sig = shard_edge.local_sig(sig_val.sig);
            for (side, &v) in shard_edge.local_edge(local_sig).iter().enumerate() {
                xor_graph.add(
                    v,
                    SigVal {
                        sig: local_sig,
                        val: sig_val.val,
                    },
                    side,
                );
            }
        }
        pl.done_with_count(shard.len());

        // We are using a consuming iterator over the shard store, so this
        // drop will free the memory used by the signatures
        drop(shard);

        assert!(
            !xor_graph.overflow,
            "Degree overflow for shard {}/{}",
            shard_index + 1,
            num_shards
        );

        if self.failed.load(Ordering::Relaxed) {
            return Err(());
        }

        let mut sig_vals_stack = FastStack::<SigVal<E::LocalSig, V>>::new(shard_len);
        let mut sides_stack = FastStack::<u8>::new(shard_len);
        // Experimentally this stack never grows beyond a little more than
        // num_vertices / 4
        let mut visit_stack = Vec::<E::Vertex>::with_capacity(num_vertices / 3);

        pl.start_with(format_args!(
            "Peeling graph for shard {}/{} by signatures (high-mem)...",
            shard_index + 1,
            num_shards
        ));

        // Preload all vertices of degree one in the visit stack
        for (v, degree) in xor_graph.degrees().enumerate() {
            if degree == 1 {
                visit_stack.push(E::Vertex::as_from(v));
            }
        }

        while let Some(v) = visit_stack.pop() {
            let v: usize = v.as_to();
            if xor_graph.degree(v) == 0 {
                continue;
            }
            let (sig_val, side) = xor_graph.edge_and_side(v);
            xor_graph.zero(v);
            sig_vals_stack.push(sig_val);
            sides_stack.push(side as u8);

            let e = self.shard_edge.local_edge(sig_val.sig);
            remove_edge!(xor_graph, e, side, sig_val, visit_stack, push, |v| {
                E::Vertex::as_from(v)
            });
        }

        pl.done();
        drop(xor_graph);

        if shard_len != sig_vals_stack.len() {
            pl.debug(format_args!(
                "Peeling failed for shard {}/{} (peeled {} out of {} edges, {:.2}% unpeeled)",
                shard_index + 1,
                num_shards,
                sig_vals_stack.len(),
                shard_len,
                100.0 * (shard_len - sig_vals_stack.len()) as f64 / shard_len as f64,
            ));
            return Err(());
        }

        self.assign(
            shard_index,
            data,
            sig_vals_stack
                .iter()
                .rev()
                .map(|&sig_val| (sig_val.sig, get_val(shard_edge, sig_val)))
                .zip(sides_stack.iter().copied().rev()),
            pl,
        );

        Ok(())
    }

    /// Peels a shard via signature/value pairs using a stack of vertices to
    /// represent peeled edges.
    ///
    /// This peeler does not need the shard once the [`XorGraph`] is built, so
    /// it drops it immediately after building the graph.
    ///
    /// It uses a [`SigVal`] and a byte per vertex (for the [`XorGraph`]) and a
    /// [`ShardEdge::Vertex`] per vertex (for a [`DoubleStack`]).
    ///
    /// This is by far the less memory-hungry peeler, and it is just slightly
    /// slower than [`peel_by_sig_vals_high_mem`], which uses almost twice
    /// the memory. It is the peeler of choice for significant levels of
    /// parallelism.
    ///
    /// This peeler cannot be used in conjunction with [augmented peeling], as
    /// after a failed peeling it is not possible to retrieve information about
    /// the signature/value pairs in the shard.
    ///
    /// [`peel_by_sig_vals_high_mem`]: VBuilder::peel_by_sig_vals_high_mem
    /// [augmented peeling]: VBuilder::aug_shard
    fn peel_by_sig_vals_low_mem<
        V: BinSafe,
        G: Fn(&E, SigVal<E::LocalSig, V>) -> D::Value + Send + Sync,
        H: Fn(&SigVal<S, V>) + Send + Sync,
    >(
        &self,
        shard_index: usize,
        shard: Arc<Vec<SigVal<S, V>>>,
        data: ShardData<'_, D>,
        get_val: &G,
        inspect: &H,
        pl: &mut impl ProgressLog,
    ) -> Result<(), ()>
    where
        SigVal<E::LocalSig, V>: BitXor + BitXorAssign + Default,
    {
        let shard_edge = &self.shard_edge;
        let num_vertices = shard_edge.num_vertices();
        let num_shards = shard_edge.num_shards();
        let shard_len = shard.len();

        pl.start_with(format_args!(
            "Generating graph for shard {}/{}...",
            shard_index + 1,
            num_shards,
        ));

        let mut xor_graph = XorGraph::<SigVal<E::LocalSig, V>>::new(num_vertices);
        for &sig_val in shard.iter() {
            inspect(&sig_val);
            let local_sig = shard_edge.local_sig(sig_val.sig);
            for (side, &v) in shard_edge.local_edge(local_sig).iter().enumerate() {
                xor_graph.add(
                    v,
                    SigVal {
                        sig: local_sig,
                        val: sig_val.val,
                    },
                    side,
                );
            }
        }
        pl.done_with_count(shard.len());

        // We are using a consuming iterator over the shard store, so this
        // drop will free the memory used by the signatures
        drop(shard);

        assert!(
            !xor_graph.overflow,
            "Degree overflow for shard {}/{}",
            shard_index + 1,
            num_shards
        );

        if self.failed.load(Ordering::Relaxed) {
            return Err(());
        }

        let mut visit_stack = DoubleStack::<E::Vertex>::new(num_vertices);

        pl.start_with(format_args!(
            "Peeling graph for shard {}/{} by signatures (low-mem)...",
            shard_index + 1,
            num_shards
        ));

        // Preload all vertices of degree one in the visit stack
        for (v, degree) in xor_graph.degrees().enumerate() {
            if degree == 1 {
                visit_stack.push_lower(E::Vertex::as_from(v));
            }
        }

        while let Some(v) = visit_stack.pop_lower() {
            let v: usize = v.as_to();
            if xor_graph.degree(v) == 0 {
                continue;
            }
            let (sig_val, side) = xor_graph.edge_and_side(v);
            xor_graph.zero(v);
            visit_stack.push_upper(E::Vertex::as_from(v));

            let e = self.shard_edge.local_edge(sig_val.sig);
            remove_edge!(xor_graph, e, side, sig_val, visit_stack, push_lower, |v| {
                E::Vertex::as_from(v)
            });
        }

        pl.done();

        if shard_len != visit_stack.upper_len() {
            pl.debug(format_args!(
                "Peeling failed for shard {}/{} (peeled {} out of {} edges, {:.2}% unpeeled)",
                shard_index + 1,
                num_shards,
                visit_stack.upper_len(),
                shard_len,
                100.0 * (shard_len - visit_stack.upper_len()) as f64 / shard_len as f64,
            ));
            return Err(());
        }

        self.assign(
            shard_index,
            data,
            visit_stack.iter_upper().map(|&v| {
                let (sig_val, side) = xor_graph.edge_and_side(v.as_to());
                ((sig_val.sig, get_val(shard_edge, sig_val)), side as u8)
            }),
            pl,
        );

        Ok(())
    }

    /// Solves a shard of given index using augmented peeling, and stores the
    /// solution in the given data.
    ///
    /// The graph stores signature/value pairs together with the index of their
    /// edge, which is needed to perform removals; whenever peeling gets stuck,
    /// we remove the first live edge in shard order and continue peeling. Since
    /// shards are sorted by the segment of the first vertex of their edges,
    /// the removed edge lies in the leftmost segment containing live edges,
    /// and peeling resumes from the hole left by the removal, as at the
    /// lightly loaded left end of a fuse graph. The procedure is a transposed
    /// form of the inactivation decoding of Raptor codes (see
    /// [`FuseAug3Shards`]).
    ///
    /// At the end, every vertex that is incident to some edge but is not the
    /// pivot of a peeled edge is *lost*: its value can be chosen freely, and
    /// the values of the lost vertices determine, by back-substitution, the
    /// values of all pivots. Each removed edge is thus a linear equation in
    /// the lost vertices; moreover, only vertices lost after the first
    /// removal can appear in such equations, as removed edges depend only on
    /// the pivots of edges peeled after the first removal. We compute the
    /// coefficients of the equations for the most recently lost vertices, in
    /// blocks of 256 vertices, and solve the resulting small dense system,
    /// starting with 32 more unknowns than removed edges, rounded up to a
    /// block (almost always enough), and doubling the number of blocks until
    /// the system is solvable or the lost vertices are exhausted.
    ///
    /// Without the cap on the number of unknowns (four times the number of
    /// removed edges, plus 2048) the solver would be exact, that is, it would
    /// fail only on unsolvable systems; the cap makes attempts on unsolvable
    /// systems fail fast.
    fn aug_shard<
        V: BinSafe,
        G: Fn(&E, SigVal<E::LocalSig, V>) -> D::Value + Send + Sync,
        H: Fn(&SigVal<S, V>) + Send + Sync,
    >(
        &self,
        shard_index: usize,
        shard: Arc<Vec<SigVal<S, V>>>,
        mut data: ShardData<'_, D>,
        get_val: &G,
        inspect: &H,
        pl: &mut impl ProgressLog,
    ) -> Result<(), ()>
    where
        SigVal<E::LocalSig, V>: BitXor + BitXorAssign + Default,
    {
        const BLOCK_WORDS: usize = 4;
        let shard_edge = &self.shard_edge;
        let num_vertices = shard_edge.num_vertices();
        let num_shards = shard_edge.num_shards();
        let num_edges = shard.len();

        pl.start_with(format_args!(
            "Generating graph for shard {}/{}...",
            shard_index + 1,
            num_shards
        ));

        // Augmented peeling needs both the signature/value pair of an edge,
        // to peel it, and its index, to find the first live edge when it gets
        // stuck, so we XOR both in the graph
        let mut xor_graph =
            XorGraph::<IndexedSigVal<SigVal<E::LocalSig, V>, E::Vertex>>::new(num_vertices);
        for (edge_index, sig_val) in shard.iter().enumerate() {
            inspect(sig_val);
            let local_sig = shard_edge.local_sig(sig_val.sig);
            let x = IndexedSigVal {
                sig_val: SigVal {
                    sig: local_sig,
                    val: sig_val.val,
                },
                index: E::Vertex::as_from(edge_index),
            };
            for (side, &v) in shard_edge.local_edge(local_sig).iter().enumerate() {
                xor_graph.add(v, x, side);
            }
        }
        pl.done_with_count(num_edges);

        assert!(
            !xor_graph.overflow,
            "Degree overflow for shard {}/{}",
            shard_index + 1,
            num_shards
        );

        if self.failed.load(Ordering::Relaxed) {
            return Err(());
        }

        pl.start_with(format_args!(
            "Peeling graph for shard {}/{} by signatures (augmented)...",
            shard_index + 1,
            num_shards
        ));

        let value = |sig_val: SigVal<E::LocalSig, V>| get_val(shard_edge, sig_val);

        let mut visit_stack = Vec::<E::Vertex>::with_capacity(num_vertices / 3);
        let mut sig_vals_stack = FastStack::<SigVal<E::LocalSig, V>>::new(num_edges);
        let mut sides_stack = FastStack::<u8>::new(num_edges);
        let mut dead: BitVec = BitVec::new(num_edges);
        let mut removed = Vec::<SigVal<E::LocalSig, V>>::new();
        let mut lost = Vec::<E::Vertex>::new();
        // Number of edges peeled before the first removal
        let mut num_peeled_before = 0;
        let mut next_removal = 0;

        for (v, degree) in xor_graph.degrees().enumerate() {
            if degree == 1 {
                visit_stack.push(E::Vertex::as_from(v));
            }
        }

        loop {
            while let Some(v) = visit_stack.pop() {
                let v: usize = v.as_to();
                if xor_graph.degree(v) == 0 {
                    continue;
                }
                let (x, side) = xor_graph.edge_and_side(v);
                xor_graph.zero(v);
                sig_vals_stack.push(x.sig_val);
                sides_stack.push(side as u8);
                dead.set(x.index.as_to(), true);
                for (s, &u) in shard_edge.local_edge(x.sig_val.sig).iter().enumerate() {
                    if s == side {
                        continue;
                    }
                    match xor_graph.degree(u) {
                        2 => visit_stack.push(E::Vertex::as_from(u)),
                        1 if !removed.is_empty() => lost.push(E::Vertex::as_from(u)),
                        _ => {}
                    }
                    xor_graph.remove(u, x, s);
                }
            }

            if sig_vals_stack.len() + removed.len() == num_edges {
                break;
            }

            // Stuck: we remove the first live edge in shard order
            while dead[next_removal] {
                next_removal += 1;
            }
            if removed.is_empty() {
                num_peeled_before = sig_vals_stack.len();
            }
            dead.set(next_removal, true);
            let sig_val = &shard[next_removal];
            let x = IndexedSigVal {
                sig_val: SigVal {
                    sig: shard_edge.local_sig(sig_val.sig),
                    val: sig_val.val,
                },
                index: E::Vertex::as_from(next_removal),
            };
            removed.push(x.sig_val);
            for (s, &u) in shard_edge.local_edge(x.sig_val.sig).iter().enumerate() {
                match xor_graph.degree(u) {
                    2 => visit_stack.push(E::Vertex::as_from(u)),
                    1 => lost.push(E::Vertex::as_from(u)),
                    _ => {}
                }
                xor_graph.remove(u, x, s);
            }
        }

        pl.done();
        drop(xor_graph);
        drop(visit_stack);
        drop(dead);
        // We are using a consuming iterator over the shard store, so this
        // drop will free the memory used by the signatures
        drop(shard);

        let num_removed = removed.len();
        let num_peeled = sig_vals_stack.len();
        // The peeled edges in reverse peeling order
        let peeled = || {
            sig_vals_stack
                .iter()
                .rev()
                .copied()
                .zip(sides_stack.iter().rev().copied())
        };

        if num_removed != 0 {
            if self.failed.load(Ordering::Relaxed) {
                return Err(());
            }
            if lost.len() < num_removed {
                pl.debug(format_args!(
                    "Augmented peeling failed for shard {}/{}: {} removed edges but only {} lost vertices",
                    shard_index + 1,
                    num_shards,
                    num_removed,
                    lost.len()
                ));
                return Err(());
            }

            pl.start_with(format_args!(
                "Eliminating peeled variables for shard {}/{} ({} removed edges, {} lost vertices)...",
                shard_index + 1,
                num_shards,
                num_removed,
                lost.len()
            ));

            // Removed equations depend only on the edges peeled after the
            // first removal (the first num_peeled - num_peeled_before in
            // reverse peeling order), and the vertices of these edges are
            // either their pivots or vertices lost after the first removal.
            //
            // We thus work in a compact array of slots: slot 0 is always zero,
            // slots 1..num_lost + 1 are the lost vertices, and the following
            // slots are the pivots of the tail in reverse peeling order. The
            // operands of a pivot are pivots of edges peeled later, and since
            // peeling proceeds as a wave through the segments, they are
            // usually close to it in the array.
            let num_tail = num_peeled - num_peeled_before;
            let num_lost = lost.len();
            let first_pivot = 1 + num_lost;
            let mut slot = vec![0_u32; num_vertices];
            for (i, &v) in lost.iter().enumerate() {
                let v: usize = v.as_to();
                slot[v] = (1 + i) as u32;
            }
            let tail: Vec<([usize; 3], usize)> = peeled()
                .take(num_tail)
                .map(|(sig_val, side)| (shard_edge.local_edge(sig_val.sig), side as usize))
                .collect();
            for (i, &(e, side)) in tail.iter().enumerate() {
                slot[e[side]] = (first_pivot + i) as u32;
            }
            let operands: Vec<[u32; 2]> = tail
                .iter()
                .map(|&(e, side)| {
                    let (a, b) = match side {
                        0 => (e[1], e[2]),
                        1 => (e[0], e[2]),
                        _ => (e[0], e[1]),
                    };
                    [slot[a], slot[b]]
                })
                .collect();
            drop(tail);
            let removed_slots: Vec<[u32; 3]> = removed
                .iter()
                .map(|sig_val| shard_edge.local_edge(sig_val.sig).map(|v| slot[v]))
                .collect();
            drop(slot);

            // We propagate the current values of the lost vertices (zero, or
            // random for filters) to get the constant terms of the removed
            // equations
            let mut vals = vec![D::Value::ZERO; first_pivot + num_tail];
            for (i, &v) in lost.iter().enumerate() {
                // SAFETY: lost vertices are within bounds of data
                vals[1 + i] = unsafe { data.get_value_unchecked(v.as_to()) };
            }
            for (i, ((sig_val, _), &[a, b])) in peeled().zip(&operands).enumerate() {
                vals[first_pivot + i] = value(sig_val) ^ vals[a as usize] ^ vals[b as usize];
            }
            let rhs: Vec<D::Value> = removed
                .iter()
                .zip(&removed_slots)
                .map(|(&sig_val, s)| {
                    value(sig_val) ^ vals[s[0] as usize] ^ vals[s[1] as usize] ^ vals[s[2] as usize]
                })
                .collect();
            drop(vals);
            drop(removed);

            // Unknown j is the j-th most recently lost vertex, in slot
            // num_lost - j. We cap the number of unknowns so that an
            // unsolvable system fails fast; solvable systems need almost
            // always just a few more unknowns than removed edges, so we start
            // with 32 more, rounded up to a block.
            let num_unknowns = num_lost.min(4 * num_removed + 2048);
            let unknown_slot = |j: usize| num_lost - j;
            let block_size = BLOCK_WORDS * 64;
            let max_blocks = num_unknowns.div_ceil(block_size);
            let mut coeffs = vec![[0_u64; BLOCK_WORDS]; first_pivot + num_tail];
            // Coefficients of the removed equations, block by block
            let mut blocks: Vec<Vec<[u64; BLOCK_WORDS]>> = vec![];
            let mut num_blocks = (num_removed + 32).div_ceil(block_size).min(max_blocks);
            let solution = loop {
                while blocks.len() < num_blocks {
                    let base = blocks.len() * block_size;
                    let top = (base + block_size).min(num_unknowns);
                    coeffs[1..first_pivot].fill([0; BLOCK_WORDS]);
                    for j in base..top {
                        let o = j - base;
                        coeffs[unknown_slot(j)][o / 64] |= 1 << (o % 64);
                    }
                    let (head, pivots) = coeffs.split_at_mut(first_pivot);
                    for (i, &[a, b]) in operands.iter().enumerate() {
                        let (a, b) = (a as usize, b as usize);
                        let ca = if a < first_pivot {
                            head[a]
                        } else {
                            pivots[a - first_pivot]
                        };
                        let cb = if b < first_pivot {
                            head[b]
                        } else {
                            pivots[b - first_pivot]
                        };
                        pivots[i] = std::array::from_fn(|w| ca[w] ^ cb[w]);
                    }
                    blocks.push(
                        removed_slots
                            .iter()
                            .map(|s| {
                                let [c0, c1, c2] = s.map(|x| coeffs[x as usize]);
                                std::array::from_fn(|w| c0[w] ^ c1[w] ^ c2[w])
                            })
                            .collect(),
                    );
                }

                let row_words = blocks.len() * BLOCK_WORDS;
                let mut rows = vec![0_u64; num_removed * row_words];
                for (b, block) in blocks.iter().enumerate() {
                    for (i, c) in block.iter().enumerate() {
                        let start = i * row_words + b * BLOCK_WORDS;
                        rows[start..start + BLOCK_WORDS].copy_from_slice(c);
                    }
                }
                let mut block_rhs = rhs.clone();
                let num_vars = (blocks.len() * block_size).min(num_unknowns);
                match crate::utils::mod2_sys::dense_gaussian_elimination(
                    &mut rows,
                    &mut block_rhs,
                    num_removed,
                    row_words,
                    num_vars,
                ) {
                    Some(solution) => break solution,
                    None if blocks.len() == max_blocks => {
                        pl.debug(format_args!(
                            "Augmented peeling failed for shard {}/{}: unsolvable system",
                            shard_index + 1,
                            num_shards,
                        ));
                        return Err(());
                    }
                    None => num_blocks = (2 * blocks.len()).min(max_blocks),
                }
            };
            pl.done_with_count(num_removed);

            // The solution is the delta to apply to the unknowns
            for (j, &x) in solution.iter().enumerate() {
                let v: usize = lost[num_lost - 1 - j].as_to();
                // SAFETY: lost vertices are within bounds of data
                unsafe {
                    data.set_value_unchecked(v, data.get_value_unchecked(v) ^ x);
                }
            }
        }

        if self.failed.load(Ordering::Relaxed) {
            return Err(());
        }

        pl.start_with(format_args!(
            "Assigning values for shard {}/{}...",
            shard_index + 1,
            num_shards
        ));
        for (sig_val, side) in peeled() {
            let e = shard_edge.local_edge(sig_val.sig);
            let side = side as usize;
            // SAFETY: vertex indices from local_edge are guaranteed within
            // bounds of data by the ShardEdge contract; side is always 0, 1,
            // or 2.
            unsafe {
                let xor = match side {
                    0 => data.get_value_unchecked(e[1]) ^ data.get_value_unchecked(e[2]),
                    1 => data.get_value_unchecked(e[0]) ^ data.get_value_unchecked(e[2]),
                    2 => data.get_value_unchecked(e[0]) ^ data.get_value_unchecked(e[1]),
                    _ => core::hint::unreachable_unchecked(),
                };
                data.set_value_unchecked(e[side], value(sig_val) ^ xor);
            }
        }
        pl.done();

        Ok(())
    }

    /// Perform assignment of values based on peeling data.
    ///
    /// This method might be called after a successful peeling procedure, or
    /// after a linear solver has been used to solve the remaining edges.
    ///
    /// `sigs_vals_sides` is an iterator returning pairs of signature/value pairs
    /// and sides in reverse peeling order.
    fn assign(
        &self,
        shard_index: usize,
        mut data: ShardData<'_, D>,
        sigs_vals_sides: impl Iterator<Item = ((E::LocalSig, D::Value), u8)>,
        pl: &mut impl ProgressLog,
    ) where
        for<'a> ShardData<'a, D>: SliceByValueMut,
    {
        if self.failed.load(Ordering::Relaxed) {
            return;
        }

        pl.start_with(format_args!(
            "Assigning values for shard {}/{}...",
            shard_index + 1,
            self.shard_edge.num_shards()
        ));

        for ((sig, val), side) in sigs_vals_sides {
            let edge = self.shard_edge.local_edge(sig);
            let side = side as usize;
            // SAFETY: vertex indices from local_edge are guaranteed within
            // bounds of data by the ShardEdge contract; side is always
            // 0, 1, or 2 because it encodes a hyperedge vertex index.
            unsafe {
                let xor = match side {
                    0 => data.get_value_unchecked(edge[1]) ^ data.get_value_unchecked(edge[2]),
                    1 => data.get_value_unchecked(edge[0]) ^ data.get_value_unchecked(edge[2]),
                    2 => data.get_value_unchecked(edge[0]) ^ data.get_value_unchecked(edge[1]),
                    _ => core::hint::unreachable_unchecked(),
                };

                data.set_value_unchecked(edge[side], val ^ xor);
            }
        }
        pl.done();
    }
}

#[cfg(test)]
mod retry_state_tests {
    use super::*;

    fn retry_state() -> RetryState {
        RetryState {
            prng: SmallRng::seed_from_u64(0),
            dup_count: 0,
            local_dup_count: 0,
            max_shard_too_big: 0,
            unsolvable_count: 0,
        }
    }

    /// The `MaxShardTooBig` retry counter is capped: the first 99 occurrences
    /// are retried, the 100th is fatal, so a pathological configuration cannot
    /// loop forever. The cap does not depend on augmented peeling.
    #[test]
    fn max_shard_too_big_is_bounded() {
        for aug in [false, true] {
            let mut pl = no_logs![];
            let mut rs = retry_state();
            for i in 0..99 {
                let r = rs.handle_solve_result(
                    Err::<(), _>(SolveError::MaxShardTooBig.into()),
                    aug,
                    &mut pl,
                );
                assert!(matches!(r, Ok(None)), "attempt {i} should be retried");
            }
            let r = rs.handle_solve_result(
                Err::<(), _>(SolveError::MaxShardTooBig.into()),
                aug,
                &mut pl,
            );
            assert!(
                matches!(
                    r.unwrap_err().downcast_ref::<BuildError>(),
                    Some(BuildError::MaxShardTooBig)
                ),
                "the 100th MaxShardTooBig must be fatal"
            );
        }
    }

    /// The check for duplicate signatures is forced after three unsolvable
    /// shards, or twenty with augmented peeling.
    #[test]
    fn unsolvable_shard_forces_dup_check() {
        for (aug, threshold) in [
            (false, RetryState::DUP_CHECK_ATTEMPTS),
            (true, RetryState::DUP_CHECK_AUG_ATTEMPTS),
        ] {
            let mut pl = no_logs![];
            let mut rs = retry_state();
            for _ in 0..threshold {
                assert!(!rs.forces_dup_check(aug));
                let r = rs.handle_solve_result(
                    Err::<(), _>(SolveError::UnsolvableShard.into()),
                    aug,
                    &mut pl,
                );
                assert!(matches!(r, Ok(None)));
            }
            assert!(rs.forces_dup_check(aug));
        }
    }

    /// The `UnsolvableShard` retry counter is capped, too, and the 100th
    /// failure (the 1000th with augmented peeling) returns a typed
    /// error instead of panicking.
    #[test]
    fn unsolvable_shard_is_bounded() {
        for (aug, max_attempts) in [
            (false, RetryState::MAX_ATTEMPTS),
            (true, RetryState::MAX_AUG_ATTEMPTS),
        ] {
            let mut pl = no_logs![];
            let mut rs = retry_state();
            for i in 0..max_attempts - 1 {
                let r = rs.handle_solve_result(
                    Err::<(), _>(SolveError::UnsolvableShard.into()),
                    aug,
                    &mut pl,
                );
                assert!(matches!(r, Ok(None)), "attempt {i} should be retried");
            }
            let r = rs.handle_solve_result(
                Err::<(), _>(SolveError::UnsolvableShard.into()),
                aug,
                &mut pl,
            );
            assert!(
                matches!(
                    r.unwrap_err().downcast_ref::<BuildError>(),
                    Some(BuildError::UnsolvableShard)
                ),
                "the {max_attempts}th UnsolvableShard must be fatal"
            );
        }
    }

    /// The shard-size acceptance threshold is the maximum of the ε-cost
    /// term and a statistical term covering the natural fluctuation of
    /// the maximum shard size.
    #[test]
    fn max_shard_too_big_scales_with_eps() {
        // Fuse-like regime: 10⁹ keys in 100 shards, average 10⁷. The
        // ε-cost term dominates: tolerance = 5·0.001·10⁷ = 50000.
        assert!(!max_shard_too_big(
            10_050_000,
            1_000_000_000,
            100,
            1.0,
            0.001
        ));
        assert!(max_shard_too_big(
            10_060_000,
            1_000_000_000,
            100,
            1.0,
            0.001
        ));
        // Small shards: 800000 keys in 16 shards, average 50000. The
        // statistical term dominates: tolerance = 2.5·√(50000·ln 16) ≈
        // 930, so a typical maximum (≈ average + 400) is accepted—the
        // old 0.5% rule rejected it about 60 times per build—while a
        // pathological 4% imbalance is still rejected.
        assert!(!max_shard_too_big(50_500, 800_000, 16, 1.0, 0.001));
        assert!(max_shard_too_big(52_000, 800_000, 16, 1.0, 0.001));
        // Correlated edges: 369548742 edges in 32 shards, average 11548398,
        // with keys having 1, 2, 3, or 131 edges in proportions 9:56:34:1. The
        // standard deviation of a shard size is √50 times larger, and the
        // largest shard exceeds the average by 0.43% on average, and by more
        // than 0.5% in 22% of the cases.
        let too_big = |excess: f64, clump| {
            let max_shard = (11_548_398.0 * (1.0 + excess)) as usize;
            max_shard_too_big(max_shard, 369_548_742, 32, clump, 0.001)
        };
        assert!(too_big(0.006, 1.0));
        assert!(!too_big(0.006, 50.0));
        assert!(!too_big(0.009, 50.0));
        assert!(too_big(0.012, 50.0));
    }
}
