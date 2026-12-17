/*
 * SPDX-FileCopyrightText: 2025 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

use value_traits::slices::SliceByValue;

use super::shard_edge::FuseAug3Shards;
use crate::bits::BitFieldVec;
use crate::func::shard_edge::ShardEdge;
use crate::traits::Word;
use crate::utils::*;
use mem_dbg::*;
use std::borrow::Borrow;

/// Static functions with low space overhead, fast parallel construction, and
/// fast queries.
///
/// *Static functions* map keys to values, but they do not store the keys:
/// querying a static function with a key outside of the original set will lead
/// to an arbitrary result. Another name for static functions is *retrieval data
/// structure*. Values are retrieved using the [`get`] method.
///
/// In exchange, static functions have a very low space overhead, and make it
/// possible to store the association between keys and values just in the space
/// required by the values (with a small overhead).
///
/// This structure has been described by Sebastiano Vigna in “[ε–Cost Sharding:
/// Scaling Hypergraph–Based Data Structures to Trillions of Keys]”, 2026. Space
/// overhead with respect to the optimum depends on the [`ShardEdge`] type. The
/// default is [`FuseAug3Shards`], which provides a space overhead of about
/// 10.5% for large key sets (from about two billion keys), and slightly more
/// for smaller key sets. Details on other possible [`ShardEdge`]
/// implementations can be found in the [`shard_edge`] module documentation.
///
/// **Functions with more than ten billion keys must use full local
/// signatures**, that is, [`FuseAug3FullSigs`] in place of the default: with
/// 64-bit local signatures, beyond that size the probability that a
/// construction attempt fails because two keys have the same local signature
/// becomes significant, and grows quickly with the number of keys, so the
/// construction of a function with more than [`MAX_LOCAL_SIG_FUNC_KEYS`] keys
/// using the default fails as soon as the number of keys is known. Full
/// signatures make construction about 10% slower, but they have no effect on
/// query time.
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
/// The `vfunc` binary (`cli` feature) builds and serializes instances of
/// this structure.
///
/// # Alternatives
///
/// - [`VFunc2`] and [`CompVFunc`] use less space when the distribution of
///   values is skewed.
///
/// - [`PHunc`] stores values in an array indexed by a minimal perfect hash
///   function: its space overhead is less than two bits per key, whatever
///   the size of the values, so it uses less space when values have more
///   than about twenty bits. Moreover, its values can be of any type, its
///   constructors read keys and values from lenders just once, and it
///   provides the position of the value of a key, which can be reused to
///   access other data associated with the keys. A query needs two memory
///   accesses, rather than three, but they are dependent.
///
/// - [`VFilter`] uses a [`VFunc`] to provide approximate membership.
///
/// - [`SignedFunc`] wraps a [`VFunc`] mapping each key to its index in the
///   input, adding hashes that reject (with high probability) keys outside the
///   original set; it cannot wrap a [`VFunc2`] or a [`CompVFunc`].
///
/// - [`PHastR`] uses much less space than a [`VFunc`] mapping keys to their
///   index if any bijection between the keys and [0 . . *n*) is sufficient.
///
/// - [`LcpMmphfInt`]/[`LcpMmphf`] map sorted keys to their rank.
///
/// # Generics
///
/// * `K` - the type of the keys; it must implement [`ToSig`], which is
///   implemented for primitive integer types, `str`, `String`, `&str`,
///   `&String`, and slices of primitive integer types.
///
/// * `D` - the backend storing the function data; the output type is its
///   value type `D::Value`, which can be any unsigned type. The backend can
///   be a [`BitFieldVec<Box<[W]>>`](crate::bits::BitFieldVec) or a
///   `Box<[W]>`, where `W` is the value type. In the first case, the data
///   is stored using exactly the number of bits needed, but access is slightly
///   slower, while in the second case the data is stored in a boxed slice of
///   `W`, thus forcing the number of bits to the number of bits of `W`, but
///   access will be faster. Note that for most bit sizes in the first case on
///   some architectures you can use [`TryIntoUnaligned`] to convert the
///   function into one using [unaligned reads] for faster queries.
///
/// * `S` - the signature type. The default is `[u64; 2]`. You can switch to
///   `[u64; 1]`, together with `E` = [`Fuse3NoShards`] (the only logic
///   supporting 64-bit signatures), for slightly faster construction and
///   queries, but the construction will not scale beyond 2³² vertices (about
///   3.8 billion keys).
///
/// * `E` - the sharding and edge logic type. The default is [`FuseAug3Shards`].
///   For small sets of keys you might try [`Fuse3NoShards`], possibly
///   coupled with `[u64; 1]` signatures. Functions with more than ten
///   billion keys must use [`FuseAug3FullSigs`] (see above).
///
/// # Examples
///
/// See [`try_new`].
///
/// [`get`]: VFunc::get
/// [ε–Cost Sharding: Scaling Hypergraph–Based Data Structures to Trillions of Keys]: https://arxiv.org/abs/2503.18397
/// [`shard_edge`]: crate::func::shard_edge
/// [`try_new`]: VFunc::try_new
/// [ε-serde]: https://crates.io/crates/epserde
/// [unaligned reads]: BitFieldVec::get_unaligned
/// [`FuseAug3FullSigs`]: crate::func::shard_edge::FuseAug3FullSigs
/// [`MAX_LOCAL_SIG_FUNC_KEYS`]: crate::func::shard_edge::MAX_LOCAL_SIG_FUNC_KEYS
/// [`serde`]: https://crates.io/crates/serde
/// [`Fuse3NoShards`]: crate::func::shard_edge::Fuse3NoShards
/// [`VBuilder`]: crate::func::VBuilder
/// [`VFunc2`]: crate::func::VFunc2
/// [`CompVFunc`]: crate::func::CompVFunc
/// [`PHunc`]: crate::func::PHunc
/// [`VFilter`]: crate::dict::VFilter
/// [`SignedFunc`]: crate::func::SignedFunc
/// [`PHastR`]: crate::func::PHastR
/// [`LcpMmphfInt`]: crate::func::LcpMmphfInt
/// [`LcpMmphf`]: crate::func::LcpMmphf
#[doc(alias("static", "function", "retrieval"))]
#[derive(Debug, MemSize, MemDbg)]
#[cfg_attr(
    feature = "epserde",
    derive(epserde::Epserde),
    epserde(checkable, no_bit_scan, no_utf8_scan),
    epserde(phantom(K, S))
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VFunc<K: ?Sized, D, S = [u64; 2], E = FuseAug3Shards> {
    pub(crate) shard_edge: E,
    pub(crate) seed: u64,
    pub(crate) num_keys: usize,
    pub(crate) data: D,
    // A function-pointer marker does not own K and S, so the auto traits
    // depend only on the other fields, and it works for unsized K
    pub(crate) _marker: std::marker::PhantomData<(fn() -> K, fn() -> S)>,
}

// Clone is implemented by hand, as a derived implementation would require K
// to implement Clone, too (e.g., str is not Clone)
impl<K: ?Sized, D: Clone, S, E: Clone> Clone for VFunc<K, D, S, E> {
    fn clone(&self) -> Self {
        Self {
            shard_edge: self.shard_edge.clone(),
            seed: self.seed,
            num_keys: self.num_keys,
            data: self.data.clone(),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<K: ?Sized, D, S, E> VFunc<K, D, S, E> {
    /// Returns the number of keys in the function.
    pub const fn len(&self) -> usize {
        self.num_keys
    }

    /// Returns whether the function has no keys.
    pub const fn is_empty(&self) -> bool {
        self.num_keys == 0
    }

    /// Returns the seed used to compute the signatures of the keys.
    ///
    /// The signatures passed to [`get_by_sig`] must be computed with this
    /// seed, that is, as `K::to_sig(key, func.seed())`.
    ///
    /// [`get_by_sig`]: VFunc::get_by_sig
    pub const fn seed(&self) -> u64 {
        self.seed
    }
}

impl<K: ?Sized, W: Word, S: Sig, E: ShardEdge<S, 3>> VFunc<K, BitFieldVec<Box<[W]>>, S, E> {
    /// Creates a VFunc with zero keys.
    ///
    /// The backend has bit width zero, so [`get`](VFunc::get) returns zero
    /// for every key.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            shard_edge: E::default(),
            seed: 0,
            num_keys: 0,
            data: BitFieldVec::<Vec<W>>::new(0, 0).into(),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<K: ?Sized + ToSig<S>, D: SliceByValue<Value: Word + BinSafe>, S: Sig, E: ShardEdge<S, 3>>
    VFunc<K, D, S, E>
{
    /// Returns the value associated with the given signature, or a random value
    /// if the signature is not the signature of a key.
    ///
    /// The signature must be computed using the [seed](VFunc::seed) of the
    /// function. This method is mainly useful in the construction of compound
    /// functions.
    #[inline]
    pub fn get_by_sig(&self, sig: S) -> D::Value {
        let edge = self.shard_edge.edge(sig);
        // SAFETY: The ShardEdge implementation guarantees that all indices
        // returned by edge() are within bounds of self.data. This invariant
        // is established during construction by VBuilder, which ensures the
        // data array is sized according to the ShardEdge's num_vertices()
        unsafe {
            self.data.get_value_unchecked(edge[0])
                ^ self.data.get_value_unchecked(edge[1])
                ^ self.data.get_value_unchecked(edge[2])
        }
    }

    /// Returns the value associated with the given key, or a random value if the
    /// key is not present.
    #[inline(always)]
    pub fn get(&self, key: impl Borrow<K>) -> D::Value {
        self.get_by_sig(K::to_sig(key.borrow(), self.seed))
    }
}

// ── Aligned ↔ Unaligned conversions ─────────────────────────────────

use crate::traits::{TryIntoUnaligned, Unaligned};

impl<K: ?Sized, W: Word, S: Sig, E: ShardEdge<S, 3>> TryIntoUnaligned
    for VFunc<K, BitFieldVec<Box<[W]>>, S, E>
{
    type Unaligned = VFunc<K, Unaligned<BitFieldVec<Box<[W]>>>, S, E>;
    fn try_into_unaligned(
        self,
    ) -> Result<Self::Unaligned, crate::traits::UnalignedConversionError> {
        Ok(VFunc {
            shard_edge: self.shard_edge,
            seed: self.seed,
            num_keys: self.num_keys,
            data: self.data.try_into_unaligned()?,
            _marker: std::marker::PhantomData,
        })
    }
}

impl<K: ?Sized, W: Word, S: Sig, E: ShardEdge<S, 3>>
    From<Unaligned<VFunc<K, BitFieldVec<Box<[W]>>, S, E>>>
    for VFunc<K, BitFieldVec<Box<[W]>>, S, E>
{
    fn from(vf: Unaligned<VFunc<K, BitFieldVec<Box<[W]>>, S, E>>) -> Self {
        VFunc {
            shard_edge: vf.shard_edge,
            seed: vf.seed,
            num_keys: vf.num_keys,
            data: BitFieldVec::from(vf.data),
            _marker: std::marker::PhantomData,
        }
    }
}

// ── Constructors (require rayon) ──────────────────────────────────

#[cfg(feature = "rayon")]
mod build {
    use super::*;
    use crate::func::{VBuilder, check_num_values};
    use crate::traits::bit_field_slice::BitFieldSliceMut;
    use anyhow::Result;
    use core::error::Error;
    use dsi_progress_logger::ProgressLog;
    use lender::*;
    use rdst::RadixKey;
    use std::ops::{BitXor, BitXorAssign};
    use value_traits::slices::SliceByValueMut;

    impl<
        K: ?Sized + ToSig<S> + std::fmt::Debug,
        W: Word + BinSafe,
        S: Sig + Send + Sync,
        E: ShardEdge<S, 3> + MemSize + FlatType,
    > VFunc<K, Box<[W]>, S, E>
    where
        Box<[W]>: MemSize + FlatType,
        SigVal<S, W>: RadixKey,
        SigVal<E::LocalSig, W>: BitXor + BitXorAssign,
    {
        /// Builds a [`VFunc`] with a `Box<[W]>` backend from keys and values
        /// using default [`VBuilder`] settings.
        ///
        /// This is a convenience wrapper around
        /// [`try_new_with_builder`] with
        /// `VBuilder::default()`.
        ///
        /// If keys and values are available as slices, [`try_par_new`]
        /// parallelizes the hash computation for faster construction.
        ///
        /// * `keys` and `values` -
        ///   [`FallibleRewindableLender`]s, aligned (one value per key,
        ///   same order). The values lender may return more values than
        ///   there are keys (in particular, it may be infinite); the
        ///   extra values are ignored. If it returns fewer values, a
        ///   [`MismatchedKeysAndValues`] error is returned.
        ///   The [`lenders`] module provides easy ways to build such
        ///   lenders.
        ///
        /// [`MismatchedKeysAndValues`]: crate::func::BuildError::MismatchedKeysAndValues
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::VFunc;
        /// # use dsi_progress_logger::no_logs;
        /// # use sux::utils::FromCloneableIntoIterator;
        /// let func = <VFunc<usize, Box<[u8]>>>::try_new(
        ///     FromCloneableIntoIterator::new(0..100),
        ///     FromCloneableIntoIterator::new(0..100_u8),
        ///     no_logs![],
        /// )?;
        ///
        /// for i in 0..100_u8 {
        ///     assert_eq!(i, func.get(&(i as usize)));
        /// }
        /// # Ok(())
        /// # }
        /// # #[cfg(not(feature = "rayon"))]
        /// # fn main() {}
        /// ```
        ///
        /// [`try_new_with_builder`]: Self::try_new_with_builder
        /// [`try_par_new`]: Self::try_par_new
        pub fn try_new<B: ?Sized + Borrow<K>>(
            keys: impl FallibleRewindableLender<
                RewindError: Error + Send + Sync + 'static,
                Error: Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
            values: impl FallibleRewindableLender<
                RewindError: Error + Send + Sync + 'static,
                Error: Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend W>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self>
        where
            for<'a> <<Box<[W]> as SliceByValueMut>::ChunksMut<'a> as Iterator>::Item:
                BitFieldSliceMut,
            for<'a> <Box<[W]> as SliceByValueMut>::ChunksMut<'a>: Send,
            for<'a> <<Box<[W]> as SliceByValueMut>::ChunksMut<'a> as Iterator>::Item: Send,
        {
            Self::try_new_with_builder(keys, values, VBuilder::default(), pl)
        }

        /// Builds a [`VFunc`] with a `Box<[W]>` backend from keys and values
        /// using the given [`VBuilder`] configuration.
        ///
        /// The builder controls construction parameters such as [offline
        /// mode], [thread count],
        /// [sharding overhead], and [PRNG seed].
        ///
        /// See also [`try_par_new_with_builder`]
        /// for parallel hash computation from slices.
        ///
        /// * `keys` and `values` -
        ///   [`FallibleRewindableLender`]s, aligned (one value per key,
        ///   same order). The values lender may return more values than
        ///   there are keys (in particular, it may be infinite); the
        ///   extra values are ignored. If it returns fewer values, a
        ///   [`MismatchedKeysAndValues`] error is returned.
        ///   The [`lenders`] module provides easy ways to build such
        ///   lenders.
        ///
        /// [`MismatchedKeysAndValues`]: crate::func::BuildError::MismatchedKeysAndValues
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::{VBuilder, VFunc};
        /// # use dsi_progress_logger::no_logs;
        /// # use sux::utils::FromCloneableIntoIterator;
        /// let func = <VFunc<usize, Box<[u8]>>>::try_new_with_builder(
        ///     FromCloneableIntoIterator::new(0..100),
        ///     FromCloneableIntoIterator::new(0..100_u8),
        ///     VBuilder::default().offline(true),
        ///     no_logs![],
        /// )?;
        ///
        /// for i in 0..100_u8 {
        ///     assert_eq!(i, func.get(&(i as usize)));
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
        pub fn try_new_with_builder<B: ?Sized + Borrow<K>>(
            keys: impl FallibleRewindableLender<
                RewindError: Error + Send + Sync + 'static,
                Error: Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
            values: impl FallibleRewindableLender<
                RewindError: Error + Send + Sync + 'static,
                Error: Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend W>,
            builder: VBuilder<Box<[W]>, S, E>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self>
        where
            for<'a> <<Box<[W]> as SliceByValueMut>::ChunksMut<'a> as Iterator>::Item:
                BitFieldSliceMut,
            for<'a> <Box<[W]> as SliceByValueMut>::ChunksMut<'a>: Send,
            for<'a> <<Box<[W]> as SliceByValueMut>::ChunksMut<'a> as Iterator>::Item: Send,
        {
            builder
                .try_build_func(keys, values, |_, len| vec![W::ZERO; len].into(), pl)
                .map(|(func, _keys)| func)
        }

        /// Builds a [`VFunc`] with a `Box<[W]>` backend from in-memory key
        /// and value slices, parallelizing hash computation and store
        /// population with rayon, using default [`VBuilder`] settings.
        ///
        /// Each key is hashed on a rayon worker thread and deposited directly
        /// into its SigStore bucket. This is faster than
        /// [`try_new`] for large in-memory key sets.
        ///
        /// This is a convenience wrapper around
        /// [`try_par_new_with_builder`]
        /// with `VBuilder::default()`.
        ///
        /// If keys are produced sequentially (e.g., from a file), use
        /// [`try_new`] instead.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::VFunc;
        /// # use dsi_progress_logger::no_logs;
        /// let keys: Vec<u64> = (0..1000).collect();
        /// let values: Vec<u8> = (0..1000).map(|x| x as u8).collect();
        /// let func =
        ///     <VFunc<u64, Box<[u8]>>>::try_par_new(&keys, &values, no_logs![])?;
        /// for (i, &key) in keys.iter().enumerate() {
        ///     assert_eq!(func.get(key), i as u8);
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
            keys: &[impl Borrow<K> + Sync],
            values: &[W],
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self>
        where
            K: Sync,
            for<'a> <<Box<[W]> as SliceByValueMut>::ChunksMut<'a> as Iterator>::Item:
                BitFieldSliceMut,
            for<'a> <Box<[W]> as SliceByValueMut>::ChunksMut<'a>: Send,
            for<'a> <<Box<[W]> as SliceByValueMut>::ChunksMut<'a> as Iterator>::Item: Send,
        {
            Self::try_par_new_with_builder(keys, values, VBuilder::default(), pl)
        }

        /// Builds a [`VFunc`] with a `Box<[W]>` backend from in-memory key
        /// and value slices, parallelizing hash computation and store
        /// population with rayon, using the given [`VBuilder`] configuration.
        ///
        /// Each key is hashed on a rayon worker thread and deposited directly
        /// into its SigStore bucket. This is faster than
        /// [`try_new`] for large in-memory key sets.
        ///
        /// The builder controls construction parameters such as [offline
        /// mode], [thread count],
        /// [sharding overhead], and [PRNG seed].
        ///
        /// If keys are produced sequentially (e.g., from a file), use
        /// [`try_new_with_builder`] instead.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::{VFunc, VBuilder};
        /// # use dsi_progress_logger::no_logs;
        /// let keys: Vec<u64> = (0..1000).collect();
        /// let values: Vec<u8> = (0..1000).map(|x| x as u8).collect();
        /// let func =
        ///     <VFunc<u64, Box<[u8]>>>::try_par_new_with_builder(&keys, &values, VBuilder::default(), no_logs![])?;
        /// for (i, &key) in keys.iter().enumerate() {
        ///     assert_eq!(func.get(key), i as u8);
        /// }
        /// # Ok(())
        /// # }
        /// # #[cfg(not(feature = "rayon"))]
        /// # fn main() {}
        /// ```
        ///
        /// [`try_new`]: Self::try_new
        /// [offline mode]: VBuilder::offline
        /// [thread count]: VBuilder::max_num_threads
        /// [sharding overhead]: VBuilder::eps
        /// [PRNG seed]: VBuilder::seed
        /// [`try_new_with_builder`]: Self::try_new_with_builder
        pub fn try_par_new_with_builder(
            keys: &[impl Borrow<K> + Sync],
            values: &[W],
            builder: VBuilder<Box<[W]>, S, E>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self>
        where
            K: Sync,
            for<'a> <<Box<[W]> as SliceByValueMut>::ChunksMut<'a> as Iterator>::Item:
                BitFieldSliceMut,
            for<'a> <Box<[W]> as SliceByValueMut>::ChunksMut<'a>: Send,
            for<'a> <<Box<[W]> as SliceByValueMut>::ChunksMut<'a> as Iterator>::Item: Send,
        {
            check_num_values(keys.len(), values.len())?;
            builder.try_par_build_func(keys, &|i| values[i], |_, len| vec![W::ZERO; len].into(), pl)
        }
    }

    impl<
        K: ?Sized + ToSig<S> + std::fmt::Debug,
        W: Word + BinSafe,
        S: Sig + Send + Sync,
        E: ShardEdge<S, 3> + MemSize + FlatType,
    > VFunc<K, BitFieldVec<Box<[W]>>, S, E>
    where
        BitFieldVec<Box<[W]>>: MemSize + FlatType,
        SigVal<S, W>: RadixKey,
        SigVal<E::LocalSig, W>: BitXor + BitXorAssign,
    {
        /// Builds a [`VFunc`] with a [`BitFieldVec`] backend from keys and
        /// values using default [`VBuilder`] settings.
        ///
        /// This is a convenience wrapper around
        /// [`try_new_with_builder`] with
        /// `VBuilder::default()`.
        ///
        /// If keys and values are available as slices, [`try_par_new`]
        /// parallelizes the hash computation for faster construction.
        ///
        /// * `keys` and `values` -
        ///   [`FallibleRewindableLender`]s, aligned (one value per key,
        ///   same order). The values lender may return more values than
        ///   there are keys (in particular, it may be infinite); the
        ///   extra values are ignored. If it returns fewer values, a
        ///   [`MismatchedKeysAndValues`] error is returned.
        ///   The [`lenders`] module provides easy ways to build such
        ///   lenders.
        ///
        /// [`MismatchedKeysAndValues`]: crate::func::BuildError::MismatchedKeysAndValues
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::VFunc;
        /// # use sux::bits::BitFieldVec;
        /// # use dsi_progress_logger::no_logs;
        /// # use sux::utils::FromCloneableIntoIterator;
        /// let func = <VFunc<usize, BitFieldVec<Box<[usize]>>>>::try_new(
        ///     FromCloneableIntoIterator::new(0..100),
        ///     FromCloneableIntoIterator::new(0..100),
        ///     no_logs![],
        /// )?;
        ///
        /// for i in 0..100 {
        ///     assert_eq!(i, func.get(&i));
        /// }
        /// # Ok(())
        /// # }
        /// # #[cfg(not(feature = "rayon"))]
        /// # fn main() {}
        /// ```
        ///
        /// [`try_new_with_builder`]: Self::try_new_with_builder
        /// [`try_par_new`]: Self::try_par_new
        pub fn try_new<B: ?Sized + Borrow<K>>(
            keys: impl FallibleRewindableLender<
                RewindError: Error + Send + Sync + 'static,
                Error: Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
            values: impl FallibleRewindableLender<
                RewindError: Error + Send + Sync + 'static,
                Error: Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend W>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self> {
            Self::try_new_with_builder(keys, values, VBuilder::default(), pl)
        }

        /// Builds a [`VFunc`] with a [`BitFieldVec`] backend from keys and
        /// values using the given [`VBuilder`] configuration.
        ///
        /// The builder controls construction parameters such as [offline
        /// mode], [thread count],
        /// [sharding overhead], and [PRNG seed].
        ///
        /// See also [`try_par_new_with_builder`]
        /// for parallel hash computation from slices.
        ///
        /// * `keys` and `values` -
        ///   [`FallibleRewindableLender`]s, aligned (one value per key,
        ///   same order). The values lender may return more values than
        ///   there are keys (in particular, it may be infinite); the
        ///   extra values are ignored. If it returns fewer values, a
        ///   [`MismatchedKeysAndValues`] error is returned.
        ///   The [`lenders`] module provides easy ways to build such
        ///   lenders.
        ///
        /// [`MismatchedKeysAndValues`]: crate::func::BuildError::MismatchedKeysAndValues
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
        /// let func = <VFunc<usize, BitFieldVec<Box<[usize]>>>>::try_new_with_builder(
        ///     FromCloneableIntoIterator::new(0..100),
        ///     FromCloneableIntoIterator::new(0..100),
        ///     VBuilder::default().offline(true),
        ///     no_logs![],
        /// )?;
        ///
        /// for i in 0..100 {
        ///     assert_eq!(i, func.get(&i));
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
        pub fn try_new_with_builder<B: ?Sized + Borrow<K>>(
            keys: impl FallibleRewindableLender<
                RewindError: Error + Send + Sync + 'static,
                Error: Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend B>,
            values: impl FallibleRewindableLender<
                RewindError: Error + Send + Sync + 'static,
                Error: Error + Send + Sync + 'static,
            > + for<'lend> FallibleLending<'lend, Lend = &'lend W>,
            builder: VBuilder<BitFieldVec<Box<[W]>>, S, E>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self> {
            builder
                .try_build_func(keys, values, BitFieldVec::new_padded, pl)
                .map(|(func, _keys)| func)
        }

        /// Builds a [`VFunc`] with a [`BitFieldVec`] backend from in-memory
        /// key and value slices, parallelizing hash computation and store
        /// population with rayon, using default [`VBuilder`] settings.
        ///
        /// Each key is hashed on a rayon worker thread and deposited directly
        /// into its SigStore bucket. This is faster than
        /// [`try_new`] for large in-memory key sets.
        ///
        /// This is a convenience wrapper around
        /// [`try_par_new_with_builder`]
        /// with `VBuilder::default()`.
        ///
        /// If keys are produced sequentially (e.g., from a file), use
        /// [`try_new`] instead.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::VFunc;
        /// # use sux::bits::BitFieldVec;
        /// # use dsi_progress_logger::no_logs;
        /// let keys: Vec<u64> = (0..1000).collect();
        /// let values: Vec<usize> = (0..1000).collect();
        /// let func =
        ///     <VFunc<u64, BitFieldVec<Box<[usize]>>>>::try_par_new(&keys, &values, no_logs![])?;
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
            keys: &[impl Borrow<K> + Sync],
            values: &[W],
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self>
        where
            K: Sync,
        {
            Self::try_par_new_with_builder(keys, values, VBuilder::default(), pl)
        }

        /// Builds a [`VFunc`] with a [`BitFieldVec`] backend from in-memory
        /// key and value slices, parallelizing hash computation and store
        /// population with rayon, using the given [`VBuilder`] configuration.
        ///
        /// Each key is hashed on a rayon worker thread and deposited directly
        /// into its SigStore bucket. This is faster than
        /// [`try_new`] for large in-memory key sets.
        ///
        /// The builder controls construction parameters such as [offline
        /// mode], [thread count],
        /// [sharding overhead], and [PRNG seed].
        ///
        /// If keys are produced sequentially (e.g., from a file), use
        /// [`try_new_with_builder`] instead.
        ///
        /// # Examples
        ///
        /// ```rust
        /// # #[cfg(feature = "rayon")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use sux::func::{VFunc, VBuilder};
        /// # use sux::bits::BitFieldVec;
        /// # use dsi_progress_logger::no_logs;
        /// let keys: Vec<u64> = (0..1000).collect();
        /// let values: Vec<usize> = (0..1000).collect();
        /// let func =
        ///     <VFunc<u64, BitFieldVec<Box<[usize]>>>>::try_par_new_with_builder(
        ///         &keys, &values, VBuilder::default(), no_logs![],
        ///     )?;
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
        /// [offline mode]: VBuilder::offline
        /// [thread count]: VBuilder::max_num_threads
        /// [sharding overhead]: VBuilder::eps
        /// [PRNG seed]: VBuilder::seed
        /// [`try_new_with_builder`]: Self::try_new_with_builder
        pub fn try_par_new_with_builder(
            keys: &[impl Borrow<K> + Sync],
            values: &[W],
            builder: VBuilder<BitFieldVec<Box<[W]>>, S, E>,
            pl: &mut (impl ProgressLog + Clone + Send + Sync),
        ) -> Result<Self>
        where
            K: Sync,
        {
            check_num_values(keys.len(), values.len())?;
            builder.try_par_build_func(keys, &|i| values[i], BitFieldVec::new_padded, pl)
        }
    }
} // mod build
