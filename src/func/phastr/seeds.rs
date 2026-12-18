/*
 * SPDX-FileCopyrightText: 2026 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

//! The storage of the seeds of [`PHastR`].
//!
//! [`PHastR`]: super::PHastR

use crate::bits::{BitFieldVec, BitFieldVecU};
use crate::traits::{Backend, BitWidth};
use crate::utils::prefetch_index;
use value_traits::slices::{SliceByValue, SliceByValueMut};

/// Storage for the seeds of a level (query side).
///
/// Implementations are provided for `Box<[u8]>` (at most 8 bits per seed,
/// the fastest option), [`BitFieldVec`] (any width up to 16 bits),
/// [`BitFieldVecU`] (the same, with unaligned reads, obtained by
/// [`TryIntoUnaligned::try_into_unaligned`]), and for the corresponding
/// borrowed types obtained by ε-serde deserialization.
///
/// [`TryIntoUnaligned::try_into_unaligned`]: crate::traits::TryIntoUnaligned::try_into_unaligned
pub trait SeedStore {
    /// Returns the seed of index `i`.
    ///
    /// # Safety
    ///
    /// `i` must be smaller than the number of seeds.
    unsafe fn get_seed(&self, i: usize) -> usize;

    /// Prefetches all the memory read by [`get_seed`] for the seed of index
    /// `i` (by default, does nothing).
    ///
    /// Prefetching out of bounds is never unsafe, and neither is this
    /// method.
    ///
    /// [`get_seed`]: Self::get_seed
    #[inline(always)]
    fn prefetch_seed(&self, _i: usize) {}
}

/// Storage for the seeds of a level (construction side).
///
/// # Safety
///
/// The storage returned by [`from_seeds`] and [`from_byte_seeds`] must
/// contain all the given seeds: queries call [`SeedStore::get_seed`] on
/// every index smaller than the number of seeds. Moreover, if the storage
/// implements [`TryIntoUnaligned`], the converted storage must contain the
/// same seeds, and if it implements [`From`] for its converted storage, the
/// storage obtained in this way must contain the same seeds, too.
///
/// [`from_seeds`]: Self::from_seeds
/// [`from_byte_seeds`]: Self::from_byte_seeds
/// [`TryIntoUnaligned`]: crate::traits::TryIntoUnaligned
pub unsafe trait SeedStoreBuild: SeedStore + Sized {
    /// The maximum number of bits per seed supported (seeds have at most 16
    /// bits during construction, so larger values have no effect).
    const MAX_BITS: u32;

    /// Builds the storage from the given seeds, which use at most `bits` bits.
    fn from_seeds<T: Copy + Into<u16>>(seeds: &[T], bits: u32) -> Self;

    /// Builds the storage from the given seeds, which use at most `bits`
    /// bits (at most eight).
    ///
    /// The storage can take the vector without copying it (by default, it
    /// calls [`from_seeds`]).
    ///
    /// [`from_seeds`]: Self::from_seeds
    fn from_byte_seeds(seeds: Vec<u8>, bits: u32) -> Self {
        Self::from_seeds(&seeds, bits)
    }
}

/// Implements [`SeedStore`] for types dereferencing to a slice of bytes.
macro_rules! impl_seed_store_bytes {
    ($($ty:ty),*) => {$(
        impl SeedStore for $ty {
            #[inline(always)]
            unsafe fn get_seed(&self, i: usize) -> usize {
                // SAFETY: by the contract of this method
                unsafe { *<[u8]>::get_unchecked(self, i) as usize }
            }

            #[inline(always)]
            fn prefetch_seed(&self, i: usize) {
                $crate::utils::prefetch_index(self, i);
            }
        }
    )*};
}

impl_seed_store_bytes!(Box<[u8]>, &[u8]);

// SAFETY: the storage contains all the given seeds
unsafe impl SeedStoreBuild for Box<[u8]> {
    const MAX_BITS: u32 = 8;

    fn from_seeds<T: Copy + Into<u16>>(seeds: &[T], _bits: u32) -> Self {
        seeds
            .iter()
            .map(|&s| {
                debug_assert!(s.into() <= u8::MAX as u16);
                s.into() as u8
            })
            .collect()
    }

    fn from_byte_seeds(seeds: Vec<u8>, _bits: u32) -> Self {
        seeds.into_boxed_slice()
    }
}

impl<B: Backend<Word = usize> + AsRef<[usize]>> SeedStore for BitFieldVec<B> {
    #[inline(always)]
    unsafe fn get_seed(&self, i: usize) -> usize {
        // SAFETY: by the contract of this method
        unsafe { self.get_value_unchecked(i) }
    }

    #[inline(always)]
    fn prefetch_seed(&self, i: usize) {
        // A seed can span two words, which can be in different cache lines
        let start = i * self.bit_width();
        let end = start + self.bit_width().saturating_sub(1);
        prefetch_index(self.as_slice(), start / usize::BITS as usize);
        prefetch_index(self.as_slice(), end / usize::BITS as usize);
    }
}

impl<B: Backend<Word = usize> + AsRef<[usize]>> SeedStore for BitFieldVecU<B> {
    #[inline(always)]
    unsafe fn get_seed(&self, i: usize) -> usize {
        // SAFETY: by the contract of this method (reads are unaligned)
        unsafe { self.get_value_unchecked(i) }
    }

    #[inline(always)]
    fn prefetch_seed(&self, i: usize) {
        // Reads are of a whole word starting at any byte, so they can cross
        // a cache line even if the seed does not
        let start = i * self.bit_width() / 8;
        let data: &[usize] = self.as_ref();
        // SAFETY: any initialized memory can be read as a slice of bytes
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(data)) };
        prefetch_index(bytes, start);
        prefetch_index(bytes, start + size_of::<usize>() - 1);
    }
}

// SAFETY: the storage contains all the given seeds
unsafe impl SeedStoreBuild for BitFieldVec<Box<[usize]>> {
    const MAX_BITS: u32 = 16;

    fn from_seeds<T: Copy + Into<u16>>(seeds: &[T], bits: u32) -> Self {
        // Padded, so that conversion to unaligned reads needs no reallocation
        let mut bfv = BitFieldVec::<Box<[usize]>>::new_padded(bits as usize, seeds.len());
        for (i, &s) in seeds.iter().enumerate() {
            bfv.set_value(i, s.into() as usize);
        }
        bfv
    }
}
