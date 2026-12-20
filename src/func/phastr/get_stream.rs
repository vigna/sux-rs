/*
 * SPDX-FileCopyrightText: 2026 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

//! Streams of queries.

use core::iter::FusedIterator;
use std::borrow::Borrow;

use value_traits::slices::SliceByValue;

use super::{LevelParams, PHastR, SECOND_HASH, SeedStore, level_sig, mul_hi};
use crate::utils::ToSig;

/// The number of keys in a chunk.
const CHUNK: usize = 64;

/// The number of chunks of keys whose seeds have been prefetched, but whose
/// values have not been computed yet.
///
/// With a single chunk seeds would be read immediately after having been
/// prefetched; more than two chunks, or smaller chunks, are not faster.
const CHUNKS: usize = 2;

/// The number of values computed at a time.
///
/// The keys bumped from the first level are handled in groups of at least
/// [`CHUNK`] keys, so that their cache misses overlap, but the last group of a
/// block can be smaller. With smaller blocks streams are slower, in particular
/// if many keys are bumped, whereas with larger blocks they are just slightly
/// faster.
const BLOCK: usize = 16 * CHUNK;

/// A chunk of keys.
struct Chunk<Q> {
    /// The number of keys.
    len: usize,
    /// The keys, which are necessary to compute the second hash of those that
    /// are bumped from the first level.
    keys: [Option<Q>; CHUNK],
    /// The signatures of the keys for the first level.
    sigs: [u64; CHUNK],
}

/// A key bumped from the first level.
#[derive(Clone, Copy, Default)]
struct Bumped {
    /// The index of the value of the key.
    index: usize,
    /// The signature for the first level.
    sig: u64,
    /// The second hash.
    second: u64,
    /// The signature for the second level.
    h: u64,
}

/// An iterator on the values associated with the keys returned by an iterator,
/// in the same order.
///
/// It is returned by [`PHastR::get_stream`].
pub struct GetStream<'a, K: ?Sized, D, P, R, I: Iterator> {
    func: &'a PHastR<K, D, P, R>,
    /// The iterator on the keys, or `None` if it has ended.
    iter: Option<I>,
    /// Whether the chunks have been filled for the first time.
    started: bool,
    /// The chunks of keys, used cyclically; a chunk that is not full is
    /// followed by empty chunks.
    chunks: [Chunk<I::Item>; CHUNKS],
    /// The index in `chunks` of the next chunk.
    next: usize,
    /// The last values computed.
    values: [usize; BLOCK],
    /// The number of elements of `values` that have been returned.
    pos: usize,
    /// The number of valid elements of `values`.
    len: usize,
    /// Space for the keys bumped from the first level still to be handled: they
    /// are less than `CHUNK` at the start of a chunk, which adds at most
    /// `CHUNK` of them.
    bumped: [Bumped; 2 * CHUNK],
}

impl<
    'a,
    K: ?Sized + ToSig<[u64; 1]>,
    D: SeedStore,
    P: AsRef<[LevelParams]>,
    R: SliceByValue<Value = usize>,
    I: Iterator<Item: Borrow<K>>,
> GetStream<'a, K, D, P, R, I>
{
    pub(super) fn new(func: &'a PHastR<K, D, P, R>, iter: I) -> Self {
        Self {
            func,
            iter: Some(iter),
            started: false,
            chunks: [const {
                Chunk {
                    len: 0,
                    keys: [const { None }; CHUNK],
                    sigs: [0; CHUNK],
                }
            }; CHUNKS],
            next: 0,
            values: [0; BLOCK],
            pos: 0,
            len: 0,
            bumped: [Bumped::default(); 2 * CHUNK],
        }
    }

    /// Computes the next values; `len` is zero if there are no more keys.
    #[inline(never)]
    fn advance(&mut self) {
        // The functions below receive references to the single fields, so the
        // compiler knows that writing the results does not change the function
        let func = self.func;
        if !self.started {
            self.started = true;
            for chunk in &mut self.chunks {
                load(func, &mut self.iter, chunk);
            }
        }
        (self.pos, self.len) = (0, 0);
        let mut num_bumped = 0;
        while self.len < BLOCK {
            let chunk = &mut self.chunks[self.next];
            if chunk.len == 0 {
                break;
            }
            self.next = (self.next + 1) % CHUNKS;
            let end = first_level(
                func,
                chunk,
                self.len,
                &mut self.values,
                &mut self.bumped,
                num_bumped,
            );
            prefetch_second_level(func, chunk, self.len, &mut self.bumped[num_bumped..end]);
            num_bumped = end;
            self.len += chunk.len;
            load(func, &mut self.iter, chunk);
            if num_bumped >= CHUNK {
                second_level(func, &self.bumped[..num_bumped], &mut self.values);
                num_bumped = 0;
            }
        }
        second_level(func, &self.bumped[..num_bumped], &mut self.values);
    }
}

/// Fills a chunk with the next keys, and prefetches their seeds.
#[inline(always)]
fn load<K: ?Sized + ToSig<[u64; 1]>, D: SeedStore, P, R, I: Iterator<Item: Borrow<K>>>(
    func: &PHastR<K, D, P, R>,
    iter: &mut Option<I>,
    chunk: &mut Chunk<I::Item>,
) {
    chunk.len = 0;
    let Some(keys) = iter else {
        return;
    };
    for (slot, sig) in chunk.keys.iter_mut().zip(&mut chunk.sigs) {
        let Some(key) = keys.next() else {
            *iter = None;
            return;
        };
        let h = K::to_sig(key.borrow(), func.seed)[0];
        func.seeds0
            .prefetch_seed(mul_hi(h, func.params0.buckets) as usize);
        *sig = h;
        *slot = Some(key);
        chunk.len += 1;
    }
}

/// Computes the values of the keys of a chunk, storing them in `values` starting
/// at `start`.
///
/// The values of the keys bumped from the first level are arbitrary; these
/// keys are added to the first `num_bumped` elements of `bumped`, which must be
/// less than [`CHUNK`], setting only the index and the signature for the first
/// level. Returns the new number of elements.
#[inline(always)]
fn first_level<K: ?Sized, D: SeedStore, P, R, Q>(
    func: &PHastR<K, D, P, R>,
    chunk: &Chunk<Q>,
    start: usize,
    values: &mut [usize; BLOCK],
    bumped: &mut [Bumped; 2 * CHUNK],
    mut num_bumped: usize,
) -> usize {
    assert!(num_bumped < CHUNK);
    let values = &mut values[start..start + chunk.len];
    for (i, (value, &h)) in values.iter_mut().zip(&chunk.sigs).enumerate() {
        let p = h as u128 * func.params0.buckets as u128;
        // SAFETY: the upper half of the product is smaller than the number of
        // buckets, which is the number of seeds
        let s = unsafe { func.seeds0.get_seed((p >> 64) as usize) };
        *value = func.pos0(h, p as u64, s);
        // There are no branches depending on the seed.
        // SAFETY: num_bumped was less than CHUNK, and it has been incremented
        // at most i < CHUNK times
        let key = unsafe { bumped.get_unchecked_mut(num_bumped) };
        key.index = start + i;
        key.sig = h;
        num_bumped += (s == 0) as usize;
    }
    num_bumped
}

/// Computes the remaining hashes of the given keys, which are keys of a chunk
/// whose values start at `start`, and prefetches their seeds for the second
/// level.
#[inline(always)]
fn prefetch_second_level<
    K: ?Sized + ToSig<[u64; 1]>,
    D: SeedStore,
    P: AsRef<[LevelParams]>,
    R,
    Q: Borrow<K>,
>(
    func: &PHastR<K, D, P, R>,
    chunk: &Chunk<Q>,
    start: usize,
    bumped: &mut [Bumped],
) {
    let Some(lv) = func.params.as_ref().first() else {
        return;
    };
    for b in bumped {
        let Some(key) = &chunk.keys[b.index - start] else {
            unreachable!("the first chunk.len keys of a chunk are present")
        };
        b.second = K::to_sig(key.borrow(), func.seed ^ SECOND_HASH)[0];
        b.h = level_sig(b.sig, b.second, lv.salt);
        func.seeds
            .prefetch_seed(lv.first_seed as usize + mul_hi(b.h, lv.buckets) as usize);
    }
}

/// Computes the values of the given keys.
#[inline(never)]
fn second_level<
    K: ?Sized + ToSig<[u64; 1]>,
    D: SeedStore,
    P: AsRef<[LevelParams]>,
    R: SliceByValue<Value = usize>,
>(
    func: &PHastR<K, D, P, R>,
    bumped: &[Bumped],
    values: &mut [usize; BLOCK],
) {
    let Some(lv) = func.params.as_ref().first() else {
        // Only keys outside the original set can reach this point
        for b in bumped {
            values[b.index] = 0;
        }
        return;
    };
    for b in bumped {
        let p = b.h as u128 * lv.buckets as u128;
        // SAFETY: the seeds of the level are stored consecutively
        let s = unsafe {
            func.seeds
                .get_seed(lv.first_seed as usize + (p >> 64) as usize)
        };
        values[b.index] = if s != 0 {
            let pos = lv.pos(b.h, p as u64, s, func.layout_shift, lv.scale as u32);
            // SAFETY: by construction, the remapping sequence contains one
            // entry for each output of each level after the first
            unsafe { func.remap.get_value_unchecked(lv.offset as usize + pos) }
        } else {
            // Very few keys are bumped also from the second level
            func.get_slow(b.sig, b.second)
        };
    }
}

impl<
    K: ?Sized + ToSig<[u64; 1]>,
    D: SeedStore,
    P: AsRef<[LevelParams]>,
    R: SliceByValue<Value = usize>,
    I: Iterator<Item: Borrow<K>>,
> Iterator for GetStream<'_, K, D, P, R, I>
{
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.pos == self.len {
            self.advance();
            if self.len == 0 {
                return None;
            }
        }
        let value = self.values[self.pos];
        self.pos += 1;
        Some(value)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let read = self.len - self.pos + self.chunks.iter().map(|c| c.len).sum::<usize>();
        let (lower, upper) = self.iter.as_ref().map_or((0, Some(0)), I::size_hint);
        (
            lower.saturating_add(read),
            upper.and_then(|upper| upper.checked_add(read)),
        )
    }

    #[inline(always)]
    fn fold<A, F: FnMut(A, usize) -> A>(mut self, init: A, mut f: F) -> A {
        let mut acc = init;
        loop {
            for &value in &self.values[self.pos..self.len] {
                acc = f(acc, value);
            }
            self.advance();
            if self.len == 0 {
                return acc;
            }
        }
    }
}

impl<
    K: ?Sized + ToSig<[u64; 1]>,
    D: SeedStore,
    P: AsRef<[LevelParams]>,
    R: SliceByValue<Value = usize>,
    I: ExactSizeIterator<Item: Borrow<K>>,
> ExactSizeIterator for GetStream<'_, K, D, P, R, I>
{
}

// After the end of the keys all chunks are empty
impl<
    K: ?Sized + ToSig<[u64; 1]>,
    D: SeedStore,
    P: AsRef<[LevelParams]>,
    R: SliceByValue<Value = usize>,
    I: Iterator<Item: Borrow<K>>,
> FusedIterator for GetStream<'_, K, D, P, R, I>
{
}
