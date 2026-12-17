/*
 * SPDX-FileCopyrightText: 2026 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

//! The sweep assigning seeds to the buckets of a level.

use super::builder::*;
use super::*;
use dsi_progress_logger::ConcurrentProgressLog;
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

/// A source of the signatures of the keys of a level, distributed into
/// *parts* of consecutive buckets, which sweeps load in increasing order
/// (see [`Parts`]).
///
/// The signatures of the construction from a slice are kept in memory (see
/// [`Signatures`]), whereas those of the construction from a lender are
/// computed from records kept in memory or on disk (see the `stream`
/// module).
///
/// [`Signatures`]: super::sigs::Signatures
pub(super) trait PartSource: Sync {
    /// The state of a loader of parts; each sweep has its own.
    type Loader: Default;

    /// Returns the base-2 logarithm of a lower bound on the number of
    /// buckets of the parts, except possibly the last one.
    fn log2_min_buckets(&self) -> u32;

    /// Returns the part of bucket `b`.
    fn part(&self, b: usize) -> usize;

    /// Returns the buckets of part `p`.
    fn buckets(&self, p: usize) -> Range<usize>;

    /// Distributes into buckets the signatures of part `p` whose bucket is
    /// in `range` (which must contain the buckets of the part only, but can
    /// be a proper subset of them), writing them to `sigs` and the position
    /// in `sigs` of the first signature of each bucket of the range,
    /// followed by the number of signatures, to `begin`; `temp` is a
    /// temporary buffer (see [`distribute`]).
    ///
    /// [`distribute`]: super::sigs::distribute
    #[allow(clippy::too_many_arguments)]
    fn load(
        &self,
        loader: &mut Self::Loader,
        p: usize,
        g: &Geometry,
        range: Range<usize>,
        sigs: &mut Vec<u64>,
        begin: &mut Vec<usize>,
        temp: &mut Vec<u64>,
    );
}

/// Number of buckets in the window of a sweep.
pub(super) const WINDOW: usize = 256;

/// Size of the cyclic set recording the buckets in the window.
const WINDOW_BITS: usize = 1024;

/// Number of keys from which the buckets of a window are kept in a heap.
const LARGE_BUCKET: usize = 64;

/// The buckets in the window of a sweep, in order of priority.
///
/// The priority of a bucket depends on its size, and decreases with its
/// index. Since buckets enter the window in order of index, the buckets of
/// each size form a queue, and the bucket with the highest priority is the
/// first bucket of one of the queues: finding it requires just to scan the
/// nonempty queues, and adding a bucket takes constant time. Buckets with
/// at least [`LARGE_BUCKET`] keys, if any, are kept in a heap.
struct Window {
    /// The priority weights for buckets with less than [`LARGE_BUCKET`]
    /// keys.
    weights: [i64; LARGE_BUCKET],
    /// For each size below [`LARGE_BUCKET`], a cyclic buffer containing
    /// the lowest eight bits of the indices of the buckets of that size.
    queues: Box<[[u8; WINDOW]]>,
    /// The position in its cyclic buffer of the first bucket of each
    /// queue.
    first: [u8; LARGE_BUCKET],
    /// The length of each queue.
    len: [u16; LARGE_BUCKET],
    /// The key of the first bucket of each nonempty queue.
    keys: [i64; LARGE_BUCKET],
    /// The sizes of the nonempty queues, as a set of bits.
    nonempty: u64,
    /// The keys of the buckets with at least [`LARGE_BUCKET`] keys.
    large: BinaryHeap<i64>,
    /// The buckets in the window, as a cyclic set of bits.
    buckets: [u64; WINDOW_BITS / 64],
}

impl Window {
    /// Creates an empty window, given the priority weights for the first
    /// seven sizes.
    fn new(weights: &[i64; 7]) -> Self {
        // The buckets of the window are identified by the lowest eight bits
        // of their index in the queues, and by their index modulo
        // WINDOW_BITS in the keys and in the cyclic set
        const { assert!(WINDOW <= 256 && WINDOW <= WINDOW_BITS) }
        Self {
            weights: std::array::from_fn(|size| Self::weight(weights, size)),
            queues: vec![[0; WINDOW]; LARGE_BUCKET].into_boxed_slice(),
            first: [0; LARGE_BUCKET],
            len: [0; LARGE_BUCKET],
            keys: [0; LARGE_BUCKET],
            nonempty: 0,
            large: BinaryHeap::new(),
            buckets: [0; WINDOW_BITS / 64],
        }
    }

    /// Returns the priority weight of the buckets of the given size:
    /// weights are given for the first seven sizes, and extrapolated
    /// linearly for the following ones, as in the `ph` crate (up to
    /// ±2⁴⁰, so that [keys] do not overflow for fewer than about 2⁴³
    /// buckets).
    ///
    /// [keys]: Self::key
    fn weight(weights: &[i64; 7], size: usize) -> i64 {
        if size <= 7 {
            weights[size.max(1) - 1]
        } else {
            (weights[6] - weights[5])
                .saturating_mul((size - 7) as i64)
                .saturating_add(weights[6])
                .clamp(-(1 << 40), 1 << 40)
        }
    }

    /// Returns the key of a bucket: its priority and, in the lowest bits,
    /// the complement of the lowest bits of its index, which identify the
    /// bucket inside the window and, in case of equal priorities, give
    /// precedence to the bucket whose index is smaller modulo
    /// [`WINDOW_BITS`] (usually, the first one).
    #[inline(always)]
    fn key(weight: i64, b: usize) -> i64 {
        ((weight - 1024 * b as i64) << WINDOW_BITS.ilog2())
            | (WINDOW_BITS - 1 - b % WINDOW_BITS) as i64
    }

    /// Returns whether the window is empty.
    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.nonempty == 0 && self.large.is_empty()
    }

    /// Returns the first bucket of the window in
    /// [`begin` . . `end`), if any, assuming that all the buckets of the
    /// window are in [`end` − [`WINDOW`] . . `end`).
    #[inline(always)]
    fn first_in(&self, begin: usize, end: usize) -> Option<usize> {
        let mut b = begin;
        let mut word = self.buckets[(b % WINDOW_BITS) / 64] >> (b % 64);
        loop {
            if word != 0 {
                let first = b + word.trailing_zeros() as usize;
                return (first < end).then_some(first);
            }
            // The next word of the cyclic set
            b = (b | 63) + 1;
            if b >= end {
                return None;
            }
            word = self.buckets[(b % WINDOW_BITS) / 64];
        }
    }

    /// Adds bucket `b`, which must follow all buckets added previously and
    /// have the given nonzero size; `weights` are the priority weights for
    /// the first seven sizes, which are needed for buckets with at least
    /// [`LARGE_BUCKET`] keys.
    ///
    /// The weights are an argument, rather than a field: keeping a copy in
    /// the window makes sweeps about 2% slower.
    #[inline(always)]
    fn push(&mut self, b: usize, size: usize, weights: &[i64; 7]) {
        self.buckets[(b % WINDOW_BITS) / 64] |= 1 << (b % 64);
        if size >= LARGE_BUCKET {
            self.large.push(Self::key(Self::weight(weights, size), b));
            return;
        }
        if self.len[size] == 0 {
            self.keys[size] = Self::key(self.weights[size], b);
            self.nonempty |= 1 << size;
        }
        let last = self.first[size] as usize + self.len[size] as usize;
        self.queues[size][last % WINDOW] = b as u8;
        self.len[size] += 1;
    }

    /// Removes and returns the bucket with the highest priority, if any,
    /// given the oldest bucket in the window.
    #[inline(always)]
    fn pop(&mut self, oldest: usize) -> Option<usize> {
        let (mut key, mut size) = (i64::MIN, 0);
        let mut nonempty = self.nonempty;
        while nonempty != 0 {
            let s = nonempty.trailing_zeros() as usize;
            nonempty &= nonempty - 1;
            (key, size) = if self.keys[s] > key {
                (self.keys[s], s)
            } else {
                (key, size)
            };
        }
        // Buckets are identified by their index modulo a power of two:
        // WINDOW_BITS in the keys, and 256 in the queues
        let bucket = |low: usize, bits: usize| oldest + low.wrapping_sub(oldest) % bits;
        let b = if self.large.peek().is_some_and(|&large| large > key) {
            let key = self.large.pop().unwrap();
            bucket(WINDOW_BITS - 1 - key as usize % WINDOW_BITS, WINDOW_BITS)
        } else if size == 0 {
            return None;
        } else {
            let queue = &self.queues[size];
            let b = bucket(queue[self.first[size] as usize % WINDOW] as usize, 256);
            self.first[size] = self.first[size].wrapping_add(1);
            self.len[size] -= 1;
            if self.len[size] == 0 {
                self.nonempty &= !(1 << size);
            } else {
                let next = bucket(queue[self.first[size] as usize % WINDOW] as usize, 256);
                self.keys[size] = Self::key(self.weights[size], next);
            }
            b
        };
        self.buckets[(b % WINDOW_BITS) / 64] &= !(1 << (b % 64));
        Some(b)
    }
}

/// The type of the seeds of a level during its sweep: `u16`, or `u8` for
/// the first level of an offline construction with at most eight bits per
/// seed, whose seeds take thus a byte per bucket.
pub(super) trait SweepSeed: Copy + Default + Send + Sync {
    /// Returns the given seed as a value of this type.
    fn from_seed(seed: usize) -> Self;
    /// Returns the seed represented by this value.
    fn seed(self) -> usize;
}

macro_rules! impl_sweep_seed {
    ($($ty:ty),*) => {$(
        impl SweepSeed for $ty {
            #[inline(always)]
            fn from_seed(seed: usize) -> Self {
                debug_assert!(seed <= <$ty>::MAX as usize);
                seed as $ty
            }

            #[inline(always)]
            fn seed(self) -> usize {
                self as usize
            }
        }
    )*};
}

impl_sweep_seed!(u8, u16);

/// The set of used slots of a level while its sweeps, which can run in
/// parallel, update it (see [`UsedSlots`]).
struct SharedUsedSlots(Box<[AtomicU64]>);

impl SharedUsedSlots {
    /// Returns an empty set of slots in [0 . . `m`); its memory is zeroed
    /// lazily by the operating system.
    fn new(m: usize) -> Self {
        let words = m.div_ceil(64);
        if words == 0 {
            return Self(Box::new([]));
        }
        let layout = std::alloc::Layout::array::<AtomicU64>(words).expect("too many slots");
        // SAFETY: the layout has nonzero size, the zero bit pattern is a
        // valid AtomicU64, and the box deallocates the slice with the same
        // layout
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout).cast::<AtomicU64>();
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Self(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                ptr, words,
            )))
        }
    }

    /// Adds to the set the slots of word `w` (that is, from slot 64`w`)
    /// whose bits are set in `bits`.
    #[inline(always)]
    fn add(&self, w: usize, bits: u64) {
        self.0[w].fetch_or(bits, Ordering::Relaxed);
    }
}

/// The set of used slots of a level, as a bit vector: bit *i* of word *w*
/// is set if slot 64*w* + *i* is used.
pub(super) struct UsedSlots(Box<[AtomicU64]>);

impl UsedSlots {
    /// Returns the number of used slots.
    pub(super) fn num_used(&self) -> usize {
        self.iter().map(|w| w.count_ones() as usize).sum()
    }
}

impl From<SharedUsedSlots> for UsedSlots {
    fn from(used: SharedUsedSlots) -> Self {
        Self(used.0)
    }
}

impl std::ops::Deref for UsedSlots {
    type Target = [u64];

    fn deref(&self) -> &[u64] {
        // SAFETY: AtomicU64 has the same size and bit validity as u64, and
        // at least its alignment; a UsedSlots is created by consuming the
        // SharedUsedSlots updated by the sweeps, so there are no concurrent
        // updates
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast::<u64>(), self.0.len()) }
    }
}

/// The result of the sweep of a level.
pub(super) struct SweptLevel<T: SweepSeed = u16> {
    /// The seeds of the buckets.
    pub(super) seeds: Vec<T>,
    /// The used slots.
    pub(super) occupied: UsedSlots,
}

/// Assigns seeds to the buckets of a level that can bump keys (see
/// [`sweep_level`]), logging the progress of the sweep, in buckets, on a
/// concurrent logger obtained from `pl`; `index` is the index of the level
/// and `k` its number of keys.
pub(super) fn sweep_bumping_level<T: SweepSeed>(
    sigs: &impl PartSource,
    g: &Geometry,
    weights: &[i64; 7],
    index: usize,
    k: usize,
    pl: &mut impl ProgressLog,
) -> SweptLevel<T> {
    let mut cpl = pl.concurrent();
    cpl.item_name("bucket");
    cpl.expected_updates(g.buckets);
    cpl.start_with(format_args!(
        "Sweeping level {index} ({k} keys, {} buckets, {} chunks)...",
        g.buckets,
        g.sweep_chunks()
    ));
    let level = sweep_level(sigs, g, weights, true, &mut cpl).expect("bumping sweeps cannot fail");
    cpl.done();
    level
}

/// Assigns seeds to the buckets of a level, possibly in parallel, given the
/// signatures of its keys (see [`PartSource`]).
///
/// The level is split into [chunks], which are swept possibly in parallel;
/// then, the gaps left between the chunks are swept, possibly in parallel.
///
/// Each sweep updates a clone of `pl` with the number of buckets of each
/// part it loads.
///
/// Returns `None` if `allow_bump` is false and some bucket could not be
/// placed.
///
/// [chunks]: Geometry::sweep_chunks
pub(super) fn sweep_level<S: PartSource, P: ConcurrentProgressLog, T: SweepSeed>(
    sigs: &S,
    g: &Geometry,
    weights: &[i64; 7],
    allow_bump: bool,
    pl: &mut P,
) -> Option<SweptLevel<T>> {
    let nb = g.buckets;
    let chunks = g.sweep_chunks();

    let mut seeds = vec![T::default(); nb];
    // Each sweep adds to the set the slots it uses (and those marked as
    // used beforehand)
    let occupied = SharedUsedSlots::new(g.m);

    if chunks == 1 {
        Sweep::new(sigs, g, weights, 0, nb, &mut seeds, &occupied).run(allow_bump, pl.clone())?;
        return Some(SweptLevel {
            seeds,
            occupied: occupied.into(),
        });
    }
    // With several chunks, the gap is at most the number of buckets
    let gap = g.chunk_gap() as usize;

    // Chunk boundaries; chunk i processes [bounds[i], bounds[i + 1] - gap),
    // except for the last one, which processes everything.
    let bounds: Vec<usize> = (0..=chunks)
        .map(|i| (i as u64 * nb as u64 / chunks as u64) as usize)
        .collect();
    let mut parts: Vec<&mut [T]> = Vec::with_capacity(chunks);
    let mut rest = &mut seeds[..];
    for i in 0..chunks {
        let (a, r) = rest.split_at_mut(bounds[i + 1] - bounds[i]);
        parts.push(a);
        rest = r;
    }
    let pl = &*pl;
    let run_chunk = |(i, part): (usize, &mut &mut [T])| {
        let lo = bounds[i];
        let hi = if i + 1 == chunks {
            bounds[i + 1]
        } else {
            bounds[i + 1] - gap
        };
        Sweep::new(sigs, g, weights, lo, hi, &mut part[..hi - lo], &occupied)
            .run(allow_bump, pl.clone())
    };
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        parts.par_iter_mut().enumerate().try_for_each(run_chunk)?;
    }
    #[cfg(not(feature = "rayon"))]
    parts.iter_mut().enumerate().try_for_each(run_chunk)?;

    // Gaps: the seeds of the neighboring buckets are now known, and the
    // slots they use are marked.
    let run_gap = |i: usize| -> Option<Vec<T>> {
        let lo = bounds[i + 1] - gap;
        let hi = bounds[i + 1];
        let mut gap_seeds = vec![T::default(); hi - lo];
        let mut sw = Sweep::new(sigs, g, weights, lo, hi, &mut gap_seeds, &occupied);
        let before = lo.saturating_sub(gap).max(bounds[i]);
        let after = (hi + gap).min(bounds[i + 2]);
        let first = g.first_slice(lo);
        // These buckets have been swept already, so we do not log them
        let mut parts = Parts::<S, P>::new(sigs, before..after, None);
        for b in (before..lo).chain(hi..after) {
            parts.ensure(sigs, g, b);
            for &x in parts.keys(sigs, b) {
                let s = seeds[g.bucket(x)].seed();
                if s != 0 {
                    let p = g.pos(x, s);
                    if p >= first {
                        sw.set(p);
                    }
                }
            }
        }
        sw.run(allow_bump, pl.clone())?;
        Some(gap_seeds)
    };
    #[cfg(feature = "rayon")]
    let gaps: Option<Vec<Vec<T>>> = {
        use rayon::prelude::*;
        (0..chunks - 1).into_par_iter().map(run_gap).collect()
    };
    #[cfg(not(feature = "rayon"))]
    let gaps: Option<Vec<Vec<T>>> = (0..chunks - 1).map(run_gap).collect();
    for (i, gap_seeds) in gaps?.into_iter().enumerate() {
        seeds[bounds[i + 1] - gap..bounds[i + 1]].copy_from_slice(&gap_seeds);
    }
    Some(SweptLevel {
        seeds,
        occupied: occupied.into(),
    })
}

/// Calls `f`, in increasing order, on the free slots in [0 . . `m`) of the
/// words of the bit vector of used slots starting at word `first`, given
/// those words.
#[inline]
pub(super) fn for_each_hole(first: usize, words: &[u64], m: usize, mut f: impl FnMut(usize)) {
    for (i, &word) in words.iter().enumerate() {
        let w = first + i;
        let mut free = !word;
        let valid = m - w * 64;
        if valid < 64 {
            free &= (1u64 << valid) - 1;
        }
        while free != 0 {
            f(w * 64 + free.trailing_zeros() as usize);
            free &= free - 1;
        }
    }
}

/// Returns the free slots in [0 . . m), given the bit vector of used slots, in
/// increasing order.
pub(super) fn holes(bits: &[u64], m: usize) -> Vec<usize> {
    /// Number of words scanned by a parallel task.
    #[cfg(feature = "rayon")]
    const CHUNK: usize = 1 << 12;
    #[cfg(feature = "rayon")]
    if parallel(m) {
        use rayon::prelude::*;
        let parts: Vec<Vec<usize>> = bits
            .par_chunks(CHUNK)
            .enumerate()
            .map(|(c, words)| {
                let mut out = vec![];
                for_each_hole(c * CHUNK, words, m, |p| out.push(p));
                out
            })
            .collect();
        return parts.concat();
    }
    let mut out = vec![];
    for_each_hole(0, bits, m, |p| out.push(p));
    out
}

/// The parameters of the rings of a level, and of the set of used slots of
/// a sweep.
///
/// The lowest log₂*R* bits of the seed of a bucket, where *R* is the number
/// of layouts, choose a *layout* *r*, and the remaining bits a *rotation*
/// *j*. Once the layout is chosen, each key of the bucket has a *base
/// slot*, its slot for rotation 0, and rotation *j* moves all the keys
/// of the bucket by *j* *strides*, wrapping around the end of their slices
/// (the stride *T* is the number of layouts times the amount *u* by which a
/// unit increase of the seed moves a key). As the rotation varies, a key goes
/// through the slots of its *ring*: the slots of its slice whose distance
/// from its base slot is a multiple of the stride. When slices have
/// fewer slots than there are seeds, a layout has more rotations than a
/// ring has slots, and rotations that differ by the length of a ring map the
/// keys of a bucket to the same slots (rotations are *redundant*).
///
/// The set of used slots is stored by residue classes modulo the stride
/// (*rows*), 64 slots of each row at a time (*columns*): bit *i* of word
/// *c* · 2^`log2_stride` + *τ* is associated with slot
/// (64*c* + *i*) · 2^`log2_stride` + *τ* (the number of columns is a power
/// of two, and columns are used cyclically). The *bits of the ring* of a key,
/// which record whether the slots of its ring are used, are thus consecutive
/// bits of a row, starting from the bit of the *first slot* of the ring (the
/// one closest to the beginning of the slice). The slots of a ring are
/// numbered from 0 in order of position in the slice, and the *ring
/// position* of a key is the number *y* of its base slot: rotation *j* maps
/// the key to slot *y* + *j* of its ring, modulo the length of the ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rings {
    /// The slice length minus one.
    l_mask: u64,
    /// The base-2 logarithm of the amount *u* by which a unit increase of
    /// the seed moves the keys of a bucket.
    scale: u32,
    /// The number of layouts.
    layouts: usize,
    /// The width *f* of the field of each layout in the value providing the
    /// offsets (64 divided by the number of layouts).
    layout_bits: u32,
    /// The base-2 logarithm of the stride (at most that of the slice
    /// length).
    log2_stride: u32,
    /// The number of slots of a ring.
    len: usize,
    /// The number of rotations of a layout (at least the length of a ring;
    /// if it is larger, rotations are redundant).
    rotations: usize,
    /// The number of words of the set of used slots, minus one.
    word_mask: usize,
}

impl Rings {
    /// The rings of the levels of a function with default parameters
    /// (8-bit seeds, four layouts, and slices of 1024 slots), except for
    /// the size of the set of used slots.
    const DEFAULT: Rings = Rings {
        l_mask: 1023,
        scale: DEFAULT_SCALE,
        layouts: 4,
        layout_bits: 16,
        log2_stride: 4,
        len: 64,
        rotations: 64,
        word_mask: 0,
    };

    fn new(g: &Geometry) -> Self {
        let l = g.l_mask as usize + 1;
        // With slices shorter than the stride, a ring is a single slot
        let log2_stride = (g.log2_layouts + g.scale).min(l.ilog2());
        // The cyclic set must contain the slots reachable from the buckets
        // in the window (WINDOW buckets, whose slices begin about
        // num_slices / buckets slots apart) plus a slice; gap sweeps need
        // three slices more. Moreover, slots that are no longer reachable
        // are cleared a column at a time, so there must be room for the
        // slots of a column (in particular, there is at least a column).
        let per_bucket = (g.num_slices as usize).div_ceil(g.buckets);
        let slots =
            (4 * (l + 1) + 2 * WINDOW * per_bucket + (64 << log2_stride)).next_power_of_two();
        Self {
            l_mask: g.l_mask,
            scale: g.scale,
            layouts: 1 << g.log2_layouts,
            layout_bits: 64 >> g.log2_layouts,
            log2_stride,
            len: l >> log2_stride,
            rotations: (1usize << g.seed_bits) >> g.log2_layouts,
            word_mask: slots / 64 - 1,
        }
    }

    /// Returns the offset in its slice of the base slot of a key in layout
    /// `r`, given the value providing its offsets.
    #[inline(always)]
    const fn offset(&self, offsets: u64, r: usize) -> usize {
        ((offsets >> (r as u32 * self.layout_bits)).wrapping_add((r as u64) << self.scale)
            & self.l_mask) as usize
    }

    /// Returns the first slot of the ring of a key in a layout and the ring
    /// position of the key, given the beginning of the slice of the key and the
    /// [offset] of its base slot.
    ///
    /// [offset]: Self::offset
    #[inline(always)]
    const fn ring(&self, slice_begin: usize, offset: usize) -> (usize, usize) {
        (
            slice_begin + (offset & ((1 << self.log2_stride) - 1)),
            offset >> self.log2_stride,
        )
    }

    /// Returns the slot of a key for rotation `j` of a layout, given the
    /// first slot of its ring and the ring position of the key (see
    /// [`ring`]).
    ///
    /// [`ring`]: Self::ring
    #[inline(always)]
    const fn slot(&self, first: usize, index: usize, j: usize) -> usize {
        first + (((index + j) & (self.len - 1)) << self.log2_stride)
    }

    /// Returns the seed choosing layout `r` and rotation `j`.
    ///
    /// Rotation 0 of layout 0 is seed zero, which marks bumped buckets; if
    /// rotations are redundant we use instead the rotation equal to the
    /// length of a ring, which maps the keys to the same slots.
    #[inline(always)]
    const fn seed(&self, r: usize, j: usize) -> usize {
        if r == 0 && j == 0 {
            debug_assert!(self.len < self.rotations);
            self.len * self.layouts
        } else {
            j * self.layouts + r
        }
    }

    /// Returns the index of the word of the set of used slots containing
    /// the bit associated with slot `p` (the index of the bit in the word
    /// is `p >> log2_stride`, modulo 64).
    #[inline(always)]
    const fn word(&self, p: usize) -> usize {
        let stride_mask = (1 << self.log2_stride) - 1;
        (((p >> 6) & !stride_mask) | (p & stride_mask)) & self.word_mask
    }

    /// Returns the bits of the 64 slots of the row of slot `p` starting
    /// from `p` (that is, bit *i* is associated with the slot `p` plus *i*
    /// strides) in the cyclic set of used slots `used`.
    ///
    /// # Safety
    ///
    /// `used` must have `word_mask` + 1 words.
    #[inline(always)]
    unsafe fn row64(&self, used: &[u64], p: usize) -> u64 {
        let t = self.log2_stride;
        let w = self.word(p);
        // The next word of the row is in the next column
        debug_assert_eq!(used.len(), self.word_mask + 1);
        // SAFETY: the indices are at most word_mask, and used has word_mask
        // + 1 words
        let (lo, hi) = unsafe {
            (
                *used.get_unchecked(w),
                *used.get_unchecked((w + (1 << t)) & self.word_mask),
            )
        };
        // Branchless: a 128-bit shift
        ((((hi as u128) << 64) | lo as u128) >> ((p >> t) % 64)) as u64
    }
}

/// The maximum number of free rotations of a bucket that are examined
/// exhaustively when looking for the best seed.
const MAX_FREE: u32 = 32;

/// The number of free rotations that [`Sweep::search_distinct`] finds by
/// scanning, in order of cost, before sorting the remaining ones.
const SELECTIONS: usize = 8;

/// The distance of the *origin* of a bucket from the beginning of the
/// leftmost slice that a key of the bucket can have (see [`Sweep::cost`]);
/// this is the value used by `ProdOfValues` and `ShiftOnlyProdWrapped` in the
/// `ph` crate.
const ORIGIN_OFFSET: usize = 95;

/// The number of fractional bits of the base-2 logarithms of
/// [`Sweep::cost`].
const LOG2_FRACTION: u32 = 24;

/// The state of a sweep over a range of buckets.
///
/// Buckets enter, in order of index, a priority queue holding a few buckets
/// at a time (the [`Window`]), as in PHast, and the bucket of highest
/// priority gets the feasible seed of minimum [cost]: the product of the
/// distances of the slots of its keys from its *origin*, a point slightly
/// before its slices. The free rotations of a layout, which map every key of
/// the bucket to a free slot, are obtained by cyclically shifting the bits of
/// the ring of each key by the ring position of the key and combining the
/// results with a bitwise OR (see [`Rings`]).
///
/// [cost]: Self::cost
struct Sweep<'a, S: PartSource, T: SweepSeed> {
    /// The signatures of the keys of the level.
    sigs: &'a S,
    /// The geometry of the level.
    g: &'a Geometry,
    /// The priority weights for the first seven bucket sizes.
    weights: &'a [i64; 7],
    /// First bucket of the range.
    lo: usize,
    /// End of the range.
    hi: usize,
    /// Seeds of the buckets in the range.
    seeds: &'a mut [T],
    /// Cyclic bit set of used slots (see [`Rings`]).
    used: Box<[u64]>,
    /// The parameters of the rings of the level.
    rings: Rings,
    /// The first slot of the first column of the set of used slots; slots
    /// before this one are no longer reachable.
    first_slot: usize,
    /// The set of used slots of the level, to which the slots that are no
    /// longer reachable are added.
    occupied: &'a SharedUsedSlots,
    /// A buffer for the words of the set of used slots of the level
    /// corresponding to a column (see [`retire_column`]).
    ///
    /// [`retire_column`]: Self::retire_column
    column: Box<[u64]>,
    /// For each layout, the free rotations of the bucket being searched,
    /// which map no key to a used slot (limited to rotations smaller than
    /// the length of a ring).
    free: Vec<u64>,
    /// The nonzero words of `free`, each with its index.
    nonzero: Vec<(u64, u32)>,
    /// For each key of the bucket being searched and each layout, the first
    /// slot of the ring of the key minus the origin of the bucket (upper 32
    /// bits) and the ring position of the key (lower 32 bits).
    ring_keys: Vec<u64>,
    /// The base-2 logarithms of the distances of slots from the origin of
    /// their bucket, with [`LOG2_FRACTION`] fractional bits.
    log2: Box<[u32]>,
    /// The rotations of a layout, as a bit mask, at which some key of the
    /// bucket being searched wraps around the end of its slice, and rotation
    /// 0 (see [`prune`]).
    ///
    /// [`prune`]: Self::prune
    wraps: Box<[u64]>,
}

impl<'a, S: PartSource, T: SweepSeed> Sweep<'a, S, T> {
    /// Creates a sweep over the buckets in [`lo` . . `hi`) of a level, which
    /// writes their seeds to `seeds` and adds the slots it uses to
    /// `occupied`.
    fn new(
        sigs: &'a S,
        g: &'a Geometry,
        weights: &'a [i64; 7],
        lo: usize,
        hi: usize,
        seeds: &'a mut [T],
        occupied: &'a SharedUsedSlots,
    ) -> Self {
        debug_assert_eq!(<[T]>::len(seeds), hi - lo);
        let rings = Rings::new(g);
        let free_words = rings.layouts * rings.len.div_ceil(64);
        // Columns contain 64 strides
        let first_slot = g.first_slice(lo) >> (rings.log2_stride + 6) << (rings.log2_stride + 6);
        let max_distance = ORIGIN_OFFSET + g.max_slice_distance() + g.l_mask as usize;
        Self {
            sigs,
            g,
            weights,
            lo,
            hi,
            seeds,
            used: vec![0; rings.word_mask + 1].into_boxed_slice(),
            rings,
            first_slot,
            occupied,
            column: vec![0; 1 << rings.log2_stride].into_boxed_slice(),
            free: Vec::with_capacity(free_words),
            nonzero: vec![(0, 0); free_words],
            ring_keys: Vec::with_capacity(64 * rings.layouts),
            // For distances smaller than 2^18, the exact values are at least
            // 10^-5 away from the midpoints between integers, so the table
            // does not depend on the accuracy of log2
            log2: (0..=max_distance)
                .map(|d| ((d.max(1) as f64).log2() * (1u64 << LOG2_FRACTION) as f64).round() as u32)
                .collect(),
            wraps: vec![0; rings.len.div_ceil(64)].into_boxed_slice(),
        }
    }

    /// Marks slot `p` as used.
    #[inline(always)]
    fn set(&mut self, p: usize) {
        self.used[self.rings.word(p)] |= 1 << ((p >> self.rings.log2_stride) % 64);
    }

    /// Removes the first column from the set of used slots, adding its
    /// slots to the set of used slots of the level: the bits of the column
    /// will be associated with the slots following those of the last column.
    ///
    /// A column contains a word for each row, and its slots correspond to
    /// as many consecutive words of the set of used slots of the level,
    /// which we fill in a buffer, so that the set is updated a word at a
    /// time.
    #[inline(always)]
    fn retire_column(&mut self, rings: &Rings) {
        let t = rings.log2_stride;
        let w = rings.word(self.first_slot);
        for (row, word) in self.used[w..w + (1 << t)].iter_mut().enumerate() {
            let mut word = std::mem::take(word);
            while word != 0 {
                let p = ((word.trailing_zeros() as usize) << t) + row;
                self.column[p / 64] |= 1 << (p % 64);
                word &= word - 1;
            }
        }
        // Columns start at multiples of 64 strides
        let first_word = self.first_slot / 64;
        for (i, word) in self.column.iter_mut().enumerate() {
            if *word != 0 {
                self.occupied.add(first_word + i, std::mem::take(word));
            }
        }
        self.first_slot += 64 << t;
    }

    /// Returns the cost of rotation `j` of layout `r` for the bucket being
    /// searched, given its [`ring_keys`]: the sum of the base-2 logarithms
    /// of the distances of the slots of its keys from the *origin* of the
    /// bucket, which lies [`ORIGIN_OFFSET`] slots before the beginning of the
    /// leftmost slice that a key of the bucket can have, that is, the
    /// logarithm of the product of the distances.
    ///
    /// The logarithms are in fixed point and are read from a table, so the
    /// cost does not depend on the order of the keys.
    ///
    /// This is the innermost loop of a sweep, and the table is accessed
    /// without bounds checks: [`search`] checks instead, once for each ring,
    /// that all the slots of the ring have their distances in the table
    /// (this makes sweeps about 2% faster).
    ///
    /// # Safety
    ///
    /// The upper half of each ring key, plus the length of a ring of `rings`
    /// minus one times its stride, must be smaller than the length of
    /// `log2`.
    ///
    /// [`ring_keys`]: Self::ring_keys
    /// [`search`]: Self::search
    #[inline(always)]
    unsafe fn cost(rings: &Rings, log2: &[u32], ring_keys: &[u64], r: usize, j: usize) -> u64 {
        ring_keys
            .chunks_exact(rings.layouts)
            .map(|ring_key| {
                let d = ring_key[r];
                let x = (d as u32 as usize + j) & (rings.len - 1);
                // SAFETY: x is smaller than the length of a ring, so by the
                // contract of this method the index is smaller than the
                // length of the table
                unsafe { *log2.get_unchecked((d >> 32) as usize + (x << rings.log2_stride)) as u64 }
            })
            .sum()
    }

    /// Finds the seed of bucket `b` of minimum [cost], given the keys of the
    /// bucket, and marks their slots as used; returns zero if no seed is
    /// feasible.
    ///
    /// As in the other hot methods, `rings` must be equal to the rings of
    /// this sweep (see [`sweep`]).
    ///
    /// [cost]: Self::cost
    /// [`sweep`]: Self::sweep
    #[inline(always)]
    fn search(&mut self, rings: &Rings, keys: &[u64], b: usize) -> usize {
        let g = *self.g;
        let (n, layouts) = (rings.len, rings.layouts);
        // The number of words of the free rotations of a layout
        let words = n.div_ceil(64);
        let ring_mask = if n < 64 { (1u64 << n) - 1 } else { !0 };
        let origin = g.first_slice(b).wrapping_sub(ORIGIN_OFFSET);

        let Self {
            used,
            free,
            nonzero,
            ring_keys,
            log2,
            ..
        } = self;
        free.clear();
        free.resize(layouts * words, 0);
        // Rotation 0 of layout 0 is seed zero, which marks bumped buckets,
        // unless rotations are redundant (see Rings::seed). We mark it here,
        // with a whole-word store: setting the bit later, the compiler would
        // store a byte, which the following load of the whole word could not
        // forward from the store buffer, stalling the search.
        free[0] = (n == rings.rotations) as u64;
        ring_keys.clear();
        ring_keys.resize(keys.len() * layouts, 0);
        // Slices, so that pointers and lengths are loop invariants
        let (used, nonzero, log2) = (&used[..], &mut nonzero[..layouts * words], &log2[..]);
        let (free, ring_keys) = (&mut free[..], &mut ring_keys[..]);

        // For each layout we cyclically shift the bits of the ring of each
        // key by the ring position of the key, so that bit j is associated
        // with the slot of the key for rotation j, and combine the results: we
        // obtain the rotations for which some key is mapped to a used slot
        // The distances from the origin of the slots of a ring are in the
        // table of logarithms if that of the first slot, which is the
        // smallest one, is smaller than first_end: we check it here, once
        // for each ring, so that cost can access the table without bounds
        // checks
        let span = (n - 1) << rings.log2_stride;
        assert!(span < log2.len());
        let first_end = log2.len() - span;
        for (&key, ring_key) in keys.iter().zip(ring_keys.chunks_exact_mut(layouts)) {
            let (slice_begin, offsets) = (g.slice_begin(key), g.offsets(key));
            for r in 0..layouts {
                let offset = rings.offset(offsets, r);
                let (first, x) = rings.ring(slice_begin, offset);
                let distance = first.wrapping_sub(origin);
                assert!(distance < first_end);
                ring_key[r] = ((distance as u64) << 32) | x as u64;
                if words == 1 {
                    // Rings of at most a word (e.g., 8-bit seeds and four
                    // layouts)
                    // SAFETY: the set of used slots of a sweep has
                    // word_mask + 1 words (see Sweep::new)
                    let ring = unsafe { rings.row64(used, first) } & ring_mask;
                    free[r] |= (ring >> x) | (ring << ((n - x) % 64));
                } else {
                    // Rings are sequences of whole words
                    // SAFETY: the set of used slots of a sweep has
                    // word_mask + 1 words (see Sweep::new)
                    let word = |w: usize| unsafe {
                        rings.row64(
                            used,
                            first + ((64 * (w & (words - 1))) << rings.log2_stride),
                        )
                    };
                    let (xw, xb) = (x / 64, x % 64);
                    let mut prev = word(xw);
                    for (w, blocked) in free[r * words..][..words].iter_mut().enumerate() {
                        let next = word(xw + w + 1);
                        *blocked |= if xb == 0 {
                            prev
                        } else {
                            (prev >> xb) | (next << (64 - xb))
                        };
                        prev = next;
                    }
                }
            }
        }

        // We complement the result, and gather the nonzero words
        let (mut count, mut total) = (0, 0);
        for (i, w) in free.iter_mut().enumerate() {
            *w = !*w & ring_mask;
            nonzero[count] = (*w, i as u32);
            count += (*w != 0) as usize;
            total += w.count_ones();
        }
        if total == 0 {
            return 0;
        }

        // The best seed is identified by the index of its bit in free
        let best = if total <= MAX_FREE {
            // Just a few free rotations (the common case): we consider all
            // of them, with a single loop that has no other branches
            let (mut best_cost, mut best) = (u64::MAX, 0);
            let mut i = 0;
            for _ in 0..total {
                let (word, index) = nonzero[i];
                let bit = index as usize * 64 + word.trailing_zeros() as usize;
                // SAFETY: the ring keys have been checked above
                let cost = unsafe {
                    Self::cost(
                        rings,
                        log2,
                        ring_keys,
                        bit / (64 * words),
                        bit % (64 * words),
                    )
                };
                (best_cost, best) = if cost < best_cost {
                    (cost, bit)
                } else {
                    (best_cost, best)
                };
                // We move to the next word when no bits are left
                let word = word & (word - 1);
                nonzero[i].0 = word;
                i += (word == 0) as usize;
            }
            best
        } else {
            self.search_many()
        };

        let (r, j) = (best / (64 * words), best % (64 * words));
        if self.place(rings, keys, r, j) {
            rings.seed(r, j)
        } else {
            self.search_distinct(keys, best)
        }
    }

    /// Removes from `free` the free rotations of the bucket being searched
    /// that need not be considered, leaving for each layout at most one
    /// rotation more than the keys of the bucket.
    ///
    /// The rotations at which some key wraps around the end of its slice
    /// divide the rotations of a layout into intervals. In an interval all
    /// keys move by the same amount, so the cost does not decrease with the
    /// rotation, and two keys are mapped to the same slot either by all
    /// rotations or by none. Thus, we keep just the first free rotation of
    /// each interval: no other one has a smaller cost, and if the first one
    /// maps two keys to the same slot, so do the other ones.
    #[inline(never)]
    fn prune(&mut self) {
        let (n, layouts) = (self.rings.len, self.rings.layouts);
        for (r, free) in self.free.chunks_exact_mut(n.div_ceil(64)).enumerate() {
            self.wraps.fill(0);
            self.wraps[0] = 1;
            for ring_key in self.ring_keys.chunks_exact(layouts) {
                // A key with ring position zero never wraps around, and
                // yields rotation 0
                let j = (n - ring_key[r] as u32 as usize) & (n - 1);
                self.wraps[j / 64] |= 1 << (j % 64);
            }
            first_free(free, &self.wraps);
        }
    }

    /// Returns the index of the bit in `free` of the free rotation of minimum
    /// [cost] of the bucket being searched, as [`search`] does, when there are
    /// many free rotations: we consider only those kept by [`prune`].
    ///
    /// [cost]: Self::cost
    /// [`search`]: Self::search
    /// [`prune`]: Self::prune
    #[inline(never)]
    fn search_many(&mut self) -> usize {
        self.prune();
        let rings = self.rings;
        let ring_bits = 64 * rings.len.div_ceil(64);
        let mut best = (u64::MAX, 0);
        for (i, &word) in self.free.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                let bit = i * 64 + word.trailing_zeros() as usize;
                word &= word - 1;
                let (r, j) = (bit / ring_bits, bit % ring_bits);
                // SAFETY: search checked the ring keys of the bucket being
                // searched using the rings of this sweep
                let cost = unsafe { Self::cost(&rings, &self.log2, &self.ring_keys, r, j) };
                best = best.min((cost, bit));
            }
        }
        best.1
    }

    /// Marks as used the slots of the given keys for rotation `j` of
    /// layout `r`, which must be free, unless two keys are mapped to
    /// the same slot, in which case nothing happens and the method returns
    /// `false`.
    #[inline(always)]
    fn place(&mut self, rings: &Rings, keys: &[u64], r: usize, j: usize) -> bool {
        let g = *self.g;
        let bit = |key: u64| {
            let offset = rings.offset(g.offsets(key), r);
            let (first, x) = rings.ring(g.slice_begin(key), offset);
            let p = rings.slot(first, x, j);
            (rings.word(p), 1u64 << ((p >> rings.log2_stride) % 64))
        };
        // The slots were free: a used slot has been marked by a previous
        // key of the bucket
        let mut collisions = 0;
        for &key in keys {
            let (w, mask) = bit(key);
            collisions |= self.used[w] & mask;
            self.used[w] |= mask;
        }
        if collisions != 0 {
            for &key in keys {
                let (w, mask) = bit(key);
                self.used[w] &= !mask;
            }
        }
        collisions == 0
    }

    /// Returns the seed of minimum [cost] among the free rotations of the
    /// bucket being searched that map its keys to distinct slots, as
    /// [`search`] does (in case of equal costs, the first rotation of the
    /// first layout is chosen), and marks the slots as used; returns zero
    /// if there is no such rotation.
    ///
    /// [`search`] calls this method when the free rotation of minimum cost,
    /// whose bit in `free` has index `failed`, maps two keys to the same
    /// slot, which happens for about 1.5% of the buckets with the default
    /// parameters. More than half of the times the next rotation in order
    /// of cost is suitable, and a few attempts are almost always enough:
    /// thus, after computing the costs of the remaining free rotations kept by
    /// [`prune`], we find the first [`SELECTIONS`] candidates by scanning, and
    /// we sort the other ones only if all of them fail.
    ///
    /// [cost]: Self::cost
    /// [`search`]: Self::search
    /// [`prune`]: Self::prune
    #[cold]
    #[inline(never)]
    fn search_distinct(&mut self, keys: &[u64], failed: usize) -> usize {
        // Keys with the same signature are mapped to the same slot by every
        // seed, so the bucket must be bumped: we return at once, rather than
        // trying all free rotations (e.g., duplicate keys yield large
        // buckets of this kind)
        if has_equal_sigs(keys) {
            return 0;
        }
        let rings = self.rings;
        let ring_bits = 64 * rings.len.div_ceil(64);
        // We prune before removing the failed rotation: otherwise, it would be
        // replaced by the next free rotation of its interval, which fails,
        // too. If search_many has already pruned the free rotations, pruning
        // them again has no effect.
        self.prune();
        self.free[failed / 64] &= !(1 << (failed % 64));
        // The remaining free rotations, each with its cost
        let free = self.free.iter().map(|w| w.count_ones() as usize).sum();
        let mut candidates = Vec::with_capacity(free);
        for (i, &word) in self.free.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                let bit = i * 64 + word.trailing_zeros() as usize;
                word &= word - 1;
                let (r, j) = (bit / ring_bits, bit % ring_bits);
                // SAFETY: search checked the ring keys of the bucket being
                // searched using the rings of this sweep
                let cost = unsafe { Self::cost(&rings, &self.log2, &self.ring_keys, r, j) };
                candidates.push((cost, bit));
            }
        }
        let mut attempts = 0;
        while !candidates.is_empty() {
            if attempts == SELECTIONS {
                // In decreasing order, as from now on we take the last one
                candidates.sort_unstable_by(|a, b| b.cmp(a));
            }
            let next = if attempts < SELECTIONS {
                (0..candidates.len())
                    .min_by_key(|&i| candidates[i])
                    .unwrap()
            } else {
                candidates.len() - 1
            };
            attempts += 1;
            let (_, bit) = candidates.swap_remove(next);
            let (r, j) = (bit / ring_bits, bit % ring_bits);
            if self.place(&rings, keys, r, j) {
                return rings.seed(r, j);
            }
        }
        0
    }

    /// Processes the buckets of the range, logging them on `pl`; returns
    /// `None` if `allow_bump` is false and some bucket could not be placed
    /// (in which case the sweep stops immediately).
    ///
    /// The logger is passed by value because it is a clone of a concurrent
    /// logger owned by this sweep, which drops it when it ends.
    fn run(self, allow_bump: bool, pl: impl ProgressLog) -> Option<()> {
        let rings = self.rings;
        // The parameters of the rings are used as shift amounts and masks
        // in the innermost loops: we compile a version of the sweep in
        // which those of the default configuration are constants
        let default = Rings {
            word_mask: rings.word_mask,
            ..Rings::DEFAULT
        };
        if rings == default {
            self.sweep(&default, allow_bump, pl)
        } else {
            self.sweep(&rings, allow_bump, pl)
        }
    }

    /// Implements [`run`]; `rings` must be equal to the rings of this
    /// sweep (the hot methods use it, rather than their copy, so that its
    /// fields can be constants).
    ///
    /// [`run`]: Self::run
    #[inline(always)]
    fn sweep(mut self, rings: &Rings, allow_bump: bool, pl: impl ProgressLog) -> Option<()> {
        let (lo, hi) = (self.lo, self.hi);
        let (sigs, g, weights) = (self.sigs, self.g, self.weights);
        let mut window = Window::new(weights);
        // The parts containing the buckets of the window
        let mut parts = Parts::new(sigs, lo..hi, Some(pl));
        let column = 64usize << rings.log2_stride;
        // The buckets in [lo..next) have entered the window, which holds
        // those not yet placed; oldest is the first of them
        let (mut oldest, mut next) = (lo, lo);
        loop {
            if window.is_empty() {
                // The window restarts from the next nonempty bucket
                oldest = parts.next_nonempty(sigs, g, next);
                if oldest == hi {
                    break;
                }
                next = oldest;
            }
            // The columns before the first slice of the oldest bucket contain
            // slots that are no longer reachable
            while self.first_slot + column <= g.first_slice(oldest) {
                self.retire_column(rings);
            }
            // The buckets up to WINDOW buckets after the oldest one enter
            let end = (oldest + WINDOW).min(hi);
            parts.for_each_size(sigs, g, next..end, |b, size| {
                if size != 0 {
                    window.push(b, size, weights);
                }
            });
            next = end;
            // We place buckets in order of priority until the oldest one is
            // placed, so that the window can move forward
            loop {
                let b = window
                    .pop(oldest)
                    .expect("the oldest bucket is in the window");
                let seed = self.search(rings, parts.keys(sigs, b), b);
                self.seeds[b - lo] = T::from_seed(seed);
                if seed == 0 && !allow_bump {
                    return None;
                }
                if b == oldest {
                    break;
                }
            }
            if let Some(b) = window.first_in(oldest + 1, next) {
                oldest = b;
            }
        }
        // The remaining columns
        for _ in 0..=rings.word_mask >> rings.log2_stride {
            self.retire_column(rings);
        }
        Some(())
    }
}

/// A part loaded by a sweep (see [`PartSource::load`]).
#[derive(Default)]
struct Part {
    /// The index of the part (`usize::MAX` if the buffers are unused).
    index: usize,
    /// The first loaded bucket.
    first_bucket: usize,
    /// The end of the loaded buckets.
    end_bucket: usize,
    /// The signatures of the loaded buckets, grouped by bucket.
    sigs: Vec<u64>,
    /// The position in `sigs` of the first signature of each loaded
    /// bucket, followed by the number of signatures.
    begin: Vec<usize>,
}

/// The parts loaded by a sweep, restricted to a range of buckets: the
/// buckets of the window are consecutive, so a few parts are enough.
struct Parts<S: PartSource, P> {
    /// The range of buckets.
    range: Range<usize>,
    /// The loaded parts.
    parts: Vec<Part>,
    /// A temporary buffer for loading parts.
    temp: Vec<u64>,
    /// The state of the loader of the parts.
    loader: S::Loader,
    /// The logger updated with the number of buckets of each loaded part,
    /// if any.
    pl: Option<P>,
}

impl<S: PartSource, P: ProgressLog> Parts<S, P> {
    /// Creates a cache for the buckets of the given range, logging the
    /// buckets loaded on `pl`, if any.
    fn new(sigs: &S, range: Range<usize>, pl: Option<P>) -> Self {
        // The window can span (WINDOW >> log2_min_buckets) + 1 parts, and we
        // keep the last one when loading the next
        let slots = (WINDOW >> sigs.log2_min_buckets()) + 2;
        Self {
            range,
            parts: (0..slots)
                .map(|_| Part {
                    index: usize::MAX,
                    ..Default::default()
                })
                .collect(),
            temp: vec![],
            loader: S::Loader::default(),
            pl,
        }
    }

    /// Loads the part of bucket `b`, if necessary, replacing the oldest
    /// loaded part.
    #[inline(always)]
    fn ensure(&mut self, sigs: &S, g: &Geometry, b: usize) {
        let p = sigs.part(b);
        if self.parts.iter().any(|part| part.index == p) {
            return;
        }
        self.load(sigs, g, p);
    }

    /// Loads part `p`, replacing the oldest loaded part.
    #[inline(never)]
    fn load(&mut self, sigs: &S, g: &Geometry, p: usize) {
        // An unused slot, or the one of the oldest part (parts are loaded
        // in increasing order)
        let slot = (0..self.parts.len())
            .find(|&i| self.parts[i].index == usize::MAX)
            .unwrap_or_else(|| {
                (0..self.parts.len())
                    .min_by_key(|&i| self.parts[i].index)
                    .unwrap()
            });
        let part = &mut self.parts[slot];
        let buckets = sigs.buckets(p);
        let first = buckets.start.max(self.range.start);
        let end = buckets.end.min(self.range.end);
        sigs.load(
            &mut self.loader,
            p,
            g,
            first..end,
            &mut part.sigs,
            &mut part.begin,
            &mut self.temp,
        );
        part.index = p;
        part.first_bucket = first;
        part.end_bucket = end;
        if let Some(pl) = &mut self.pl {
            pl.update_with_count(end - first);
        }
    }

    /// Returns the loaded part of bucket `b`.
    #[inline(always)]
    fn part(&self, sigs: &S, b: usize) -> &Part {
        let p = sigs.part(b);
        self.parts
            .iter()
            .find(|part| part.index == p)
            .expect("the part is loaded")
    }

    /// Returns the size of bucket `b`, loading its part if necessary.
    #[inline(always)]
    fn size(&mut self, sigs: &S, g: &Geometry, b: usize) -> usize {
        self.ensure(sigs, g, b);
        let part = self.part(sigs, b);
        let i = b - part.first_bucket;
        part.begin[i + 1] - part.begin[i]
    }

    /// Returns the first bucket from `b` on that is not empty, or the end of
    /// the range, loading parts as necessary.
    fn next_nonempty(&mut self, sigs: &S, g: &Geometry, mut b: usize) -> usize {
        while b < self.range.end && self.size(sigs, g, b) == 0 {
            b += 1;
        }
        b
    }

    /// Calls `f` on each bucket of `range` and its size, loading parts as
    /// necessary (a part is looked up just once).
    #[inline(always)]
    fn for_each_size(
        &mut self,
        sigs: &S,
        g: &Geometry,
        range: Range<usize>,
        mut f: impl FnMut(usize, usize),
    ) {
        let mut b = range.start;
        while b < range.end {
            self.ensure(sigs, g, b);
            let part = self.part(sigs, b);
            let end = range.end.min(part.end_bucket);
            let first = part.first_bucket;
            for (i, w) in part.begin[b - first..=end - first].windows(2).enumerate() {
                f(b + i, w[1] - w[0]);
            }
            b = end;
        }
    }

    /// Returns the signatures of the keys of bucket `b`, whose part must be
    /// loaded.
    #[inline(always)]
    fn keys(&self, sigs: &S, b: usize) -> &[u64] {
        let part = self.part(sigs, b);
        let i = b - part.first_bucket;
        &part.sigs[part.begin[i]..part.begin[i + 1]]
    }
}

/// Returns whether two of the given signatures are equal.
fn has_equal_sigs(sigs: &[u64]) -> bool {
    // Buckets are usually small, so we avoid allocating and sorting a copy
    if sigs.len() <= 16 {
        (1..sigs.len()).any(|i| sigs[..i].contains(&sigs[i]))
    } else {
        contains_duplicates(&mut sigs.to_vec())
    }
}

/// Given a bit mask whose ones are the starts of consecutive intervals, keeps
/// just the first bit set in `free` of each interval, if any; the bits
/// preceding the first start are cleared.
///
/// We add to the complement of `free` its bits at the starts: a start that is
/// not free generates a carry, which is propagated by the following bits that
/// are not free and stops at the first free bit, where both addends are zero,
/// so the bit of the sum is one. A carry out of a word is an interval
/// whose first free bit has not been found yet, so it continues as a start in
/// the next word.
#[inline(always)]
fn first_free(free: &mut [u64], starts: &[u64]) {
    let mut carry = false;
    for (free, &starts) in free.iter_mut().zip(starts) {
        let starts = starts | carry as u64;
        let blocked = !*free;
        let sum;
        (sum, carry) = blocked.overflowing_add(blocked & starts);
        *free &= starts | sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks [`first_free`] on all pairs of 8-bit masks, both within a word
    /// and across two words, against a bit-by-bit computation.
    #[test]
    fn test_first_free() {
        for shift in [0, 60] {
            let words = |mask: u128| [(mask << shift) as u64, ((mask << shift) >> 64) as u64];
            for starts in 0..1 << 8 {
                for free in 0..1 << 8 {
                    let mut expected = 0;
                    let mut searching = false;
                    for i in 0..8 {
                        searching |= starts & (1 << i) != 0;
                        if searching && free & (1 << i) != 0 {
                            expected |= 1 << i;
                            searching = false;
                        }
                    }
                    let mut result = words(free);
                    first_free(&mut result, &words(starts));
                    assert_eq!(result, words(expected));
                }
            }
        }
    }
}
