/*
 * SPDX-FileCopyrightText: 2026 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

use std::borrow::Borrow;

use anyhow::Result;
use dsi_progress_logger::{ProgressLogger, no_logs};
use mem_dbg::{FlatType, MemSize};
use sux::bits::BitFieldVec;
use sux::func::phastr::{LevelParams, SeedStore, SeedStoreBuild};
use sux::func::{PHastR, PHastRBuilder};
use sux::traits::TryIntoUnaligned;
use sux::utils::{FromSlice, LineLender, ToSig};
use value_traits::slices::SliceByValue;

/// Builds a function on the first `n` integers from a slice, and checks that
/// it is a minimal perfect hash function.
fn check<D: SeedStoreBuild + MemSize + FlatType>(n: usize, builder: PHastRBuilder) -> Result<()> {
    let keys: Vec<u64> = (0..n as u64).collect();
    let phf = <PHastR<u64, D>>::try_par_new_with_builder(&keys, builder, no_logs![])?;
    assert_eq!(phf.len(), n);
    let mut seen = vec![false; n];
    for key in &keys {
        let v = phf.get(key);
        assert!(v < n, "{v} >= {n}");
        assert!(!seen[v], "duplicate output {v}");
        seen[v] = true;
    }
    Ok(())
}

#[test]
fn test_small() -> Result<()> {
    // 4096 is the largest number of keys of a last level
    for n in [0, 1, 2, 3, 10, 100, 1000, 4096, 4097, 5000, 10000] {
        check::<Box<[u8]>>(n, PHastRBuilder::default())?;
        check::<BitFieldVec<Box<[usize]>>>(n, PHastRBuilder::default().seed_bits(10))?;
        for log2_layouts in 0..=3 {
            check::<Box<[u8]>>(
                n,
                PHastRBuilder::default()
                    .log2_layouts(log2_layouts)
                    .log2_slice_len(8),
            )?;
        }
    }
    Ok(())
}

#[test]
fn test_medium() -> Result<()> {
    check::<Box<[u8]>>(1_000_000, PHastRBuilder::default())?;
    check::<Box<[u8]>>(300_000, PHastRBuilder::default().bucket_size(5.0))?;
    // Rings of four words (10-bit seeds, or a single layout) and two words
    // (two layouts); with the default parameters rings have one word
    check::<BitFieldVec<Box<[usize]>>>(
        300_000,
        PHastRBuilder::default()
            .seed_bits(10)
            .log2_slice_len(11)
            .bucket_size(6.0),
    )?;
    check::<Box<[u8]>>(300_000, PHastRBuilder::default().log2_layouts(1))?;
    check::<Box<[u8]>>(300_000, PHastRBuilder::default().log2_layouts(0))?;
    check::<BitFieldVec<Box<[usize]>>>(
        300_000,
        PHastRBuilder::default()
            .seed_bits(11)
            .log2_slice_len(12)
            .bucket_size(6.75),
    )?;
    // Longer slices, and thus a larger stride
    check::<Box<[u8]>>(300_000, PHastRBuilder::default().log2_slice_len(12))?;
    check::<Box<[u8]>>(300_000, PHastRBuilder::default().log2_slice_len(16))?;
    // Rings shorter than a word: a layout has four rotations
    check::<Box<[u8]>>(
        100_000,
        PHastRBuilder::default()
            .seed_bits(4)
            .log2_slice_len(8)
            .bucket_size(2.0),
    )?;
    // Slices with fewer slots than there are seeds: rotations are redundant
    check::<Box<[u8]>>(300_000, PHastRBuilder::default().log2_slice_len(6))?;
    // All numbers of layouts with short slices
    for log2_layouts in 0..=3 {
        check::<Box<[u8]>>(
            100_000,
            PHastRBuilder::default()
                .log2_layouts(log2_layouts)
                .log2_slice_len(8),
        )?;
    }
    check::<Box<[u8]>>(100_000, PHastRBuilder::default())?;
    check::<BitFieldVec<Box<[usize]>>>(100_000, PHastRBuilder::default().seed_bits(10))?;
    // A different seed
    check::<Box<[u8]>>(100_000, PHastRBuilder::default().seed(42))
}

#[test]
fn test_large_buckets() -> Result<()> {
    // Large buckets (kept in a heap, and with several groups of keys) and
    // very long rings
    for log2_layouts in [0, 2] {
        check::<BitFieldVec<Box<[usize]>>>(
            20_000,
            PHastRBuilder::default()
                .seed_bits(16)
                .log2_layouts(log2_layouts)
                .log2_slice_len(16)
                .bucket_size(64.0),
        )?;
    }
    check::<Box<[u8]>>(100_000, PHastRBuilder::default().bucket_size(64.0))
}

#[cfg(feature = "rayon")]
#[test]
fn test_many_chunks() -> Result<()> {
    // Many threads, and hence many chunks and gaps, with long slices
    let pool = rayon::ThreadPoolBuilder::new().num_threads(16).build()?;
    pool.install(|| {
        check::<BitFieldVec<Box<[usize]>>>(
            2_000_000,
            PHastRBuilder::default()
                .seed_bits(10)
                .log2_slice_len(11)
                .bucket_size(6.0),
        )?;
        check::<Box<[u8]>>(2_000_000, PHastRBuilder::default())
    })
}

#[cfg(feature = "rayon")]
#[test]
fn test_threads() -> Result<()> {
    // Chunks and gaps depend on the number of threads; without slow tests,
    // the key sets are just large enough for three chunks
    let (threads, n8, n10): (&[usize], _, _) = if cfg!(feature = "slow_tests") {
        (&[1, 2, 3, 8, 16], 2_000_000, 1_000_000)
    } else {
        (&[1, 3], 400_000, 500_000)
    };
    for &threads in threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        pool.install(|| {
            check::<Box<[u8]>>(n8, PHastRBuilder::default())?;
            check::<BitFieldVec<Box<[usize]>>>(
                n10,
                PHastRBuilder::default()
                    .seed_bits(10)
                    .log2_slice_len(11)
                    .bucket_size(6.0),
            )
        })?;
    }
    Ok(())
}

#[test]
fn test_logging() -> Result<()> {
    // With a million keys the second level is not the last one (even with
    // one thread), so all phases are logged; logging does not change the
    // function
    let keys: Vec<u64> = (0..1_000_000).collect();
    let quiet = <PHastR<u64>>::try_par_new(&keys, no_logs![])?;
    // Without a logger, log macros do not format their arguments
    let _ = env_logger::builder()
        .is_test(true)
        .filter_level(log::LevelFilter::Info)
        .try_init();
    let mut pl = ProgressLogger::default();
    let par = <PHastR<u64>>::try_par_new(&keys, &mut pl)?;
    assert_eq!(format!("{par:?}"), format!("{quiet:?}"));
    for offline in [false, true] {
        let phf = <PHastR<u64>>::try_new_with_builder(
            FromSlice::new(&keys),
            PHastRBuilder::default().offline(offline),
            &mut pl,
        )?;
        assert_eq!(format!("{phf:?}"), format!("{quiet:?}"));
    }
    Ok(())
}

#[test]
fn test_parameter_checks() {
    let keys: Vec<u64> = (0..1000).collect();
    let build = |builder: PHastRBuilder| {
        <PHastR<u64>>::try_par_new_with_builder(&keys, builder, no_logs![])
    };
    // Seeds too large for the storage
    assert!(build(PHastRBuilder::default().seed_bits(10)).is_err());
    // Too many layouts for the slice length
    assert!(build(PHastRBuilder::default().log2_layouts(3)).is_err());
    // Too many layouts for the number of seed bits
    assert!(build(PHastRBuilder::default().seed_bits(2)).is_err());
    // Too few seed bits
    assert!(build(PHastRBuilder::default().seed_bits(1).log2_layouts(0)).is_err());
    // Offline mode needs a lender
    assert!(build(PHastRBuilder::default().offline(true)).is_err());
    // Expected bucket sizes out of range (at most an eighth of the slice
    // length, and at most 64)
    for bucket_size in [f64::NAN, f64::INFINITY, -1.0, 0.0, 0.5, 64.5, 1000.0] {
        assert!(build(PHastRBuilder::default().bucket_size(bucket_size)).is_err());
    }
    assert!(build(PHastRBuilder::default().log2_slice_len(8).bucket_size(33.0)).is_err());
    assert!(build(PHastRBuilder::default().log2_slice_len(2)).is_err());
    assert!(build(PHastRBuilder::default().bucket_size(1.0)).is_ok());
    assert!(build(PHastRBuilder::default().bucket_size(64.0)).is_ok());
    // Weights out of range
    assert!(build(PHastRBuilder::default().weights([1 << 33, 0, 0, 0, 0, 0, 0])).is_err());
}

#[test]
fn test_construction_failures() {
    // Construction can fail with very short slices or very large buckets
    let keys: Vec<u64> = (0..20_000).collect();
    let err = <PHastR<u64>>::try_par_new_with_builder(
        &keys,
        PHastRBuilder::default()
            .log2_layouts(0)
            .log2_slice_len(4)
            .bucket_size(2.0),
        no_logs![],
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("Could not build the last level"),
        "{err}"
    );
    let keys: Vec<u64> = (0..100_000).collect();
    let err = <PHastR<u64>>::try_par_new_with_builder(
        &keys,
        PHastRBuilder::default()
            .seed_bits(2)
            .log2_layouts(0)
            .log2_slice_len(9)
            .bucket_size(64.0),
        no_logs![],
    )
    .unwrap_err();
    assert!(err.to_string().contains("could be placed"), "{err}");
}

#[test]
fn test_weights_and_generic_queries() -> Result<()> {
    // Explicit default weights give the same function, and the generic
    // query code gives the same outputs as the code with constant shifts
    let keys: Vec<u64> = (0..300_000).collect();
    let phf = <PHastR<u64>>::try_par_new(&keys, no_logs![])?;
    let weighted = <PHastR<u64>>::try_par_new_with_builder(
        &keys,
        PHastRBuilder::default().weights([-52000, 53315, 105861, 138629, 156944, 175176, 186591]),
        no_logs![],
    )?;
    assert_eq!(format!("{weighted:?}"), format!("{phf:?}"));
    // Other weights give a valid function
    let other = <PHastR<u64>>::try_par_new_with_builder(
        &keys,
        PHastRBuilder::default().weights([0, 1 << 16, 2 << 16, 3 << 16, 4 << 16, 5 << 16, 6 << 16]),
        no_logs![],
    )?;
    let generic = phf.clone().generic_queries();
    let mut seen = vec![false; keys.len()];
    for key in &keys {
        assert_eq!(generic.get(key), phf.get(key));
        let v = other.get(key);
        assert!(!seen[v]);
        seen[v] = true;
    }
    Ok(())
}

/// Serialization with serde and deserialization give the same function.
#[cfg(feature = "serde")]
#[test]
fn test_serde() -> Result<()> {
    fn round_trip<T: serde::Serialize + serde::de::DeserializeOwned + std::fmt::Debug>(
        t: &T,
    ) -> Result<()> {
        let json = serde_json::to_string(t)?;
        let back: T = serde_json::from_str(&json)?;
        assert_eq!(format!("{back:?}"), format!("{t:?}"));
        Ok(())
    }
    let keys: Vec<u64> = (0..100_000).collect();
    round_trip(&<PHastR<u64>>::try_par_new(&keys, no_logs![])?)?;
    let phf = <PHastR<u64, BitFieldVec<Box<[usize]>>>>::try_par_new_with_builder(
        &keys,
        PHastRBuilder::default().seed_bits(10).log2_slice_len(11),
        no_logs![],
    )?;
    round_trip(&phf)?;
    round_trip(&phf.try_into_unaligned()?)?;
    let keys: Vec<String> = (0..10_000).map(|i| format!("key{i}")).collect();
    round_trip(&<PHastR<str>>::try_par_new(&keys, no_logs![])?)?;
    Ok(())
}

#[test]
fn test_clone_unsized() -> Result<()> {
    // Functions are Send and Sync whatever the type of the keys
    fn send_sync<T: Send + Sync>() {}
    send_sync::<PHastR<str>>();
    send_sync::<PHastR<u64, BitFieldVec<Box<[usize]>>>>();
    // Clone and Debug do not require the type of the keys to implement them
    let keys = ["a", "b", "c"];
    let phf = <PHastR<str>>::try_par_new(&keys, no_logs![])?;
    let clone = phf.clone();
    assert_eq!(format!("{phf:?}"), format!("{clone:?}"));
    for key in keys {
        assert_eq!(clone.get(key), phf.get(key));
    }
    Ok(())
}

#[test]
fn test_unaligned_round_trip() -> Result<()> {
    // Conversion to unaligned reads and back, for both seed storages (seeds
    // and remapping sequence are already padded, so nothing changes)
    let keys: Vec<u64> = (0..100_000).collect();
    let phf = <PHastR<u64>>::try_par_new(&keys, no_logs![])?;
    let back: PHastR<u64> = phf.clone().try_into_unaligned()?.into();
    assert_eq!(format!("{back:?}"), format!("{phf:?}"));
    for key in &keys {
        assert_eq!(back.get(key), phf.get(key));
    }
    let phf = <PHastR<u64, BitFieldVec<Box<[usize]>>>>::try_par_new_with_builder(
        &keys,
        PHastRBuilder::default().seed_bits(10).log2_slice_len(11),
        no_logs![],
    )?;
    let back: PHastR<u64, BitFieldVec<Box<[usize]>>> = phf.clone().try_into_unaligned()?.into();
    assert_eq!(format!("{back:?}"), format!("{phf:?}"));
    for key in &keys {
        assert_eq!(back.get(key), phf.get(key));
    }
    Ok(())
}

#[test]
fn test_temp_dir() -> Result<()> {
    // Offline construction with temporary files in a given directory
    let keys: Vec<u64> = (0..100_000).collect();
    let dir = tempfile::tempdir()?;
    let phf = <PHastR<u64>>::try_new_with_builder(
        FromSlice::new(&keys),
        PHastRBuilder::default().offline(true).temp_dir(dir.path()),
        no_logs![],
    )?;
    let mem = <PHastR<u64>>::try_new(FromSlice::new(&keys), no_logs![])?;
    for key in &keys {
        assert_eq!(phf.get(key), mem.get(key));
    }
    // A missing directory makes the construction fail, naming it
    let missing = dir.path().join("missing");
    let err = <PHastR<u64>>::try_new_with_builder(
        FromSlice::new(&keys),
        PHastRBuilder::default().offline(true).temp_dir(&missing),
        no_logs![],
    )
    .expect_err("construction in a missing directory must fail");
    assert!(
        format!("{err:#}").contains(&missing.display().to_string()),
        "unexpected error: {err:#}"
    );
    Ok(())
}

#[test]
fn test_lender() -> Result<()> {
    // The constructors reading keys from a lender, in memory and offline
    let keys: Vec<u64> = (0..100_000).collect();
    for builder in [
        PHastRBuilder::default(),
        PHastRBuilder::default().offline(true),
    ] {
        let phf = <PHastR<u64>>::try_new_with_builder(FromSlice::new(&keys), builder, no_logs![])?;
        assert_eq!(phf.len(), keys.len());
        let mut seen = vec![false; keys.len()];
        for key in &keys {
            let v = phf.get(key);
            assert!(!seen[v], "duplicate output {v}");
            seen[v] = true;
        }
    }
    let phf = <PHastR<u64>>::try_new(FromSlice::new(&keys), no_logs![])?;
    assert_eq!(phf.len(), keys.len());
    Ok(())
}

#[test]
fn test_unaligned() -> Result<()> {
    for (bits, log2_slice_len, n) in [
        (10, 11, 300_000),
        (12, 12, 300_000),
        (16, 12, 10_000),
        (10, 11, 0),
    ] {
        let keys: Vec<u64> = (0..n as u64).collect();
        let phf = <PHastR<u64, BitFieldVec<Box<[usize]>>>>::try_par_new_with_builder(
            &keys,
            PHastRBuilder::default()
                .seed_bits(bits)
                .log2_slice_len(log2_slice_len)
                .bucket_size(6.0),
            no_logs![],
        )?;
        let expected: Vec<usize> = keys.iter().map(|k| phf.get(k)).collect();
        let phf = phf.try_into_unaligned()?;
        for (k, &e) in keys.iter().zip(&expected) {
            assert_eq!(phf.get(k), e);
        }
        let phf: PHastR<u64, BitFieldVec<Box<[usize]>>> = phf.into();
        for (k, &e) in keys.iter().zip(&expected) {
            assert_eq!(phf.get(k), e);
        }
    }
    Ok(())
}

/// Checks that streams of several lengths return the same values as single
/// queries, for keys in the set (the first half) and outside of it.
fn check_stream<D: SeedStore, R: SliceByValue<Value = usize>>(
    phf: &PHastR<u64, D, Box<[LevelParams]>, R>,
    keys: &[u64],
) {
    let expected: Vec<usize> = keys.iter().map(|k| phf.get(k)).collect();
    for len in [1, 2, 63, 64, 65, 127, 128, 129, 1000, 1024, 1025, 1153] {
        for (keys, expected) in keys.chunks(len).zip(expected.chunks(len)).take(2000) {
            assert!(phf.get_stream(keys).eq(expected.iter().copied()));
        }
    }
    assert!(phf.get_stream(keys).eq(expected.iter().copied()));

    // The first part with next, and the rest with fold
    for len in [0, 1, 64, 100, 1000, 1024, 2000] {
        let len = len.min(keys.len());
        // Keys can also be returned by value
        let mut stream = phf.get_stream(keys.iter().copied());
        assert_eq!(stream.len(), keys.len());
        let mut values = vec![];
        for i in 0..len {
            values.extend(stream.next());
            assert_eq!(stream.len(), keys.len() - i - 1);
        }
        stream.for_each(|value| values.push(value));
        assert_eq!(values, expected);
    }
}

#[test]
fn test_stream() -> Result<()> {
    // With very large buckets most keys are bumped, many of them more than
    // once, so all chunks handle bumped keys
    for (n, bucket_size) in [
        (0, 4.25),
        (1, 4.25),
        (100, 4.25),
        (100_000, 4.25),
        (100_000, 8.0),
    ] {
        let keys: Vec<u64> = (0..2 * n as u64).collect();
        let builder = || PHastRBuilder::default().bucket_size(bucket_size);
        let phf = <PHastR<u64>>::try_par_new_with_builder(&keys[..n], builder(), no_logs![])?;
        check_stream(&phf, &keys);
        // Keys outside the original set, if it is empty
        assert!(phf.get_stream(0..200).eq((0..200).map(|k| phf.get(k))));
        let phf = <PHastR<u64, BitFieldVec<Box<[usize]>>>>::try_par_new_with_builder(
            &keys[..n],
            builder().seed_bits(10).log2_slice_len(11),
            no_logs![],
        )?;
        check_stream(&phf, &keys);
        check_stream(&phf.try_into_unaligned()?, &keys);
    }
    Ok(())
}

/// Keys that own memory, returned by value or by reference.
#[test]
fn test_stream_str() -> Result<()> {
    let keys: Vec<String> = (0..10_000).map(|i| i.to_string()).collect();
    let phf = <PHastR<str>>::try_par_new(&keys, no_logs![])?;
    let expected: Vec<usize> = keys.iter().map(|k| phf.get(k.as_str())).collect();
    assert!(
        phf.get_stream(keys.iter().map(String::as_str))
            .eq(expected.iter().copied())
    );
    assert!(phf.get_stream(keys).eq(expected));
    Ok(())
}

/// The iterator on the keys is not advanced before the first value is
/// requested, it is advanced by a bounded number of keys, and it is not used
/// after its end.
#[test]
fn test_stream_advance() -> Result<()> {
    let keys: Vec<u64> = (0..10_000).collect();
    let phf = <PHastR<u64>>::try_par_new(&keys, no_logs![])?;
    for n in [0, 10, 64, 128, 1000, 1024, 5000] {
        let read = std::cell::Cell::new(0);
        // Not fused, and without an upper bound
        let iter = std::iter::from_fn(|| {
            read.set(read.get() + 1);
            (read.get() != n + 1).then(|| keys[read.get() % 10_000])
        });
        let mut stream = phf.get_stream(iter);
        assert_eq!(read.get(), 0);
        for i in 0..n {
            assert!(stream.next().is_some());
            // The bound in the documentation of get_stream
            assert!(read.get() <= i + 1 + 1152);
        }
        for _ in 0..200 {
            assert_eq!(stream.next(), None);
            assert_eq!(stream.size_hint(), (0, Some(0)));
        }
        assert_eq!(read.get(), n + 1);
    }
    Ok(())
}

#[test]
fn test_duplicates() {
    let keys: Vec<u64> = vec![1, 2, 3, 2];
    assert!(<PHastR<u64>>::try_par_new(&keys, no_logs![]).is_err());
}

/// A key whose 64-bit signature with seed 0 collides with that of another key
/// for the first 2 · `COLLIDING` keys (pairs 2*i*, 2*i* + 1); other seeds give
/// independent signatures.
#[derive(Clone, Copy)]
struct CollidingKey(u64);
const COLLIDING: u64 = 2000;

impl ToSig<[u64; 1]> for CollidingKey {
    fn to_sig(key: impl Borrow<Self>, seed: u64) -> [u64; 1] {
        let k = key.borrow().0;
        if seed == 0 && k < 2 * COLLIDING {
            <u64 as ToSig<[u64; 1]>>::to_sig(k / 2, 0)
        } else {
            <u64 as ToSig<[u64; 1]>>::to_sig(k, seed)
        }
    }
}

#[test]
fn test_signature_collisions() -> Result<()> {
    // Colliding signatures are bumped and separated by the signatures of the
    // following levels, with all configurations of the following levels (in
    // particular, with only the last level)
    for n in [5_000u64, 300_000] {
        let keys: Vec<CollidingKey> = (0..n).map(CollidingKey).collect();
        let phf = <PHastR<CollidingKey>>::try_par_new(&keys, no_logs![])?;
        let mut seen = vec![false; keys.len()];
        for &key in &keys {
            if key.0 < 2 * COLLIDING {
                assert!(phf.is_bumped(key));
            }
            let v = phf.get(key);
            assert!(!seen[v], "duplicate output {v}");
            seen[v] = true;
        }
    }
    // Equal keys are still detected
    let mut keys: Vec<CollidingKey> = (0..100_000).map(CollidingKey).collect();
    keys.push(CollidingKey(50_000));
    assert!(<PHastR<CollidingKey>>::try_par_new(&keys, no_logs![]).is_err());
    Ok(())
}

/// A memory-mapped function must take little memory beyond the mapping: with
/// the default flags mem_dbg does not follow references, so it counts only
/// the fields of the structure, whereas following references it must count
/// the same data as the original.
#[cfg(feature = "mmap")]
#[test]
fn test_mmap_mem_size() -> Result<()> {
    use epserde::prelude::*;
    use mem_dbg::{MemSize, SizeFlags};
    let keys: Vec<u64> = (0..1_000_000).collect();
    let phf = <PHastR<u64>>::try_par_new(&keys, no_logs![])?;
    let file = tempfile::NamedTempFile::new()?;
    phf.store_checked(file.path())?;
    // SAFETY: we just stored a valid structure into the file
    let case = unsafe { <PHastR<u64>>::mmap_checked(file.path(), Flags::empty()) }?;
    let mapped = case.uncase();
    let owned_size = phf.mem_size(SizeFlags::default());
    let mapped_size = mapped.mem_size(SizeFlags::default());
    let mapped_followed = mapped.mem_size(SizeFlags::FOLLOW_REFS);
    assert!(
        mapped_size < 1024,
        "mapped structure takes {mapped_size} bytes"
    );
    assert!(
        mapped_followed >= owned_size - 1024 && mapped_followed <= owned_size + 1024,
        "owned {owned_size} bytes, mapped following references {mapped_followed} bytes"
    );
    for key in &keys {
        assert_eq!(mapped.get(key), phf.get(key));
    }
    Ok(())
}

#[test]
fn test_strings() -> Result<()> {
    let keys: Vec<String> = (0..200_000).map(|i| format!("key{i}")).collect();
    let refs: Vec<&str> = keys.iter().map(|s| s.as_str()).collect();
    let phf = <PHastR<str>>::try_par_new(&refs, no_logs![])?;
    let mut seen = vec![false; keys.len()];
    for key in &keys {
        let v = phf.get(key.as_str());
        assert!(!seen[v], "duplicate output {v}");
        seen[v] = true;
    }
    // Lines from a reader give the same function
    for offline in [false, true] {
        let lines = <PHastR<str>>::try_new_with_builder(
            LineLender::new(std::io::Cursor::new(keys.join("\n"))),
            PHastRBuilder::default().offline(offline),
            no_logs![],
        )?;
        assert_eq!(format!("{lines:?}"), format!("{phf:?}"));
    }
    Ok(())
}

/// Functions with seeds stored in bytes, in bit-field vectors, and in
/// bit-field vectors with unaligned reads are deserialized zero-copy (the
/// type annotations check at compile time that seeds, level parameters, and
/// the remapping sequence are borrowed), and give the same outputs.
#[cfg(feature = "epserde")]
#[test]
fn test_epserde() -> Result<()> {
    use epserde::prelude::*;
    use epserde::utils::AlignedCursor;
    use sux::bits::{BitFieldVecU, BitVec};
    use sux::dict::EliasFano;
    use sux::func::phastr::LevelParams;
    use sux::rank_sel::SelectAdaptConst;
    use sux::traits::Unaligned;

    // The remapping sequence, given the type of its lower bits
    type DeserRemap<'a, L> =
        EliasFano<usize, SelectAdaptConst<BitVec<&'a [usize]>, &'a [usize], 12, 3>, L>;

    macro_rules! check_epserde {
        ($t:ty, $deser_d:ty, $low_bits:ty, $phf:expr) => {{
            let keys: Vec<u64> = (0..200_000).collect();
            let phf: $t = $phf(&keys)?;
            let mut cursor = <AlignedCursor<Aligned64>>::new();
            phf.serialize_checked(&mut cursor)?;
            let len = cursor.len();
            cursor.set_position(0);
            let case = <$t>::read_mem_checked(&mut cursor, len)?;
            let des: &PHastR<u64, $deser_d, &[LevelParams], DeserRemap<'_, $low_bits>> =
                case.uncase();
            assert_eq!(des.len(), keys.len());
            for key in &keys {
                assert_eq!(des.get(key), phf.get(key));
            }
        }};
    }

    let wide = || PHastRBuilder::default().seed_bits(10).log2_slice_len(11);
    check_epserde!(PHastR<u64>, &[u8], BitFieldVec<&[usize]>, |keys| {
        <PHastR<u64>>::try_par_new(keys, no_logs![])
    });
    check_epserde!(
        PHastR<u64, BitFieldVec<Box<[usize]>>>,
        BitFieldVec<&[usize]>,
        BitFieldVec<&[usize]>,
        |keys| <PHastR<u64, BitFieldVec<Box<[usize]>>>>::try_par_new_with_builder(
            keys,
            wide(),
            no_logs![]
        )
    );
    check_epserde!(
        Unaligned<PHastR<u64, BitFieldVec<Box<[usize]>>>>,
        BitFieldVecU<&[usize]>,
        BitFieldVecU<&[usize]>,
        |keys| -> Result<_> {
            Ok(
                <PHastR<u64, BitFieldVec<Box<[usize]>>>>::try_par_new_with_builder(
                    keys,
                    wide(),
                    no_logs![],
                )?
                .try_into_unaligned()?,
            )
        }
    );
    Ok(())
}
