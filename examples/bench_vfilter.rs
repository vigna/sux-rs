/*
 * SPDX-FileCopyrightText: 2023 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#![allow(clippy::collapsible_else_if)]
use anyhow::Result;
use clap::Parser;
use epserde::checked::Checkable;
use epserde::prelude::*;
use sux::{
    bits::{BitFieldVec, BitFieldVecU},
    cli::{Decompression, INCR, bench, init_env_logger, pack_strings, reservoir_sample},
    dict::VFilter,
    func::shard_edge::*,
    traits::{BitFieldSlice, Word},
    utils::{BinSafe, Sig, ToSig},
};

#[derive(Parser, Debug)]
#[command(about = "Benchmarks VFilter with strings or 64-bit integers.", long_about = None, next_line_help = true, max_term_width = 100)]
struct Args {
    /// The number of queries to perform.​
    n: usize,
    /// A name for the ε-serde serialized filter.​
    filter: String,
    /// The number of bits of the hashes used by the filter.​
    #[arg(short, long, default_value_t = 8)]
    bits: usize,
    /// A file containing UTF-8 keys, one per line, from which queries are
    /// sampled. If not specified, queries are multiples of a large odd
    /// constant, and thus mostly not keys of a structure built with -n (but
    /// queries take the same time on keys and non-keys).​
    #[arg(short = 'f', long)]
    filename: Option<String>,
    /// Decompress the file of keys using this format (by default, it is read
    /// as is).​
    #[arg(long, value_enum)]
    decompress: Option<Decompression>,
    /// The number of repetitions.​
    #[arg(short, long, default_value = "5")]
    repeats: usize,
    /// Shard/edge type.​
    #[arg(long = "shard-edge", short = 'E', value_enum, default_value_t)]
    shard_edge: sux::cli::ShardEdgeType,
    /// Use unaligned reads; this option has no effect if the hashes have 8,
    /// 16, 32, or 64 bits, as they are then stored in a boxed slice.​
    #[arg(long, short)]
    unaligned: bool,
}

macro_rules! dispatch_edge {
    ($args: expr, $main: ident, $ty: ty) => {{
        use sux::cli::ShardEdgeType;
        match $args.shard_edge {
            ShardEdgeType::Fuse3NoShards64 => $main::<$ty, [u64; 1], Fuse3NoShards>($args),
            ShardEdgeType::Fuse3NoShards128 => $main::<$ty, [u64; 2], Fuse3NoShards>($args),
            ShardEdgeType::Fuse3Shards => $main::<$ty, [u64; 2], Fuse3Shards>($args),
            ShardEdgeType::FuseAug3Shards => $main::<$ty, [u64; 2], FuseAug3Shards>($args),
            ShardEdgeType::FuseAug3FullSigs => $main::<$ty, [u64; 2], FuseAug3FullSigs>($args),
            ShardEdgeType::Fuse3FullSigs => $main::<$ty, [u64; 2], Fuse3FullSigs>($args),
            #[allow(deprecated)]
            ShardEdgeType::FuseLge3Shards => $main::<$ty, [u64; 2], FuseLge3Shards>($args),
            #[allow(deprecated)]
            ShardEdgeType::FuseLge3FullSigs => $main::<$ty, [u64; 2], FuseLge3FullSigs>($args),
            #[cfg(feature = "mwhc")]
            ShardEdgeType::Mwhc3 => $main::<$ty, [u64; 2], Mwhc3Shards>($args),
            #[cfg(feature = "mwhc")]
            ShardEdgeType::Mwhc3NoShards => $main::<$ty, [u64; 2], Mwhc3NoShards>($args),
        }
    }};
}

fn main() -> Result<()> {
    init_env_logger()?;

    let args = Args::parse();

    match args.bits {
        8 => dispatch_edge!(args, main_with_types_boxed_slice, u8),
        16 => dispatch_edge!(args, main_with_types_boxed_slice, u16),
        32 => dispatch_edge!(args, main_with_types_boxed_slice, u32),
        64 => dispatch_edge!(args, main_with_types_boxed_slice, u64),
        _ => dispatch_edge!(args, main_with_types_bit_field_vec, u64),
    }
}

fn main_with_types_boxed_slice<
    W: Word + BinSafe + TypeHash + AlignHash,
    S: Sig + Send + Sync,
    E: ShardEdge<S, 3>,
>(
    args: Args,
) -> Result<()>
where
    str: ToSig<S>,
    usize: ToSig<S>,
    u64: num_primitive::PrimitiveNumberAs<W>,
    Box<[W]>: BitFieldSlice<Value = W>,
    VFilter<usize, Box<[W]>, S, E>: Deserialize + Checkable,
    VFilter<str, Box<[W]>, S, E>: Deserialize + Checkable,
{
    if args.unaligned {
        log::warn!(
            "--unaligned has no effect with {}-bit hashes, which are stored in a boxed slice",
            args.bits
        );
    }

    if let Some(ref filename) = args.filename {
        let (packed, packed_offsets) = {
            let queries = reservoir_sample(filename, args.n, 42, args.decompress)?;
            pack_strings(&queries, args.n)
        };

        let filter = VFilter::<str, Box<[W]>, S, E>::load_full_checked(&args.filter)?;

        bench(args.n, args.repeats, || {
            let mut u = 0usize;
            for i in 0..args.n {
                let s = packed_offsets[i];
                let e = packed_offsets[i + 1];
                let q = unsafe { std::str::from_utf8_unchecked(&packed[s..e]) };
                u ^= filter.contains(q) as usize;
            }
            std::hint::black_box(u);
        });
    } else {
        // No filename
        let filter = VFilter::<usize, Box<[W]>, S, E>::load_full_checked(&args.filter)?;

        bench(args.n, args.repeats, || {
            let mut u = 0usize;
            let mut key: usize = 0;
            for _ in 0..args.n {
                key = key.wrapping_add(INCR);
                u ^= filter.contains(key) as usize;
            }
            std::hint::black_box(u);
        });
    }
    Ok(())
}

fn main_with_types_bit_field_vec<
    W: Word + BinSafe + TypeHash + AlignHash,
    S: Sig + Send + Sync,
    E: ShardEdge<S, 3>,
>(
    args: Args,
) -> Result<()>
where
    str: ToSig<S>,
    usize: ToSig<S>,
    u64: num_primitive::PrimitiveNumberAs<W>,
    VFilter<usize, BitFieldVec<Box<[W]>>, S, E>: Deserialize + Checkable,
    VFilter<str, BitFieldVec<Box<[W]>>, S, E>: Deserialize + Checkable,
    VFilter<usize, BitFieldVecU<Box<[W]>>, S, E>: Deserialize + Checkable,
    VFilter<str, BitFieldVecU<Box<[W]>>, S, E>: Deserialize + Checkable,
{
    if let Some(ref filename) = args.filename {
        let (packed, packed_offsets) = {
            let queries = reservoir_sample(filename, args.n, 42, args.decompress)?;
            pack_strings(&queries, args.n)
        };

        if args.unaligned {
            let filter =
                VFilter::<str, BitFieldVecU<Box<[W]>>, S, E>::load_full_checked(&args.filter)?;
            bench(args.n, args.repeats, || {
                let mut u = 0usize;
                for i in 0..args.n {
                    let s = packed_offsets[i];
                    let e = packed_offsets[i + 1];
                    let q = unsafe { std::str::from_utf8_unchecked(&packed[s..e]) };
                    u ^= filter.contains(q) as usize;
                }
                std::hint::black_box(u);
            });
        } else {
            let filter =
                VFilter::<str, BitFieldVec<Box<[W]>>, S, E>::load_full_checked(&args.filter)?;
            bench(args.n, args.repeats, || {
                let mut u = 0usize;
                for i in 0..args.n {
                    let s = packed_offsets[i];
                    let e = packed_offsets[i + 1];
                    let q = unsafe { std::str::from_utf8_unchecked(&packed[s..e]) };
                    u ^= filter.contains(q) as usize;
                }
                std::hint::black_box(u);
            });
        }
    } else {
        if args.unaligned {
            let filter =
                VFilter::<usize, BitFieldVecU<Box<[W]>>, S, E>::load_full_checked(&args.filter)?;
            bench(args.n, args.repeats, || {
                let mut u = 0usize;
                let mut key: usize = 0;
                for _ in 0..args.n {
                    key = key.wrapping_add(INCR);
                    u ^= filter.contains(key) as usize;
                }
                std::hint::black_box(u);
            });
        } else {
            let filter =
                VFilter::<usize, BitFieldVec<Box<[W]>>, S, E>::load_full_checked(&args.filter)?;
            bench(args.n, args.repeats, || {
                let mut u = 0usize;
                let mut key: usize = 0;
                for _ in 0..args.n {
                    key = key.wrapping_add(INCR);
                    u ^= filter.contains(key) as usize;
                }
                std::hint::black_box(u);
            });
        }
    }
    Ok(())
}
