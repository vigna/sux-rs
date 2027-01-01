/*
 * SPDX-FileCopyrightText: 2026 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

//! The choice of the size and of the number of segments of peelable fuse
//! 3-hypergraphs.
//!
//! In a fuse graph there are 𝓁 + 2 segments of size *s*, where *s* is a power
//! of two, and the first vertex of an edge lies in one of the first 𝓁
//! segments. An attempt to peel a graph with *m* edges fails for two reasons:
//!
//! - there are small sets of edges that cannot be peeled; almost always, they
//!   are pairs of identical edges, which become more likely as segments get
//!   smaller;
//!
//! - the load of the segments fluctuates so much that peeling gets stuck. The
//!   relevant quantity is the density *x* = 𝓁*s* / *m* of the first 𝓁 segments,
//!   which must be larger than the peelability threshold *c*₃ by a quantity
//!   proportional to 1 / √*s* (see [`threshold`]).
//!
//! Given a bound on the probability of a failure, for each segment size we can
//! thus compute the minimum number of segments. The choice of the segment size
//! depends on the number of graphs:
//!
//! - a single graph uses the smallest suitable segments, as they make
//!   construction faster by increasing locality;
//!
//! - if there are several graphs, that is, if we are sharding, we use the
//!   largest suitable segments, as they reduce the probability of duplicate
//!   edges, which limits the number of shards.
//!
//! In both cases, segments are suitable if there are at most
//! [`TARGET_VERTICES_PER_EDGE`] vertices per edge; if this is impossible, as it
//! happens on small graphs, we minimize the number of vertices. When sharding,
//! we use as many graphs as possible, provided that there are at most
//! [`MAX_VERTICES_PER_EDGE`] vertices per edge, or
//! [`MAX_VERTICES_PER_EDGE_FEW_SHARDS`] if there are at most [`FEW_SHARDS`]
//! graphs.

use core::{f64::consts::LN_2, ops::RangeInclusive};

/// The number of vertices per edge we aim at.
const TARGET_VERTICES_PER_EDGE: f64 = 1.105;

/// The maximum number of vertices per edge when using more than [`FEW_SHARDS`]
/// shards.
///
/// As segments are large, the number of vertices of a graph increases in large
/// steps, so with a value too close to [`TARGET_VERTICES_PER_EDGE`] at some
/// sizes we would have to halve the number of shards. Larger values increase
/// the number of shards, but also the average space.
const MAX_VERTICES_PER_EDGE: f64 = 1.1125;

/// The maximum number of vertices per edge when using at most [`FEW_SHARDS`]
/// shards.
///
/// When there are fewer shards than cores, doubling the number of shards almost
/// halves the construction time, so it is worth some additional space.
pub(super) const MAX_VERTICES_PER_EDGE_FEW_SHARDS: f64 = 1.12;

/// The maximum number of shards for which we use
/// [`MAX_VERTICES_PER_EDGE_FEW_SHARDS`].
const FEW_SHARDS: usize = 32;

/// The peelability threshold of fuse 3-hypergraphs, as a density, when there
/// are many large segments; it is the inverse of the threshold of random
/// 3-XORSAT.
pub(super) const C3: f64 = 1.0894014266896146;

/// The minimum number of segments 𝓁 for which we use [`long_threshold`].
const MIN_LONG_L: u32 = 32;

/// The maximum number of segments 𝓁 for which we use [`short_threshold`].
const MAX_SHORT_L: u32 = 16;

/// The number *z* such that a standard normal random variable is larger than
/// *z* with probability `p`, for 0 < `p` ≤ 1/2.
///
/// This is Winitzki's approximation; it is more than sufficient for our
/// purposes, as thresholds depend weakly on *z*.
fn normal_isf(p: f64) -> f64 {
    const A: f64 = 0.147;
    if p >= 0.5 {
        return 0.0;
    }
    // Computing 4p(1 − p) rather than 1 − (1 − 2p)² avoids cancellation
    let t = (4.0 * p * (1.0 - p)).ln();
    let b = 2.0 / (core::f64::consts::PI * A) + t / 2.0;
    (2.0 * ((b * b - t / A).sqrt() - b)).sqrt()
}

/// Returns the density 𝓁*s* / *m* at which a fuse graph with *m* edges is not
/// peelable with probability Φ(−`z`), where Φ is the standard normal
/// distribution function, for 𝓁 = `l` ≥ [`MIN_LONG_L`].
///
/// Let κ = `clump` be the average number of edges contributed by the key of a
/// random edge. For κ = 1, that is, when edges are independent, the density is
/// *c*₃ + *B* / √*s*, where *B* = *b* + *z* / (4.2 + *b*²/2) + *z*²/64 and
/// *b* = 0.916 √ln((𝓁 − 10) / 8.2). In general, 1 / √*s* is replaced by *q* =
/// √(κ/*s*), and *B* is corrected by a quantity that vanishes for κ = 1.
///
/// The constants have been fitted on numerical inversions of a model of
/// peeling on fuse graphs with a finite number of segments of finite size, and
/// on simulations when κ > 1.
fn long_threshold(l: f64, s: f64, clump: f64, z: f64) -> f64 {
    let b = 0.916 * ((l - 10.0) / 8.2).ln().sqrt();
    let big_b = b + z / (4.2 + b * b / 2.0) + z * z / 64.0;
    let q = (clump / s).sqrt();
    let a = q * b;
    let corr = (q * (b + z)).powi(2) + a * (4.0 * a / 3.0 - 1.0) - 0.32 * big_b;
    C3 + q * (big_b + (1.0 - 1.0 / clump.sqrt()) * corr)
}

/// Returns the same density as [`long_threshold`], but for 𝓁 = `l` ≤
/// [`MAX_SHORT_L`].
///
/// The two last segments, which are lightly loaded, make short graphs easier to
/// peel. The first term is thus the threshold for 𝓁 segments when *s* → ∞,
/// which has been computed by density evolution. When edges are correlated,
/// segments behave approximately as segments of size *s*/κ of independent
/// edges.
fn short_threshold(l: u32, s: f64, clump: f64, z: f64) -> f64 {
    const LIMIT: [f64; 12] = [
        0.407264, 0.635742, 0.783018, 0.878228, 0.942274, 0.986616, 1.017969, 1.040377, 1.056389,
        1.067701, 1.075523, 1.080772,
    ];
    debug_assert!((1..=MAX_SHORT_L).contains(&l));
    let s = (s / clump).max(1.0);
    let d = l as f64 - 12.0;
    let limit = if l <= 12 {
        LIMIT[l as usize - 1]
    } else {
        C3 - 0.00864 * (-0.505 * d).exp()
    };
    let (shift, width) = match l {
        1 => (0.23, 0.144),
        2 => (0.36 + 0.25 * (0.27 * d).exp(), 0.212),
        3 => (0.36 + 0.25 * (0.27 * d).exp(), 0.25),
        _ => (0.36 + 0.25 * (0.27 * d).exp(), 0.275 + 0.008 * d.max(0.0)),
    };
    limit + shift / s.powf(2.0 / 3.0) + width * z / s.sqrt()
}

/// Returns the density 𝓁*s* / *m* at which a fuse graph with *m* edges is not
/// peelable with probability Φ(−`z`), where Φ is the standard normal
/// distribution function.
///
/// We use [`short_threshold`] and [`long_threshold`]; in between, we
/// interpolate linearly in 1/𝓁, as the effect of the last two segments is
/// proportional to 1/𝓁.
///
/// The number of segments `l` must be an integer if it is at most
/// [`MAX_SHORT_L`].
fn threshold(l: f64, s: f64, clump: f64, z: f64) -> f64 {
    if l >= MIN_LONG_L as f64 {
        return long_threshold(l, s, clump, z);
    }
    if l <= MAX_SHORT_L as f64 {
        debug_assert_eq!(l, l.floor());
        return short_threshold(l as u32, s, clump, z);
    }
    let (short, long) = (1.0 / MAX_SHORT_L as f64, 1.0 / MIN_LONG_L as f64);
    let w = (short - 1.0 / l) / (short - long);
    (1.0 - w) * short_threshold(MAX_SHORT_L, s, clump, z)
        + w * long_threshold(MIN_LONG_L as f64, s, clump, z)
}

/// Returns the probability that two distinct signatures generate the same edge
/// in a fuse graph with 𝓁 = `l` first segments of size *s* =
/// 2<sup>`log2_seg_size`</sup>.
///
/// A fuse graph has 𝓁*s*³ distinct edges. If `sig_bits` is `Some(t)`, edges are
/// a deterministic image of *t*-bit signatures in which every edge has *q* or
/// *q* + 1 preimages, where *q* = ⌊2ᵗ/𝓁*s*³⌋, so the probability is exactly
/// *q*(2ᵗ⁺¹ − (*q* + 1)𝓁*s*³)/(2ᵗ(2ᵗ − 1)): this is the minimum over all maps
/// to 𝓁*s*³ edges. In particular, when 𝓁*s*³ ≥ 2ᵗ the map is injective and the
/// probability is zero. If `sig_bits` is [`None`], we use the uniform estimate
/// 1/𝓁*s*³.
///
/// From “[ε–Cost Sharding: Scaling Hypergraph–Based Data Structures to
/// Trillions of Keys]”.
///
/// [ε–Cost Sharding: Scaling Hypergraph–Based Data Structures to Trillions of Keys]: https://arxiv.org/abs/2503.18397
fn dup_edge_prob(l: f64, log2_seg_size: u32, sig_bits: Option<u32>) -> f64 {
    let num_edges = l * (3.0 * log2_seg_size as f64).exp2();
    match sig_bits {
        Some(t) => {
            // The number of ordered pairs of distinct colliding signatures is
            // q(2N − (q + 1)𝓁s³), where N = 2ᵗ
            let num_sigs = (t as f64).exp2();
            let q = (num_sigs / num_edges).floor();
            if q == 0.0 {
                return 0.0;
            }
            q * (2.0 * num_sigs - (q + 1.0) * num_edges) / (num_sigs * (num_sigs - 1.0))
        }
        None => 1.0 / num_edges,
    }
}

/// The size and the number of the segments of a fuse graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FuseParams {
    /// The log₂ of the segment size.
    pub(super) log2_seg_size: u32,
    /// The number 𝓁 of segments in which the first vertex of an edge can lie;
    /// there are two more segments.
    pub(super) l: u32,
}

impl FuseParams {
    /// Returns the number of vertices.
    pub(super) fn num_vertices(&self) -> u128 {
        (self.l as u128 + 2) << self.log2_seg_size
    }
}

/// A set of random fuse graphs, one per shard, all with the same parameters,
/// which must be all peelable.
#[derive(Debug, Clone, Copy)]
pub(super) struct FuseGraphs {
    /// The overall number of edges.
    pub(super) total_edges: usize,
    /// The number of graphs.
    pub(super) num_shards: usize,
    /// The maximum number of edges of a graph.
    pub(super) max_edges: usize,
    /// The maximum number of keys of a graph; it is different from
    /// [`max_edges`](Self::max_edges) only if keys contribute several edges.
    pub(super) max_keys: usize,
    /// The average number of edges contributed by the key of a random edge.
    pub(super) clump: f64,
    /// The number of bits of the signatures from which edges are generated, if
    /// the map is as balanced as possible (see [`dup_edge_prob`]).
    pub(super) sig_bits: Option<u32>,
    /// The maximum number of vertices of a graph.
    pub(super) max_vertices: u128,
}

impl FuseGraphs {
    /// Creates a set of graphs in which each key contributes an edge.
    pub(super) fn new(
        total_edges: usize,
        num_shards: usize,
        max_edges: usize,
        sig_bits: Option<u32>,
        max_vertices: u128,
    ) -> Self {
        Self {
            total_edges,
            num_shards,
            max_edges,
            max_keys: max_edges,
            clump: 1.0,
            sig_bits,
            max_vertices,
        }
    }

    /// Returns the logarithm of the inverse of the probability with which each
    /// graph must be peelable, given that some graph is not peelable with
    /// probability at most `retry_prob`.
    ///
    /// Values larger than 1/2 are treated as 1/2: retries would cost more than
    /// what is gained by a smaller or faster graph.
    fn risk(&self, retry_prob: f64) -> f64 {
        -(-retry_prob.min(0.5)).ln_1p() / self.num_shards as f64
    }

    /// Returns whether a graph is not peelable with probability at most
    /// 1 − *e*<sup>−`risk`</sup>.
    ///
    /// The number of segments 𝓁 = `l` is a real number because of
    /// [`are_feasible`](Self::are_feasible), but see [`threshold`].
    fn is_peelable(&self, l: f64, log2_seg_size: u32, risk: f64) -> bool {
        // The thresholds have not been tested beyond this value of κ/s
        const MAX_CLUMP_PER_VERTEX: f64 = 0.46;
        let s = (log2_seg_size as f64).exp2();
        if self.clump > 1.0 && self.clump / s > MAX_CLUMP_PER_VERTEX {
            return false;
        }
        let m = self.max_edges.max(1) as f64;
        // Keys that do not contribute any edge are irrelevant
        let k = self.max_keys.clamp(1, self.max_edges.max(1)) as f64;
        let x = l * s / m;
        // Two keys contributing i and j edges have i + j − 1 possible relative
        // positions in which some of their edges are identical; if each key
        // contributes an edge we are just counting the pairs of keys
        let dups = (k - 1.0) * (m - k / 2.0) * dup_edge_prob(l, log2_seg_size, self.sig_bits);
        // The expected number of sets of four distinct edges in which each
        // vertex appears twice
        let quads = 3.5 * l / (s * s * x.powi(4));
        let risk = risk - dups - quads;
        risk > 0.0 && x >= threshold(l, s, self.clump, normal_isf(-(-risk).exp_m1()))
    }

    /// Returns the parameters with the given segment size and the minimum
    /// number of segments satisfying [`is_peelable`](Self::is_peelable), if
    /// they exist.
    fn min_params(&self, log2_seg_size: u32, risk: f64) -> Option<FuseParams> {
        // Below this value we do not assume that is_peelable is monotone
        const MIN_MONOTONE_L: u128 = 48;
        let max_l = (self.max_vertices >> log2_seg_size)
            .saturating_sub(2)
            .min(u32::MAX as u128);
        // There must be at least as many vertices as edges
        let min_l = (self.max_edges as u128)
            .div_ceil(1 << log2_seg_size)
            .saturating_sub(2)
            .max(1);
        let is_peelable = |&l: &u128| self.is_peelable(l as f64, log2_seg_size, risk);

        let l = match (min_l..=max_l.min(MIN_MONOTONE_L - 1)).find(is_peelable) {
            Some(l) => l,
            None => {
                let (mut start, mut end) = (min_l.max(MIN_MONOTONE_L), max_l);
                if start > end || !is_peelable(&end) {
                    return None;
                }
                while start < end {
                    let middle = start + (end - start) / 2;
                    if is_peelable(&middle) {
                        end = middle;
                    } else {
                        start = middle + 1;
                    }
                }
                start
            }
        };
        Some(FuseParams {
            log2_seg_size,
            l: l as u32,
        })
    }

    /// Returns the log₂ of all possible segment sizes, in increasing order.
    fn all_log2_seg_sizes(&self) -> RangeInclusive<u32> {
        // Offsets inside segments are generated from at most 32 bits
        1..=(self.max_edges.max(1).ilog2() + 2).min(32)
    }

    /// Returns the parameters with the minimum number of segments for each
    /// possible segment size, in increasing order of segment size.
    fn all_params(&self, risk: f64) -> impl DoubleEndedIterator<Item = FuseParams> + '_ {
        self.all_log2_seg_sizes()
            .filter_map(move |k| self.min_params(k, risk))
    }

    /// Returns the number of vertices of a graph given the number of vertices
    /// per edge.
    fn num_vertices(&self, vertices_per_edge: f64) -> u128 {
        (vertices_per_edge * self.total_edges as f64 / self.num_shards as f64) as u128
    }

    /// Returns the maximum number of vertices per edge when sharding.
    fn max_vertices_per_edge(&self) -> f64 {
        if self.num_shards <= FEW_SHARDS {
            MAX_VERTICES_PER_EDGE_FEW_SHARDS
        } else {
            MAX_VERTICES_PER_EDGE
        }
    }

    /// Returns the best parameters among those returned by
    /// [`all_params`](Self::all_params), if any.
    ///
    /// These are the parameters with the smallest segments, if there is a
    /// single graph, or with the largest segments, if there are several graphs,
    /// among those with at most [`TARGET_VERTICES_PER_EDGE`] vertices per edge,
    /// or with the least number of vertices, if there are none.
    fn best_params(&self, risk: f64) -> Option<FuseParams> {
        let least = self.all_params(risk).map(|p| p.num_vertices()).min()?;
        let bound = least.max(self.num_vertices(TARGET_VERTICES_PER_EDGE));
        let mut suitable = self.all_params(risk).filter(|p| p.num_vertices() <= bound);
        if self.num_shards == 1 {
            suitable.next()
        } else {
            suitable.next_back()
        }
    }

    /// Returns whether the graphs can have at most
    /// [`max_vertices_per_edge`](Self::max_vertices_per_edge) vertices per edge,
    /// and be all peelable with probability at least 1 − `retry_prob`.
    ///
    /// The number of segments is an integer, so the minimum number of vertices
    /// per edge has a sawtooth behavior as the number of edges grows. If we
    /// compared it with the bound, the answer would keep changing, and so would
    /// the number of shards. Thus, we ask for room for an additional segment
    /// beyond the minimum number of segments before rounding. Since a larger
    /// number of segments makes peeling easier, we just have to check the
    /// largest number of segments leaving that room.
    pub(super) fn are_feasible(&self, retry_prob: f64) -> bool {
        let risk = self.risk(retry_prob);
        let max_vertices = self
            .num_vertices(self.max_vertices_per_edge())
            .min(self.max_vertices) as f64;
        self.all_log2_seg_sizes().any(|log2_seg_size| {
            // One segment for rounding, and the two last segments; if there are
            // just a few segments, they take too much space
            let l = max_vertices / (log2_seg_size as f64).exp2() - 3.0;
            l >= MIN_LONG_L as f64 && self.is_peelable(l, log2_seg_size, risk)
        })
    }

    /// Returns parameters for which the graphs are not all peelable with
    /// probability at most `retry_prob`, or, if there are none, with the
    /// smallest probability possible, up to a factor of two.
    ///
    /// See the [module documentation](self) for the criteria.
    ///
    /// Returns [`None`] if the graphs would need too many vertices.
    pub(super) fn params(&self, retry_prob: f64) -> Option<FuseParams> {
        let min_risk = self.risk(retry_prob);

        // When sharding, the bound on space has priority over retry_prob: the
        // largest shard might be larger than expected. If edges are correlated,
        // however, the bound might be too small.
        if self.num_shards > 1 && self.clump == 1.0 {
            let max_risk = LN_2 / self.num_shards as f64;
            let bound = self.num_vertices(self.max_vertices_per_edge());
            let mut risk = min_risk;
            loop {
                let params = self.best_params(risk).filter(|p| p.num_vertices() <= bound);
                if params.is_some() {
                    return params;
                }
                if risk >= max_risk {
                    break;
                }
                risk = (2.0 * risk).min(max_risk);
            }
        }

        // After this value the probability of a success is negligible
        const MAX_RISK: f64 = 1E3;
        let mut risk = min_risk;
        while risk <= MAX_RISK {
            if let Some(params) = self.best_params(risk) {
                return Some(params);
            }
            risk *= 2.0;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX_VERTICES: u128 = 1 << 32;

    fn seg_size(log2_seg_size: u32) -> f64 {
        (log2_seg_size as f64).exp2()
    }

    #[test]
    fn test_normal_isf() {
        for (p, z) in [
            (0.5, 0.0),
            (0.3, 0.5244005),
            (0.05, 1.6448536),
            (0.01, 2.3263479),
            (1E-3, 3.0902323),
            (1E-6, 4.7534243),
            (1E-10, 6.3613409),
        ] {
            let approx = normal_isf(p);
            assert!((approx - z).abs() < 0.01, "p = {p}: {approx}");
        }
        assert_eq!(normal_isf(0.9), 0.0);
    }

    #[test]
    fn test_threshold() {
        // Values computed by an independent implementation
        for (l, log2_seg_size, clump, z, expected) in [
            (1, 6, 1.0, 0.0, 0.421639000000),
            (3, 8, 1.0, 1.6448536, 0.818193865920),
            (8, 10, 1.0, 2.3263479, 1.064748251217),
            (16, 12, 1.0, 0.0, 1.092537197095),
            (24, 10, 1.0, 1.6448536, 1.125141638697),
            (32, 9, 1.0, 1.6448536, 1.147240441230),
            (281, 17, 1.0, 2.9, 1.095909795267),
            (5000, 18, 1.0, 0.5, 1.094080718077),
            (100, 12, 50.0, 1.6448536, 1.230823416865),
            (40, 8, 20.0, 0.0, 1.288321269567),
        ] {
            let x = threshold(l as f64, seg_size(log2_seg_size), clump, z);
            assert!(
                (x - expected).abs() < 1E-9,
                "l = {l}, log2_seg_size = {log2_seg_size}, clump = {clump}, z = {z}: {x}"
            );
        }
    }

    #[test]
    fn test_threshold_is_continuous() {
        // The three laws agree where they meet, and correlated edges become
        // independent edges when κ → 1
        for log2_seg_size in 6..20 {
            let s = seg_size(log2_seg_size);
            for z in [0.0, 1.0, 3.0] {
                for l in [MAX_SHORT_L as f64, MIN_LONG_L as f64] {
                    let x = threshold(l, s, 1.0, z);
                    let next = threshold(l + 1.0, s, 1.0, z);
                    let prev = threshold(l - 1.0, s, 1.0, z);
                    assert!((x - next).abs() < 0.02 && (x - prev).abs() < 0.02);
                }
                for l in [4.0, 16.0, 24.0, 32.0, 1000.0] {
                    let x = threshold(l, s, 1.0, z);
                    assert!((threshold(l, s, 1.0 + 1E-9, z) - x).abs() < 1E-6);
                    // A smaller probability of a failure needs a sparser graph
                    assert!(threshold(l, s, 1.0, z + 0.1) > x);
                }
            }
        }
    }

    #[test]
    fn test_dup_edge_prob() {
        // We compare with the exact count of the colliding pairs of a map that
        // is as balanced as possible: 2⁸ signatures, 𝓁s³ edges
        for log2_seg_size in 0..4 {
            for l in 1..300_u128 {
                let num_edges = (l << (3 * log2_seg_size)) as usize;
                let colliding: u64 = (0..num_edges)
                    .map(|e| (256 / num_edges + (e < 256 % num_edges) as usize) as u64)
                    .map(|c| c * c.saturating_sub(1))
                    .sum();
                let expected = colliding as f64 / (256.0 * 255.0);
                let p = dup_edge_prob(l as f64, log2_seg_size, Some(8));
                assert!(
                    (p - expected).abs() < 1E-12,
                    "l = {l}, log2_seg_size = {log2_seg_size}: {p}, {expected}"
                );
            }
        }
        // In the injective regime there are no duplicates, unless edges are
        // generated from full signatures
        assert_eq!(dup_edge_prob(256.0, 19, Some(64)), 0.0);
        assert_eq!(dup_edge_prob(256.0, 19, None), (-65_f64).exp2());
        assert_eq!(dup_edge_prob(1.0, 64, Some(64)), 0.0);
        assert!(dup_edge_prob(u32::MAX as f64, 32, None) > 0.0);
    }

    #[test]
    fn test_is_peelable_is_monotone() {
        // min_params finds the minimum number of segments by binary search
        for (max_edges, clump) in [
            (100_000, 1.0),
            (10_000_000, 1.0),
            (1_000_000_000, 1.0),
            (1_000_000, 3.0),
            (30_000_000, 50.0),
        ] {
            for sig_bits in [Some(64), None] {
                let graphs = FuseGraphs {
                    max_keys: (max_edges as f64 / clump) as usize,
                    clump,
                    ..FuseGraphs::new(max_edges, 1, max_edges, sig_bits, MAX_VERTICES)
                };
                for log2_seg_size in 4..24 {
                    for retry_prob in [1E-6, 0.05, 0.5] {
                        let risk = graphs.risk(retry_prob);
                        let max_l = 3 * (max_edges as u128 >> log2_seg_size) + 100;
                        let mut prev = false;
                        for l in (48..max_l).step_by((max_l / 1000 + 1) as usize) {
                            let peelable = graphs.is_peelable(l as f64, log2_seg_size, risk);
                            assert!(peelable || !prev, "{graphs:?}, 2^{log2_seg_size}, l = {l}");
                            prev = peelable;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_params_single_graph() {
        let mut n = 0_usize;
        while n < 3_700_000_000 {
            for retry_prob in [1E-3, 0.01, 0.05, 0.3] {
                let graphs = FuseGraphs::new(n, 1, n, Some(64), MAX_VERTICES);
                let params = graphs.params(retry_prob).unwrap();
                let risk = graphs.risk(retry_prob);
                assert!(params.num_vertices() <= MAX_VERTICES);
                assert!(params.num_vertices() >= n as u128);
                // Except on tiny graphs, the bound can be satisfied
                if n >= 50 {
                    assert!(
                        graphs.is_peelable(params.l as f64, params.log2_seg_size, risk),
                        "n = {n}, retry_prob = {retry_prob}, {params:?}"
                    );
                    // The parameters are those with the smallest segments
                    // among those not wasting space
                    let least = graphs
                        .all_params(risk)
                        .map(|p| p.num_vertices())
                        .min()
                        .unwrap();
                    let bound = least.max(graphs.num_vertices(TARGET_VERTICES_PER_EDGE));
                    assert!(params.num_vertices() <= bound);
                    assert!(
                        graphs
                            .all_params(risk)
                            .filter(|p| p.log2_seg_size < params.log2_seg_size)
                            .all(|p| p.num_vertices() > bound)
                    );
                }
            }
            n = n * 9 / 8 + 1;
        }
    }

    #[test]
    fn test_params_many_graphs() {
        // The bound on space has priority over the retry probability
        let (mut num_fits, mut num_relaxed) = (0, 0);
        for (max_edges, num_shards) in (10_000_000..100_000_000)
            .step_by(1_000_000)
            .flat_map(|max_edges| [2, 16, 128].map(|num_shards| (max_edges, num_shards)))
        {
            for retry_prob in [0.01, 0.05, 0.3] {
                let graphs = FuseGraphs::new(
                    max_edges * num_shards,
                    num_shards,
                    max_edges,
                    Some(64),
                    MAX_VERTICES,
                );
                let params = graphs.params(retry_prob).unwrap();
                // ... if it can be satisfied at all
                let bound = graphs.num_vertices(graphs.max_vertices_per_edge());
                let fits = params.num_vertices() <= bound;
                assert_eq!(
                    fits,
                    graphs
                        .all_params(graphs.risk(0.5))
                        .any(|p| p.num_vertices() <= bound),
                    "num_shards = {num_shards}, retry_prob = {retry_prob}, {params:?}"
                );
                let risk = graphs.risk(retry_prob);
                let is_peelable = graphs.is_peelable(params.l as f64, params.log2_seg_size, risk);
                if graphs.are_feasible(retry_prob) {
                    assert!(fits && is_peelable);
                } else {
                    // There is no room for an additional segment
                    assert!(
                        graphs
                            .all_params(risk)
                            .all(|p| p.num_vertices() + (1 << p.log2_seg_size) > bound)
                    );
                }
                num_fits += fits as usize;
                num_relaxed += (fits && !is_peelable) as usize;
            }
        }
        // We tested all cases
        assert_ne!(num_fits, 0);
        assert_ne!(num_relaxed, 0);
        assert!(!FuseGraphs::new(40_000_000, 16, 2_500_000, None, MAX_VERTICES).are_feasible(0.5));
    }

    #[test]
    fn test_params_too_many_vertices() {
        let graphs = FuseGraphs::new(1000, 1, 1000, Some(64), 1000);
        assert_eq!(graphs.params(0.05), None);
        let graphs = FuseGraphs::new(1000, 1, 1000, Some(64), 2000);
        assert!(graphs.params(0.05).unwrap().num_vertices() <= 2000);
    }

    #[test]
    fn test_params_correlated() {
        // The more the edges are correlated, the sparser the graph
        for max_edges in [1000, 100_000, 10_000_000, 1_000_000_000] {
            let mut prev = 0;
            for clump in [1.0, 1.5, 3.0, 10.0, 50.0] {
                let graphs = FuseGraphs {
                    max_keys: (max_edges as f64 / clump) as usize,
                    clump,
                    ..FuseGraphs::new(max_edges, 1, max_edges, None, MAX_VERTICES)
                };
                let risk = graphs.risk(0.05);
                let least = graphs
                    .all_params(risk)
                    .map(|p| p.num_vertices())
                    .min()
                    .unwrap();
                assert!(least >= prev, "max_edges = {max_edges}, clump = {clump}");
                prev = least;
                let params = graphs.params(0.05).unwrap();
                let target = graphs.num_vertices(TARGET_VERTICES_PER_EDGE);
                assert!(params.num_vertices() <= least.max(target));
            }
        }
    }
}
