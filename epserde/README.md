# Elias–Fano representation benchmark

`rkyv_overhead.pdf`: the query cost of a zero-copy rkyv archive relative to an
ε-serde image of the same Elias–Fano structure.

Three independent steps. Each reads its input and writes its output; nothing
is shared but the files between them.

## 1. Measure

From the repository root, on a Linux machine that is doing nothing else:

```sh
epserde/measure.py runs/blew
```

A timing depends on where the linker places each function and on where the
kernel places the stack and the memory of each process: one build launched
once fixes all of them at an arbitrary value, and a difference of several
percent between two representations can appear or disappear with it (on an
EPYC 9R45, single builds give for `get` at 2²⁰ an rkyv overhead between 0%
and 15%). So
the script builds the benchmark ten times, each time with the functions laid
out in a different pseudorandom order, and launches each build twice, pinned
to a core, in an empty environment; every number of the figure is the median
of the twenty launches.

It writes `runs/blew`: the executables, the criterion tree with one baseline
`s<seed>-<launch>` per launch, the logs, and `run.log` with machine,
toolchain, commit and progress. It takes hours (twenty launches of a quarter
of an hour each); `--configs 1M/8` measures one configuration instead, in
minutes, and `--help` lists the other options. An interrupted run is resumed
by the same command.

## 2. Extract

```sh
epserde/extract_samples.py runs/blew/criterion -o epserde/blew.json
```

Pulls every raw timing of every launch out of the criterion tree into one
file. The tree is not checked in; the file is.

## 3. Draw

```sh
epserde/plot_rkyv_overhead.py epserde/blew.json -o epserde/rkyv_overhead
```

Writes `rkyv_overhead.pdf` and `.png`. Run it as often as you like — it only
reads.

`--help` lists the options: `--width`, `--height`, `--bar-width`,
`--font-size`, `--color`, `--op`, and `--subject`/`--baseline-arm` to compare a
different pair of representations.

Given several files, it draws one panel for each, side by side on a common
scale, with `--title` naming each panel; the figure is then as wide as the
text unless `--width` says otherwise.

Drawing needs STIX Two Text, the paper's text face, either installed or from
TeX Live (package `stix2-otf`), where the script finds it with `kpsewhich`.
Only the machine that draws needs it, not the one that measures. If it is
missing the script says so rather than silently substituting a face.

### Other hardware

The same three steps, with different names so nothing is overwritten:

```sh
epserde/measure.py runs/epyc
epserde/extract_samples.py runs/epyc/criterion -o epserde/epyc.json
epserde/plot_rkyv_overhead.py epserde/epyc.json -o epserde/epyc_overhead
```

## Including it in the paper

The figure targets `epserde.tex`, which is set in Wiley's `USG` class: STIX
Two at 8 pt, in a 9 pt document with a 178 mm (7.0 in) text block. Include it
at natural size, with `\includegraphics{rkyv_ef}`: scaling changes the type
size and breaks the match.

A figure drawn from one file is 3.4 × 1.8 in, half of the text width less a
0.2 in gap; one drawn from several files is as wide as the text. `--width`
overrides both. Operation names are set in Inconsolata, the document's
typewriter face, if it is installed, and in the text face otherwise.

`pdffonts` warns "Mismatch between font type and embedded font file". That is
poppler being fussy about matplotlib's OpenType/CFF wrapper; ghostscript
validates it and both render correctly. Leave it unless a checker objects.

---

## The stored runs — December 2026

`blew.json`, `epyc.json` and `nexus.json` are the three runs the figure of the
paper is drawn from, one panel each. All were made by `measure.py` with its
defaults (ten builds, two launches each, pinned to core 2) from the same
sources, lock file and compiler:

| | `blew.json` | `epyc.json` | `nexus.json` |
|---|---|---|---|
| Processor | Intel Core i7-12700KF | AMD EPYC 9R45 (EC2 `m8a.metal-24xl`) | Intel Xeon E-2388G |
| System | Fedora 43, Linux 6.19.14 | Amazon Linux 2023, Linux 6.18.62 | Fedora 45, Linux 7.3.3 |
| Compiler | rustc 1.100.1 | rustc 1.100.1 | rustc 1.100.1 |
| Started (UTC) | 2026-12-04 21:10 | 2026-12-03 23:37 | 2026-12-05 13:48 |
| Finished (UTC) | 2026-12-05 03:03 | 2026-12-04 03:57 | 2026-12-05 19:52 |
| Launches | 20 of 20, 17 minutes each | 20 of 20, 13 minutes each | 20 of 20, 18 minutes each |

The governor was `performance` on all three; the two Intel machines ran with
turbo off, at 3.6 GHz and 3.2 GHz, the EPYC at 4.5 GHz. The Xeon is a shared
machine: the processor time used outside the benchmark's core was recorded
throughout, and no launch overlapped another job for more than two minutes.

Each file holds 96 benchmarks (two sizes × four widths × four operations ×
three representations: the in-memory structure, the ε-serde image and the
rkyv archive), each with 20 launches of 100 timings.

### Results

Overhead of the rkyv archive over the ε-serde image, in percent: mean over
the four widths [minimum, maximum].

| | get | succ | pred | rank |
|---|---|---|---|---|
| Core i7, 2²⁰ | 4.6 [4.4, 4.7] | 13.0 [12.1, 13.9] | 10.8 [10.5, 11.3] | 12.1 [11.8, 12.4] |
| Core i7, 2³⁰ | 21.1 [21.0, 21.4] | 22.5 [21.8, 23.5] | 13.7 [10.2, 19.8] | 12.8 [11.7, 14.2] |
| EPYC, 2²⁰ | 8.8 [8.5, 9.5] | 12.2 [11.7, 13.1] | 10.9 [10.3, 11.9] | 11.7 [11.6, 11.9] |
| EPYC, 2³⁰ | 14.7 [14.5, 14.9] | 7.9 [7.4, 8.6] | 4.2 [3.3, 4.9] | 11.8 [11.6, 12.2] |
| Xeon, 2²⁰ | 8.1 [7.8, 8.2] | 8.4 [7.8, 9.7] | 7.7 [7.2, 8.5] | 7.5 [7.1, 8.0] |
| Xeon, 2³⁰ | 6.4 [5.0, 7.6] | 6.2 [5.7, 6.9] | 3.7 [3.5, 3.9] | 6.7 [6.2, 7.4] |

The ε-serde image against the in-memory structure it was written from,
averaged over operations and widths: +0.2% at 2²⁰ and +0.9% at 2³⁰ on the
Core i7, −0.3% and −0.2% on the EPYC, −0.4% and +0.7% on the Xeon.

What a single launch would have given: on the EPYC, for `get` at 2²⁰ with
l = 8, an rkyv overhead between 0.0% and 14.6% depending on the build (the
median is 7.9%, and the two launches of a build agree within a point); on the
Core i7, between 2.7% and 6.5%; on the Xeon, between 6.7% and 10.5%.

The figure is drawn with

```sh
epserde/plot_rkyv_overhead.py epserde/blew.json epserde/epyc.json epserde/nexus.json \
    --title "Intel Core i7-12700KF" --title "AMD EPYC 9R45" \
    --title "Intel Xeon E-2388G" -o rkyv_ef
```
