# Data Preparation

This guide covers preparing training data for leech models: extracting
features from nanopore reads, handling multi-sample experiments, and validating
your data.

## Input requirements

You need two files per sample:

- **POD5 file** -- raw nanopore signal from ONT sequencing
- **BAM file** -- basecalls with move table tags (`mv`, `ns`), produced by
  Dorado with `--emit-moves`

Read IDs must match exactly between the POD5 and BAM files.

## Basic preparation

Extract training chunks centered on a sequence motif. `--motif` has no default;
`CCAGGC` (the tRNA 3' end) is used as the running example throughout this page,
so substitute your own:

```bash
leech data prepare \
  --pod5 reads.pod5 \
  --bam alignments.bam \
  --output-dir chunks/ \
  --motif CCAGGC \
  --motif-offset 2 \
  --label 1
```

This will:

1. Read each alignment from the BAM, extract its move table and raw signal
   from the POD5
2. Search for the motif in the reference sequence and map to query coordinates
3. Extract a signal chunk and per-base features centered on the motif site
4. Split into `train.npz`, `val.npz`, `test.npz` at the read level

### Parallel processing

For large datasets, use multiple workers:

```bash
leech data prepare \
  --pod5 reads.pod5 \
  --bam alignments.bam \
  --output-dir chunks/ \
  --workers 8 \
  --chunk-size 100
```

Expected speedup: 3--6x on typical multi-core machines. CPU-bound tasks
(feature extraction) scale near-linearly; I/O-bound tasks (POD5 reading)
see 2--4x improvement.

`--workers` sets how many read batches are processed at once, and it applies to
both backends (see below): worker processes without `leech_core`, threads with
it. It is not advisory on either path.

If you run into memory issues, reduce `--chunk-size` or `--workers`.

### Where the spill goes

While chunks are extracted they are spooled to temporary files, and the `.npz`
is assembled from them at the end, so the corpus is written twice. By default
the spill lives in `--output-dir`, which therefore needs room for the corpus
twice over. `--spill-dir PATH` moves the spill elsewhere (created if missing);
the final `.npz` still lands in `--output-dir`. Node-local `$TMPDIR` is a good
choice when the node has room for the corpus: the spill is many small appends
and does not need the shared filesystem. A single `prepare` process runs on one
node, so `--workers` never splits the spill across nodes, but a `--spill-dir`
on node-local disk is invisible to any other job. The spill files are
anonymous temporary files and vanish on exit or crash. `prepare` logs the
spill directory and its free space at start.

### Backends, and checking which one you got

`prepare` runs on one of two interchangeable backends. If the optional
`leech_core` Rust extension is installed and your options are all supported, it
handles each batch in a single call; otherwise the work goes to a pool of
Python worker processes. Both produce identical chunks.

The backend is named in the log and in the progress bar, along with the
achieved rate:

```text
Starting parallel data preparation with 32 workers [Rust (rayon)]
Progress [Rust (rayon)]: 40 batches, 40000 reads | 38112 chunks extracted | 1064 reads/s
```

Watch the reads/s figure on a new dataset or after changing your install. It is
the quickest way to notice that a run is heading somewhere much worse than the
last one -- a 12-hour cluster allocation was once lost to a backend regression
that showed no other symptom (issue #176).

Some options force the Python backend because the Rust pipeline cannot honor
them (`--focus-map`, non-median-MAD normalization, softclip signal recovery,
`--mask-seq-side`). When that happens the log says so explicitly:

```text
Using Python workers instead of the Rust pipeline: focus_map is set (...)
```

### Read yield

Every run ends with the fraction of reads that produced at least one chunk:

```text
Read yield [Rust (rayon)]: 992576/1052751 reads produced chunks (94.28%); 60175 produced none
```

Reads produce no chunk when the motif is absent, or when the focus base has no
signal boundaries. That is normal and the figure is usually stable for a given
sample and motif -- which is what makes it useful: **the two backends must
agree on it.** They once did not. The Rust path silently discarded ~1% of reads
that the Python path kept, biased toward supplementary-aligned and indel-heavy
alignments, and nothing in the output said so; it took a performance comparison
to notice (issue #185).

If you switch backends and the yield moves, that is a bug, not a tuning knob.
The same number is in the returned statistics as `reads_with_motif`, which
counts reads -- not chunks.

The yield is a necessary check, not a sufficient one: the backends can agree on
which reads produced chunks and still disagree on what is *in* them. Since
v0.6.3 CI compares every field of a serialized corpus across both backends --
signals, dwells, features, the stored feature window, the `signal_kmer` fields
-- over a matrix of anchors, refinement settings, justifications and feature
windows, and fails on any chunk field it has not been told how to compare.

With refinement on, the yield line also reports how many reads with a focus
base kept their move-table map because refinement could not run (issue #514
S10):

```text
...; refinement failed for 3/9120 reads with a focus base (cut on the move-table map)
```

Both backends count the same reads, and `prepare_config.json` records the
figures as `refinement`. A few failures are ordinary (a read too short or
degenerate for the DP band) and only warn. More than half failing raises:
it nearly always means the level table or `--kmer-center-idx` does not match
the chemistry, and those chunks would sit in a different base-to-signal frame
from the refined ones.

## Motif search strategies

Leech supports two strategies for locating modification sites.

### Reference-based search (default)

Searches for the motif in the reference sequence, then maps the position to
query coordinates via the CIGAR string. This avoids bias from basecalling
errors at modification sites, which is important because modifications can
cause systematic miscalls.

```bash
leech data prepare \
  --motif CCAGGC \
  --motif-reference fasta \
  --reference-fasta genome.fa \
  --skip-motif-indels
```

Use `--skip-motif-indels` to discard reads with insertions or deletions in the
motif region, where coordinate mapping is unreliable.

!!! warning "These gates are class-selective"

    `--skip-motif-indels` and the default `--require-query-mapping` drop reads
    by junction disruption, and disruption is not evenly spread across
    classes: in charged-vs-uncharged tRNA data about half of charged reads
    (51.9% measured) carry a junction indel against a few percent (2.4%) of
    uncharged. The gate therefore removes much of one class, changes the class
    prior `pos_weight` is computed from, and leaves the test set scored on
    easy reads. The Snakemake pipeline defaults both gates off
    (`skip_motif_indels: false`, `require_query_mapping: false`). `data
    prepare` logs read attrition per class by cause (`no_motif`, `indel`,
    `unmapped_junction`, `length`, `no_chunks`, `missing_from_pod5`, `failed`)
    and records it under `attrition` in `prepare_config.json`.

Every chunk also records `junction_indel` (the CIGAR-measured indel length at
the motif junction; `0` means exact) and `junction_mapped` (whether the
junction mapped to the reference at all) automatically -- no flag needed to
produce them. Downstream:

- `leech model train --sample-weight-field junction_indel` over-samples
  disrupted-junction chunks instead of discarding them (an alternative to
  `--skip-motif-indels`, which drops them at prepare time).
- `leech predict --abstain-on-junction-indel` applies `--min-margin` only to
  reads whose junction is disrupted, leaving reads with an intact junction to
  bypass the margin check.
- `leech eval test` reports metrics split by `junction_indel == 0` (exact) vs.
  `!= 0` (disrupted) automatically whenever the test corpus carries the field.

### Basecalled search

Searches directly in the basecalled sequence. Use when a reference is
unavailable or for backward compatibility:

```bash
leech data prepare \
  --motif CCAGGC \
  --motif-reference bam
```

## Signal orientation

By default, leech reverses the raw signal for direct RNA sequencing. POD5
files store RNA signal in 3'->5' order, but the basecaller (and therefore the
move table) operates 5'->3'. Leech reverses to match. DNA is not reversed;
[Training on DNA](guides/dna-training.md) walks through a full R10.4.1 run.

Declare the chemistry instead of juggling flags. `--chemistry` sets reversal,
refinement and the level table together, and is verified against the POD5 run
info and the BAM basecaller model:

```bash
leech data prepare --chemistry rna004 ...    # reversed signal, bundled RNA004 table
leech data prepare --chemistry dna-r10 ...   # forward signal, bundled R10.4.1 DNA table, center 6
leech data prepare --chemistry custom --kmer-table my_levels.txt ...
```

Without `--chemistry` the historical direct-RNA defaults still apply (with a
warning), but data whose run info says DNA now raises and names
`--chemistry dna-r10`. `--no-reverse-signal` remains for legacy use. The
chemistry also sets the translocation-rate bounds (`--min-samples-per-base`,
`--max-samples-per-base`): RNA004 uses 24 and 36 samples/base, DNA has no
measured bound and needs them explicit where a rate is required. The measured
rate is recorded in `prepare_config.json["samples_per_base"]`. A level table
whose levels are not attributed to the middle base needs `--kmer-center-idx`
under `rna004`; `dna-r10` and `custom` default to the table's dominant base
(6 for the bundled DNA table, which is what Remora uses).

`dna-r10` refines against the bundled ONT R10.4.1 E8.2 400 bps 9-mer table
since #514 S11. Before escapepod v0.36.0 the refinement DP moved base
boundaries away from the signal (escapepod-rs#546), so `dna-r10` did not
refine at all; with the fix, the DNA fixture reads register at r ~0.98
refined (0.56 unrefined). A `dna-r10` corpus prepared before this change has
no level-derived channels and a different contract; re-prepare it rather
than merging it with a new one (`data merge` refuses the mix). Pass
`--no-refine-signal-map` to keep the old behaviour. The bundled tables are
Oxford Nanopore's `kmer_models` files, unmodified, under the MPL-2.0 (see
`src/leech/data/KMER_TABLES_NOTICE.txt`).

`leech predict` takes orientation and the level table from the model, not from
its own flags; pass `--kmer-table` for a model trained on a non-bundled table.

## Signal justification

The `--base-justify` option controls where the signal chunk is centered within
the focus base:

- `center` (default) -- midpoint of the focus base's signal region
- `start` -- first signal sample of the focus base
- `end` -- last signal sample (useful for 3' modifications, e.g. aminoacylation in the tRNA charging example)

## Base-defined signal window

`--signal-context` cuts a fixed number of raw *samples* on each side of the
focus base. Because translocation speed varies read to read, that window
covers a different number of *bases* on a fast read than a slow one -- for
example, in the tRNA charging assay, a fast read's fixed-sample window can
miss a base at +24 (say, the start of the LDX barcode) that a slow read's
identical window reaches.

`--signal-context-bases L R` cuts the window at the base-to-signal map
positions of offsets `-L` and `+R` around the focus base instead, so every
read reads the same *bases* of context regardless of speed. The resolved,
base-defined window is then padded (zero-fill) or centre-cropped to a fixed
`--signal-len` (default: a conservative slow-read rate of 36 samples/base, so
a typical read pads rather than crops):

```bash
leech data prepare --signal-context-bases 8 24 --signal-len 2000 ...
```

Mutually exclusive with `--signal-context`. Implemented in both prepare
backends and held to identical output by `tests/test_backend_parity.py`; the
Rust *inference* pipeline implements it too, resolving the same per-chunk
window through the shared `resolve_signal_context_bases`
(`rust/src/inference_pipeline/types.rs`), so `leech predict` uses the fast
Rust path for a model trained this way just like any other. The resolved
window is logged and recorded in `prepare_config.json`.

## Declaring where the labels diverge

In a library whose classes differ by chemistry -- say a charged and an uncharged
adapter that share a common arm and then diverge -- the sequence past the
divergence *is* the label. Any input whose window reaches it lets a model read
the class off the reference slice, and the score then measures the adapter.

Declare it once, as a position counted from the first base of `--motif`
(0-based):

```bash
leech data prepare --motif CCAGGC --motif-offset 2 \
    --label-divergence-position 20 \
    --feature-start 0 --feature-end 12 --signal-context-bases 0 13 ...
```

Leech derives the focus-relative `D = P - --motif-offset` (here `+18`, the first
label-defining base in the same coordinates as `--feature-end`) and refuses,
before the reference or any read is opened, a window in which any stored input
can carry the identity of a base at `+D` or beyond. Declare the position
relative to the motif, not the focus base: it stays correct if you change
`--motif-offset`. `P` is a property of your library and is never defaulted;
the guard needs `--motif` and cannot be combined with `--focus-tsv`.

What each input can reach (`L` is the k-mer lookahead of the level table, 4 for
the bundled 9-mer table, read from the table and never assumed):

| Input | Reach |
|---|---|
| `features`, other than the k-mer channels | `feature_end` as resolved |
| `kmer_expected`, `kmer_residual`, `kmer_residual_abs` | `feature_end + L` (stored when refinement is on) |
| raw `signal` | exactly `R` for `--signal-context-bases L R`; `ceil(theta + R / s) - 1` for `--signal-context`, with `s = 24` samples/base (a read no faster than that) and `theta` 0, 0.5, 1 for `--base-justify start`, `center`, `end` |
| `signal_residual` | signal reach `+ L` (refinement on) |
| `sequence` | `kmer_context` (0 under `--mask-seq-side right`) |
| `sequence_with_kmer_context` | signal reach `+ 4` (0 under `--mask-seq-side right`) |

The boundary is exclusive: an input reaching `D - 1` passes. The refusal names
each offending input and its reach. Prefer `--signal-context-bases`: a
sample-defined window can only be bounded by the rate floor, which is
conservative. `--mask-seq-side right` discounts only the two sequence branches;
the k-mer feature channels and the residual are computed from the same slice and
keep their reach. Physical pore footprint is not counted.

`--allow-window-past-divergence` proceeds anyway. The verdict is recorded in
`prepare_config.json["label_divergence"]` (`null` when undeclared; otherwise
`position`, `focus_offset`, `motif`, `motif_offset`, `rate_floor`, per-input
`reach`, and `status` of `clear` or `override`), copied into the model's
`config.json`, and reported by `eval test` as `metrics["leakage"]`. `data merge`
raises if its inputs disagree on the declaration, or if some declare and others
do not -- re-prepare the named inputs.

This guards what `prepare` stores. It does not audit a corpus prepared earlier.

## Masking sequence-branch bases

A feature+signal model's sequence branch (`sequence` / `sequence_with_kmer_context`)
begins with bases well upstream of the focus base -- for a 3'-end motif this
can leak identity the model isn't supposed to have (e.g., for tRNA's CCA
motif, those upstream bases are acceptor-stem bases that identify the tRNA
body outright).

`--mask-seq-side [left|right]` blanks (`N`) sequence-branch characters
strictly to that side (5'/left or 3'/right) of the focus base, in both the
`base_onehot` k-mer window and the `signal_kmer` context; the focus base's own
character is never masked:

```bash
leech data prepare --mask-seq-side left --motif CCAGGC --motif-offset 2 ...
```

Masking is baked into the corpus at prepare time, recorded in
`prepare_config.json`, carried into the trained model's `config.json` by
`leech model train`, and reapplied automatically to live chunks by `leech
predict` -- no flag needed at train or predict time. It forces the Python
extraction path at both prepare and predict time (not implemented in Rust; see
[Backends](#backends-and-checking-which-one-you-got) above). `leech data
merge` warns if the corpora being merged disagree on `mask_seq_side`, since
mixing a masked corpus with an unmasked one silently reintroduces the leak
this option exists to close.

## Multi-sample datasets

When you have multiple samples (e.g., charged and uncharged tRNAs from
different experiments), the correct workflow is:

1. Prepare each sample separately with `--no-split`
2. Merge and split together with `leech data merge`

This ensures that read-level splitting is done across *all* samples
simultaneously, preventing data leakage.

### Step 1: Prepare each sample

```bash
leech data prepare --pod5 charged.pod5 --bam charged.bam \
  --output-dir chunks/charged/ --no-split --label 1

leech data prepare --pod5 uncharged.pod5 --bam uncharged.bam \
  --output-dir chunks/uncharged/ --no-split --label 0
```

### Step 2: Merge and split

```bash
leech data merge \
  -i charged=chunks/charged/all.npz \
  -i uncharged=chunks/uncharged/all.npz \
  -o merged/
```

This creates `merged/train.npz`, `merged/val.npz`, `merged/test.npz` with no
read appearing in more than one split.

### Pairwise class comparisons

For binary classification between two classes (amino acid identity is the
running example; any pair of `--label` values works the same way):

```bash
leech data merge \
  -i Ala=ala.npz \
  -i Gly=gly.npz \
  -o comparisons/Ala_vs_Gly/
```

For group comparisons (e.g., chemical properties):

```bash
leech data merge \
  -i basic=lys.npz -i basic=arg.npz \
  -i acidic=asp.npz -i acidic=glu.npz \
  -o comparisons/basic_vs_acidic/
```

### Batch comparisons with a TSV spec

For many comparisons at once, use a TSV file:

```
basic	Lys,Arg	acidic	Glu,Asp
polar	Ser,Thr	nonpolar	Ala,Val
```

```bash
leech data merge \
  -i chunks/dir1 -i chunks/dir2 \
  --comparison-spec comparisons.tsv \
  -o comparisons/
```

## Why read-level splitting matters

Splitting at the *chunk* level (e.g., using sklearn's `train_test_split` on
individual chunks) allows the same molecule to appear in both training and
test sets. This inflates performance metrics because the model has already seen
signal from that molecule.

Leech always splits at the *read* level: all chunks from a given read go into
the same split.

The assignment depends only on `--seed`. Read IDs are sorted before shuffling,
so the same reads at the same seed land in the same split regardless of how the
corpus was prepared -- worker count, backend, or chunk arrival order. Note that
seeds do not reproduce splits generated before v0.6.2, which were sensitive to
that ordering; re-splitting an older corpus moves reads across the train/test
boundary.

## Widening the feature window for offset tuning

If you plan to search over dwell offsets during grid search, prepare data with a
wider feature window using `--feature-start` and `--feature-end`. These set the
feature window bounds as signed offsets from the focus base (negative = upstream, 5' of the focus base;
positive = downstream, 3' of it). The
defaults are `-5` and `5` (i.e., `±kmer_context`).

```bash
leech data prepare --feature-start -20 --feature-end 20 ...
```

Storing extra bases on each side of the dwell/feature arrays allows
`leech model optimize --dwell-offsets` to shift the window at runtime without
re-preparing data. For a right-only window, use e.g. `--feature-start 0
--feature-end 20`.

`prepare` echoes the window it resolved -- `Feature window: [+0, +20] relative
to the focus base, 21 bases wide` -- and records `feature_start_resolved`,
`feature_end_resolved`, and `feature_width` in `prepare_config.json`. Check
those rather than the requested values, which are null when unset. `data merge`
warns if the corpora being merged disagree on the resolved window.

!!! warning "Re-prepare `--feature-start 0` corpora built before v0.6.2"

    On the Rust backend, a falsy `--feature-start 0` was stored as the default
    `-5` even though the arrays held the requested window. Training and
    inference then sliced the k-mer window five bases off, silently. Chunk
    files written before v0.6.2 with an explicit `--feature-start 0` need
    re-preparing (or `feature_starts` rewritten in the `.npz`).

!!! warning "Re-prepare refined corpora built on the Python backend before v0.6.3"

    Signal-map refinement is on by default, and until v0.6.3 the two backends
    refined differently. The Python refiner took escapepod's fixed
    `dwell_target=4.0` -- roughly 8x too fast for RNA004, which sits near 31
    samples/base -- and then rewrote the signal with the per-read affine fit
    that the Rust path deliberately discards. Every dwell and every
    level-derived feature differed between backends.

    You are affected if you prepared with refinement on **and** the run used
    the Python backend: no `leech_core` installed, or `--workers 1`, a
    `--signal-norm` other than `median_mad`, `--recover-softclip-signal`, or a
    focus TSV. The startup line names the backend that ran.

    `--scale-iters -1` was also split: Python skipped refinement, Rust ran one
    DP pass. It now means "no refinement" on both.

## Troubleshooting

### No chunks extracted

Check that:

1. Your BAM file has `mv` and `ns` tags (run with `--emit-moves` during basecalling)
2. The motif exists in your reference sequences
3. `--min-mapq` isn't filtering out all reads (try `--min-mapq 0`)

### Read IDs don't match

POD5 and BAM read IDs must be identical. Check a few IDs from each file to
confirm they use the same format.

### Memory errors with parallel processing

Reduce `--chunk-size` (fewer reads per batch) or `--workers` (fewer parallel
processes).
