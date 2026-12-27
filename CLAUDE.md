# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`leech` (**L**earning **E**nhanced **E**lectrical **C**lassifiers from **H**anopore signals) is a Python library for training machine learning models on nanopore signal data. It extends [Remora](https://github.com/nanoporetech/remora) with dwell time features extracted from move tables (`mv` tag in BAM files) to classify modified bases, specifically for distinguishing charged vs. uncharged tRNAs in aa-tRNA-seq experiments.

## Development Commands

This project uses [uv](https://docs.astral.sh/uv/) for fast, reliable Python package management.

### Installation

Released on PyPI as two distributions: `leech` (pure Python) and `leech-core`
(the `abi3` Rust extension, pulled by the `rust` extra). End users install
`uv add "leech[rust]"`. From a checkout:

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# CLI only (default — no snakemake)
uv sync

# With pipeline/Snakemake support
uv sync --extra pipeline

# All extras (dev, notebook, pipeline)
uv sync --all-extras
```

### Testing
```bash
# Run all tests
uv run pytest

# Run specific test file
uv run pytest tests/test_features.py

# Run with coverage
uv run pytest --cov=leech --cov-report=term-missing

# Run specific test function
uv run pytest tests/test_features.py::test_compute_dwell_times -v
```

### Linting and Formatting
```bash
# Check formatting
uv run ruff format --check .

# Format code
uv run ruff format .

# Lint with ruff
uv run ruff check .

# Fix auto-fixable issues
uv run ruff check --fix .

# Type checking with ty
uv run ty check src/leech/

# Dead code (CI runs this; ruff/ty cannot detect unreachable code)
uv run vulture src/ --min-confidence 100
```

### Running the CLI

The CLI is organized into workflow-based command groups:
- `leech data` - Prepare and process training data
- `leech model` - Train and optimize models
- `leech eval` - Evaluate models
- `leech predict` - Run inference on new data

```bash
# Prepare training data (sequential)
uv run leech data prepare --pod5 reads.pod5 --bam alignments.bam --output-dir chunks/

# Prepare training data (parallel - recommended for large datasets)
# Use --workers to specify number of parallel processes
# Use --chunk-size to control batch size (default: 100 reads per batch)
uv run leech data prepare --pod5 reads.pod5 --bam alignments.bam --output-dir chunks/ \
  --workers 8 --chunk-size 100

# Merge and split data
uv run leech data merge -i label1=file1.npz -i label2=file2.npz --output-dir merged/

# Train model
uv run leech model train --train-data chunks/train.json --val-data chunks/val.json \
  --model ConvLSTMDwell --output-dir models/

# Train on several GPUs of one node (opt-in; --batch-size stays the GLOBAL
# batch and is split across ranks, so the recipe is unchanged)
uv run leech model train --train-data chunks/train.json --val-data chunks/val.json \
  --model TCNDwellResidualLN --output-dir models/ --gpus 4

# Train a CTC-CRF sequence model (emits a sequence, not a label)
uv run leech model train-crf --corpus corpus/ldx16 --output-dir models/crf/ \
  --epochs 32 --batch-size 256

# Optimize hyperparameters
uv run leech model optimize --train-data chunks/train.npz --val-data chunks/val.npz \
  --context-grid 200,500,1000 --output-dir grid_results/ --parallel 4

# Evaluate model
uv run leech eval test --model models/model_best.pt --test-data chunks/test.json --output metrics.json

# Bundle pairwise models for deployment
uv run leech model bundle --model-dir results/models/pairwise/ --output bundle.pt --version 1.0.0

# Inspect bundle metadata
uv run leech model bundle-info --bundle bundle.pt

# Calibrate model probabilities (Platt scaling)
uv run leech model calibrate --model-dir models/ --val-data chunks/val.npz

# Export model as standalone TorchScript
uv run leech model export --model-dir models/ -o exported_model.pt

# Run inference (single model)
uv run leech predict --model models/ --pod5 reads.pod5 --bam alignments.bam --output predictions.bam

# Run inference (bundled models, aggregated prediction)
uv run leech predict --bundle bundle.pt --all --pod5 reads.pod5 --bam alignments.bam --output predictions.bam
```

### Adding Dependencies
```bash
# Add a runtime dependency
uv add package-name

# Add a dev dependency
uv add --dev package-name

# Update all dependencies
uv sync --upgrade
```

## Jupyter Notebook Conventions

**IMPORTANT**: When working with Jupyter notebooks in this project:

1. **Plotting library**: Use **plotnine** (ggplot2 for Python) for ALL visualizations
   - ❌ DO NOT use matplotlib
   - ❌ DO NOT use seaborn
   - ✓ Use plotnine exclusively

2. **Display plots**: Use `plot.show()` to display plots inline
   - ✓ `plot.show()` - displays plot inline in notebook
   - ❌ `print(plot)` - DO NOT use
   - ❌ `plt.savefig()` - DO NOT save to PNG files in notebooks

3. **Example**:
   ```python
   import plotnine as p9

   plot = (
       p9.ggplot(data, p9.aes(x="position", y="value"))
       + p9.geom_line()
       + p9.labs(title="My Plot")
   )
   plot.show()  # Display inline - DO NOT use print(plot)
   ```

4. **Rationale**:
   - Plotnine provides consistent, declarative grammar of graphics
   - Better suited for publication-quality scientific plots
   - Easier to maintain consistent styling across notebooks

## Architecture

### Core Data Flow

1. **Input**: POD5 files (raw nanopore signal) + BAM files (basecalls with `mv` move table tags)
2. **Feature Extraction** (`features.py`):
   - Parse move tables to compute per-base dwell times
   - Extract signal level statistics (mean, median, std, range) per base
   - Normalize raw signal using median-MAD (default), z-score, quantile, or pa_scaling
   - Optional signal map refinement via kmer level tables (`signal_refine.py`)
3. **Data Preparation** (`io/`, `preparation/`, `chunking/`):
   - Read BAM + POD5 files (`io/bam_reader.py`, `io/pod5_reader.py`)
   - Search for motifs in reference or basecalled sequence (`io/motif_search.py`)
   - Extract training chunks centered on motifs (e.g., "CCAGGC" for tRNA 3' end) (`chunking/extractor.py`)
   - Serialize chunks for training (`chunking/serialization.py`)
4. **Model Training**: PyTorch models with three input branches (signal, sequence, dwell/level features)
   - Loss functions: BCE, focal loss, cross-entropy (`losses.py`)
   - Augmentation: time masking, signal shift, feature noise (`dataset.py`; there is no mixup in `src/leech`)
   - LR scheduling: reduce-on-plateau, cosine annealing with warmup
5. **Model Bundling**: Package multiple pairwise models into a single versioned .pt file for deployment
6. **Output**: Trained models (.pt files), model bundles, and predictions (BAM with modification probabilities)

### Parallel Processing

The `prepare` command processes batches of reads concurrently on either
backend, at every `--workers` value including 1 -- there is no separate
sequential pipeline (issue #275 retired the one that used to live here:
`prepare_training_data`, `prepare_training_data_with_split`,
`iter_bam_with_pod5`).

**Implementation** (`preparation/parallel.py`, `preparation/orchestrator.py`):
- `collect_read_infos_from_bam()`: First pass to collect lightweight read metadata from BAM
- Worker functions: Process batches of reads in parallel
- `prepare_training_data_parallel()`: Main parallel orchestration with configurable workers and chunk size

**Usage**:
```bash
# --workers sets batches in flight (1 = no concurrency, >1 = parallel)
# Use --chunk-size M to control batch size (default: 100 reads)
uv run leech data prepare --pod5 data.pod5 --bam alignments.bam \
  --output-dir chunks/ --workers 8 --chunk-size 100
```

**Performance**:
- Expected speedup: 3-6x on typical multi-core machines
- CPU-bound tasks (feature extraction): near-linear speedup with cores
- I/O-bound tasks (POD5 reading): moderate speedup (2-4x)
- Memory-efficient: Chunks reads into batches to avoid loading entire dataset

**Implementation details**:
- Two-pass design: (1) collect read metadata from BAM, (2) parallel POD5 + feature extraction
- Batching via `chunk_size` prevents memory issues with large datasets
- Reference sequences are passed to workers for reference-based motif search

**Two backends, both concurrent across batches.** `prepare` picks one in
`prepare_training_data_parallel()`:

| | dispatch | why |
|---|---|---|
| Rust (`leech_core` present, config supported) | `_iter_rust_batches` — `ThreadPoolExecutor(num_workers)` | the Rust call releases the GIL for the whole call, POD5 I/O included, so threads give real parallelism without pickling chunks back |
| Python (fallback) | `_iter_python_batches` — `mp.Pool(num_workers)` | each process holds its own cached POD5 reader |

`--workers` sets the number of batches in flight on **both**. Both iterators
yield a `BatchOutcome(n_reads, chunks, n_failed_reads, batch_failed,
n_reads_missing_from_pod5)`; the caller (`prepare_training_data_parallel`)
does progress and accounting once.
`n_failed_reads` and `batch_failed` exist so a systematically broken run
(a Rust panic on every batch, a bad config) raises instead of finishing with
"0 chunks, exit 0" and a pile of warnings — see "Failing loud on a broken
prepare run" below (issue #265).

**The Python pool's `config` and motif searcher are resolved once per worker
process, not once per batch.** `mp.Pool(initializer=_init_worker,
initargs=(config,))` builds both in a module global the moment each worker
starts; tasks in `_iter_python_batches` carry `(seq, read_batch)` only. Before
this (issue #275), `_worker_arg_stream` yielded `(seq, read_batch, config)`
per task — pickling `config` (a `reference_sequences` dict up to 100k entries,
and with refinement on, the 262,144-entry 9-mer table) onto the task queue and
unpickling it in the worker once per *batch*, and rebuilding the motif
searcher from it every time too. At `chunk_size=100` that is thousands of
redundant conversions of the same object over a large BAM. `_process_read_infos`
is the shared core loop both the pool path and the direct-call entry point
(`_process_read_chunk_worker_with_failures`, which builds its own searcher —
used by tests and benchmarks that call it outside a pool) run.

**A test that exercises the real `mp.Pool` (not a direct call) must run in its
own process.** `mp.Pool` forks on Linux, and forking a process that has
already touched Rust/rayon (any `TestRustPythonWorkerParity`-style test that
called `_prepare_batch_rust`) inherits a lock a rayon worker thread may be
mid-acquisition on — a thread that does not exist in the child, so the lock
never releases. Confirmed in practice, not theoretical: the two pool workers
fork cleanly, then sit at 0% CPU forever.
`TestPrepareTrainingDataParallel::test_python_backend_real_pool_matches_rust_chunk_set`
runs its `prepare_training_data_parallel(..., backend_choice="python")` call
via `subprocess.run([sys.executable, "-c", ...])` for exactly this reason — a
fresh interpreter has never touched Rust, so it forks safely. This is a
test-suite-ordering hazard only: `_select_prepare_backend` never calls Rust
before choosing the Python path, so a real `data prepare --backend python`
run never triggers it. Do not "simplify" that test back to an in-process
call.

**Do not turn either dispatcher back into a serial `for` loop.** This is the
single easiest mistake to make in this module and it has been made before
(issue #176): the Rust call looks self-parallelizing because per-read work
inside it is rayon-parallel, but nearly all the wall clock on a large POD5 is
POD5 I/O, which is one sequential stream of page faults per call. Driving it
serially leaves one read outstanding at a time and loses ~10-80x to the process
pool. `tests/test_prepare_dispatch.py` fails if this regresses.

**Failing loud on a broken prepare run (issue #265).** Before this, a failed
Rust batch was swallowed to an empty result, a per-read exception was
`warning; continue`, and zero chunks extracted was a warning and a normal
return -- so a systematic failure (a Rust panic on every batch, a bad config,
a dtype error hit on every read) looked identical to "0 chunks, exit 0" plus N
warnings in an sbatch log. `prepare_training_data_parallel` now raises a
`RuntimeError` if any batch failed outright (`BatchOutcome.batch_failed`), or
if more than `MAX_FAILED_READ_FRACTION` (50%, a module constant in
`parallel.py`) of individual reads failed; `handle_prepare` raises rather than
warning-and-returning when zero chunks were extracted.

This is deliberately zero-tolerance, not "log and keep going": a batch that
failed outright signals the *pipeline itself* misbehaved (a panic, a dtype
mismatch), which means other batches that happened not to panic could still
be silently wrong rather than merely absent -- the same reasoning that
underlies every "raise rather than warn" rule elsewhere in this file. One
consequence worth knowing: when `chunk_sink=spool.append` (the normal `data
prepare` path), a `RuntimeError` here propagates out of `with ChunkSpool(...)
as spool:` before `spool.write_npz()` runs, and `ChunkSpool.close()` discards
every batch already spooled to disk -- so a single failed batch near the end
of a multi-hour run currently costs the whole run, not just the bad batch.
That tradeoff was chosen deliberately for #265 (don't trust a corpus one of
whose batches came from a misbehaving pipeline); a retry-per-batch or
save-partial-and-report policy would be a different, larger change and is not
implemented.

**A read the POD5 does not carry is an expected exclusion, not a failure
(issue #325).** Pairing a full-scope BAM with a POD5 pre-filtered to a subset
of its reads — `escpod bam-filter`, the pipeline's own Filter stage — is a
supported, routine shape, and the mismatch is usually most of the BAM. Counted
as failure it tripped `MAX_FAILED_READ_FRACTION` on every such run: no output
at all, though every read that *was* present extracted correctly.
`BatchOutcome.n_reads_missing_from_pod5` is that bucket, alongside
`reads_without_motif` and separate from `n_failed_reads`; the "Read yield"
line reports it and `stats["reads_missing_from_pod5"]` carries it out.

The failed fraction is taken over the reads **attempted** — `total_reads`
minus the missing ones — in both numerator and denominator. Leaving them in
the denominator is the mirror bug: 100 reads present with 60 failing reads as
6% of a 1000-read BAM and never trips.

Telling the two apart needs Rust's help. `training.rs` drops a read whose id
is not in the signal map to zero chunks, so from Python a pre-filtered batch
and a batch the pipeline silently broke on look identical — which is what
`_iter_rust_batches`' "submitted reads, no chunks back" heuristic (#267/#258)
keys off. `extract_training_chunks` therefore returns
`(chunks, n_missing_from_pod5, n_refine_attempted, n_refine_failed)` rather
than a bare list (the last two since #514 S10, below), and the heuristic
fires on `n_submitted - n_missing` instead of `n_submitted`: reads that were
found and still produced nothing are failures exactly as before, and only a
batch whose reads were *all* absent escapes it. Do not weaken that back to
`n_submitted > 0`.

A wholly mismatched BAM/POD5 pair (#166) is still caught — it extracts zero
chunks, which `handle_prepare` raises on, naming the absent-read count.

**A read whose refinement did not run is counted, never silently kept
(issue #514 S10).** escapepod's `chunk::process_read` leaves the move-table
map in place when refinement was requested and could not run, and says so in
`ProcessedRead::refined`; `SigMapRefiner.refine_with_status` is the Python
twin. Both backends tally `refine_attempted`/`refine_failed` over the reads
with a focus base (the set Rust is handed), into the batch `attrition`
counter; `prepare_training_data_parallel` reports them on the "Read yield"
line and as `stats["refinement"]` (-> `prepare_config.json`), warns on any,
and raises above `MAX_FAILED_READ_FRACTION`. Ignoring `refined` again would
let those chunks sit in a different base-to-signal frame from the rest of the
corpus with nothing to say so. Predict applies the same rule to the reads it
scores: `extract_inference_chunks`/`extract_chunks_from_preloaded` return
`(chunks, n_refine_attempted, n_refine_failed)` (the shared `RefineOutcome`
tally in `types.rs`), the Python paths read `LeechRead.metadata["refine_failed"]`,
and `inference.helpers.RefineTally` logs, warns and raises once at the end of
the run, for single-model and bundle predict alike
(`tests/test_predict_refine_failures.py` holds the two backends to one count).

### POD5 access from Rust

`rust/src/pod5_cache.rs` holds a process-global cache of open POD5 sources via
`escapepod_signal::cached_dataset`. **Always go through `read_signals_by_ids`
(or `cached_dataset`) directly; never call `Reader::open` or `Dataset::open`
directly.** `pod5_path` may be a single file or a directory of them (a
MinKNOW run) — one code path in this module serves both, and only the thread
pool it runs on differs (issue #339, on top of escapepod-rs#384's `Dataset`/`cached_dataset`).
A single-file `Dataset` costs nothing extra over a bare `Reader`, because
every file a `Dataset` touches — one file or a hundred — is itself opened
through the *same* `cached_reader`/`ReaderCache` a direct single-file caller
would use, so a file reached both ways shares one `Arc<Reader>` and one
warmed index.

A `Reader` caches its read-id index in a `OnceLock` on itself, and
`reads_by_ids` without an index falls back to a single-threaded scan of the
entire reads table (all 22 columns) that can only stop once every target is
found. Reads arrive in BAM order, which is unrelated to POD5 storage order, so
that scan effectively runs to end-of-file — per batch. `cached_reader` opens
each POD5 once per process and warms its index once, in memory, from a scan
projected to the read_id column; `cached_dataset` does the dataset-level
analogue one level up — warming a read-id → owning-file routing map before
the dataset is published, so concurrent first lookups find it built. Neither
writes a `.p5s` sidecar or requires one.

The Python side does the equivalent in `io/pod5_reader.py`, which caches an
entered `DatasetReader` per process (entering is what warms the index) and
already handled directory input before the Rust side could (escapepod's
`DatasetReader` is where escapepod-rs#384's `Dataset` logic was lifted from).

**`read_signals_by_ids` asks each file directly, in parallel, and never calls
`Dataset::owning_reader` or `Dataset::decode_bulk`** (issue #562). Both need the
dataset-wide id map, which is not warmed above 5M reads, so every worker thread
built its own copy at the start of a run over a MinKNOW directory. A
multi-file source is read on a dedicated 24-thread pool, because the files are
mmapped and outstanding reads are therefore threads. A single file stays on the
caller's pool; the gain is measured on directories only.

Phase 1 (POD5 I/O) in `inference.rs` and `training.rs` runs inside `py.detach`.
Keep it that way — holding the GIL across the I/O serializes every caller
thread and makes batch-level concurrency impossible.

### Backend parity: when a chunk is dropped

**The only reason to drop a focus base is that it has no signal boundaries** —
`base_idx < 0` or `base_idx >= num_bases`, where `num_bases` is
`len(seq_to_sig_map) - 1`, *not* the sequence length. Everything else pads:
the k-mer window with `N`, dwell/features/signal with zeros. That rule lives in
`LeechRead.get_chunk`, and `extract_training_chunks_from_read` (`training.rs`)
and its twin in `inference.rs` must match it exactly.

Adding a `continue` to either Rust loop is how issue #185 happened. The guard
there also rejected a k-mer window overhanging the sequence, which under
`anchor="reference"` is the *aligned reference slice* — so every read whose
alignment stopped within `kmer_context` of the motif lost its only chunk. That
was ~1% of a production corpus, silently, and skewed toward supplementary and
indel-heavy alignments: the population the classifier most needs.

The two definitions of `num_bases` are not interchangeable.
`compute_ref_to_signal` strips trailing non-match CIGAR ops, so the map can be
shorter than the reference slice; `LeechRead.num_mapped_bases` is the focus
bound, `num_bases` is the sequence bound.

Which bases a read contributes chunks at is `chunking.find_focus_bases`, one
function, called by both backends. `parallel.py` used to carry its own copy and
it drifted. Do not add a second one.

**`seq_to_sig_map` and `sequence_with_kmer_context` come from the SIGNAL
window, not the k-mer window.** `get_chunk` locates the covered bases with two
`searchsorted` calls over the read's map, then snaps the partially overlapping
first and last bases to the window edges (`[0] = 0`, `[-1] = chunk_len`). The
k-mer window spans a different number of bases, so building these from
`kmer_start`/`kmer_end` disagrees on every chunk — that was issue #186, and it
went unnoticed because nothing compared the fields. Rust gets both from
`escapepod_signal::chunk::signal_kmer_inputs` (`pub` since escapepod-rs v0.26.0,
rnabioco/leech#258): `inference.rs` reaches it through `cut_chunk`'s own
`SeqEncoding::SignalKmer` arm, and `training.rs` calls it a second time
directly, since the training format always records these two fields regardless
of `--seq-encoding`. Only `--seq-encoding signal_kmer` reads them at train
time, which is why a full divergence was invisible.

**`sig_start`/`sig_end` must be the window's ACTUAL PLACED origin, not the raw
pre-crop request — a second, narrower variant of the #186 bug (issue #343).**
`--signal-context-bases`'s centre-crop branch (a read's requested window wider
than `signal_len`) places the signal at `sig_start + crop`
(`escapepod_signal::chunk::place_window`'s own arithmetic), but naively handing
`signal_kmer_inputs` the pre-crop `(sig_start, sig_end)` — `focus ± left/right`
— disagrees with that by exactly `crop` samples: `seq_to_sig_map` values come
back shifted, and can exceed `signal_len` outright. `extractor.py`'s `get_chunk`
and `training.rs` (through escapepod's own `chunk::placed_window`, never a local
copy) now resolve the placed origin first and key `seq_to_sig_map` off that — a
no-op in the pad branch (`win_start == sig_start` there), so only centre-crop
was ever affected. `cut_chunk`'s own internal `SignalKmer` arm had the same bug
in the pinned upstream crate itself (rnabioco/escapepod-rs#388); `inference.rs`'s
predict path relies on that internal arm with no corrective second call of its
own, so it inherited the bug too until the pin was bumped to escapepod-signal
v0.27.1 (rust/Cargo.toml), which carries the upstream fix (a shared
`placed_window` helper `cut_chunk` now runs the window through before calling
`signal_kmer_inputs`) — `inference.rs` needed no code change of its own once
the pin moved.

**The feature window resolves in exactly one place:
`chunking.resolve_feature_window`.** `feature_start`/`feature_end` are signed
offsets from the focus base (end inclusive) and are optional — `None` means the
k-mer window, `±kmer_context`. `0` is a legitimate start (features begin *at*
the focus, the right-only window for tRNA 3' ends), so the fallback test must be
`is None`; `feature_start or -kmer_context` silently widens the window, which
was issue #189. Rust honors whatever it is passed, but the Python side stamped
the resolved value onto the chunk with `or -5` and got it wrong on every chunk
of a `--feature-start 0` run.

Nothing about the arrays gives that away — they have the requested width and
contents. The stored value is what `dataset.py` slices the k-mer window out of
the feature array with (`kmer_start = -kmer_context - feature_start`) and what
`training.py` copies into the model config for `predict`, so a wrong one shifts
training and inference by `kmer_context` bases with no shape error. `data
prepare` now logs the resolved window and records it in `prepare_config.json`.

`tests/test_parallel_prep.py::TestEdgeWindowParity`,
`::TestSignalKmerFieldParity`, and `::TestFeatureWindowParity` fail if any of
this regresses; the backends are held to chunk-set equality (not overlap), to
identical `signal_kmer` encodings, and to the same stored feature window.

**`tests/test_backend_parity.py` is the net that catches what those miss.** It
serializes both backends through `save_chunks` and compares *every array in the
npz*, over a matrix of anchors, refinement settings, `base_justify` values,
feature windows, `scale_iters` and signal contexts. It fails on any chunk field
it has not been told how to compare, so adding a field to the chunk format
without classifying it is a test failure rather than a silent gap. That
property is the point: every divergence so far (#185 counts, #186 signal_kmer,
#189 window width, #193 values) was invisible to the check written for the
previous one.

**A parity test only covers the branches its fixtures reach.** At the default
`signal_context=(200, 200)` no fixture read's k-mer window runs off the end of
the read — 0 of 18 chunks contain an `N` — so for a long time the padding branch
of the context window was compared by nothing. `test_kmer_context_padding`
widens the window until it is (9 of 18 at 2000, all 18 at 6000) and asserts the
padding actually occurred, because without that assertion a fixture change that
stopped producing edge chunks would leave the test passing while testing
nothing. When you add a branch here, ask which fixture reaches it. Dwells and int/string fields compare exactly; float feature rows
get a tolerance, because Python accumulates per-base statistics in float64 and
casts while Rust accumulates in float32 — real noise of ~1e-7, against
divergences that have all moved values by 0.5% or more.

**Refinement is on by default and both backends must drive escapepod
identically.** `signal_refine.py` (Python) and `types::build_config` (Rust,
which resolves leech's config into a `chunk::RefineParams` that
`chunk::process_read` passes to escapepod's `refine_signal_map` internally --
rnabioco/leech#258 moved the call site, not the settings, out of a local
`refinement.rs`) each pass their own settings, and escapepod's
Python binding defaults `dwell_target` to 4.0 while leech wants 0.0 (resolve it
from the read's own median dwell). Passing that explicitly on both sides is not
optional — leaving the default in place on the Python side made every dwell and
every level-derived feature differ between backends for four releases (#193).
`--scale-iters -1` means "no refinement" on both; do not clamp it to 0, which
escapepod reads as one DP pass.

**The two pins are the same rule, and they move together.** `rust/Cargo.toml`
tags the `escapepod-signal` crate and `pyproject.toml` floors the `escapepod`
PyPI package; they are one upstream, released in lockstep, and leech drives
both. Dependabot bumps the tag-pinned crate on its own schedule (#236 took it
v0.16.1 -> v0.18.1) and cannot know the Python package has to follow, so
merging one of its PRs leaves main skewed with nothing red.
`.github/workflows/escapepod-sync.yml` compares them daily and opens the
matching bump; `tests/test_escapepod_sync.py` guards the tool, not the versions
— asserting agreement in the suite would only turn every dependabot PR red.
A bump is not validated by compiling. `tests/test_backend_parity.py` is what
says the two backends still compute the same arrays.

Since escapepod v0.15.0 the settings themselves are escapepod's
`RefineSettings::move_table_refinement` preset (escapepod-rs#257), so there is
no longer a literal here to drift. **Do not hand-build `RefineSettings` in this
crate again** — that is what the preset exists to prevent. Five primitives now
come from upstream rather than being held locally: the preset, the POD5 reader
cache (`escapepod_signal::cached_reader`), per-base statistics
(`features::span_stats`, configured `SpanFill::Zero` / `SpanBounds::Clamp` /
`MedianConvention::SortPartialCmp`), the move-table and CIGAR coordinate mapping
(`escapepod_signal::mapping`), and the whole signal-level k-mer path —
the base alphabet, the context windowing and the encoding itself
(`escapepod_signal::seq_encoding`, escapepod-rs#272 and #274).

**All three halves of that path are now upstream, and that is the point.**
`mapping` produces the base-to-signal map, `sequence_bases_with_context` cuts
the window it covers plus the k-mer context, and `encode_signal_kmer` scatters
the one-hot context along the signal axis. leech held the middle and the last
for a while, inside a `cdylib` no Rust consumer could link. The windowing is the
one to watch: `before` and `after` are **not** interchangeable there, swapping
them displaces every k-mer, and the encoder cannot detect it because it only
sees the total width. leech keeps the window as *bases* rather than ints because
the corpus serializes `sequence_with_kmer_context` as a string —
`sequence_ints_with_context` is the same window in the other alphabet.

### The corpus is written and merged in exactly one place each

**`_merge_arrays_by_split` is the only merge.** All four public entry points
(`merge_and_split_chunks`, `merge_and_kfold_split_chunks`,
`merge_and_split_multiclass`, `merge_and_kfold_split_multiclass`) go through it.
One of them used to carry an inline copy "to avoid re-reading per fold", and
that copy never learned about the CSR `seq_to_sig_values`/`seq_to_sig_offsets`
pair — it masked a flat, one-row-per-*entry* array with the per-chunk boolean
mask, so `data merge --k-fold` on multiclass inputs raised `IndexError` on every
corpus written after the CSR change. **Do not inline a second merge.** The
cache it was buying cost 3.95x the corpus in RAM to save a sequential re-read
this storage does at 724 MB/s.

**Inputs must agree on their member set.** A file missing `focus_signal_pos` (or
the residual channel) contributes no rows for that member and full rows for
every other one, and the result is a corpus whose columns are off by the length
of the short file — silently, in one input order, and as an `IndexError` on load
in the other. The merge validates this up front and asserts every output member
has one row per chunk before `np.savez`.

**`prepare` never holds the corpus as a list.** `ChunkSpool` takes batches as
they are extracted and spools each member to disk; peak is ~0.25x the payload
rather than ~2.5x. The `.npz` it assembles (`write_npz`) is byte-compatible
with `save_chunks`, which stays for callers that already have a list. The
corpus is written twice (spill, then `.npz`) — that disk cost is the trade, and
both prepare paths log it at the start of a run. (`ChunkNpzWriter`, a thin
one-shot wrapper around `ChunkSpool` used only by tests, was removed in #277.)

**Where the spill lives (#444).** `--spill-dir PATH` (pipeline config
`prepare_spill_dir`) sends the `ChunkSpool`'s temp files somewhere other than
`--output-dir`; created if missing, default unchanged, and the final `.npz`
still lands in `--output-dir`. Node-local `$TMPDIR` is an option when the node
has room for the corpus. A single prepare process runs on one node, so
`--workers` never spans nodes (documentation note only), but node-local disk is
invisible to every other job. `handle_prepare` logs the directory and its free
space; `_check_spill_space` raises when a corpus-size estimate is known to
exceed it (none is known today, so it warns). The spill is
`tempfile.TemporaryFile`-backed, so no new cleanup logic exists or is needed.

**`None` is written as `""`, never as the string "None".** `chunk.get(field, "")`
returns the default only when the key is *missing*; a key present with the value
`None` — what `--label` gives when it is not passed, and what `load_chunks`
gives for an absent group — reached `np.array(..., dtype=str)` and became the
four-character string. That made a save/load round trip non-idempotent, so a
merge renamed empty source groups to a group *called* "None" that
`--balance-groups` then weighted like a real one. `_text()` in
`chunking/serialization.py` is the one place this is enforced; both write paths
share it through `iter_chunk_columns`.

**Do not use `index_select` / `Tensor.copy_` in the loader.** They hand the
memcpy to `at::parallel_for`. On an idle node that is marginally faster than
numpy; on a loaded one it measured 115 ms/batch against 0.25 ms — 460x worse —
and a training loop contends with its own forward/backward for that pool, while
grid search runs N such processes. `LeechDataset`'s block fill and
`__getitems__` gather go through numpy for this reason.

### Run identity and the run-held-out split (issue #394)

Every chunk carries `run_id` (the POD5 `acquisition_id`) and `flow_cell_id`,
written by both prepare backends as the npz members `run_ids`/`flow_cell_ids`
(`""` = unknown, via `_text()`; absent on older corpora, which still load).
**`run_info_index` is per FILE, not an index into the dataset's deduplicated
`run_infos()`**: Rust resolves it through the owning file's own `Reader`, Python
through per-file `Reader`s when the source spans more than one run. Indexing the
deduplicated list labels reads with the wrong run, silently.

`leech data merge --split-by run_id` (or `--holdout-run`) holds out a whole run
per class as test, and the pipeline does so by default (`split_mode:
run_holdout`; `read` restores read-level splitting with a warning). A class
with fewer than 2 runs is refused by name unless `--allow-single-run-classes`.
The merge writes `split_runs.json`, which `eval test` uses to report
`run_stratified` (cross-run vs within-run) metrics. `tests/test_leakage_canary.py`
fails if the pipeline default returns to a read-level split.

### Multi-GPU training: what shards, what stays global, what rank 0 owns

`leech model train --gpus N` runs N data-parallel ranks on one node
(`distributed.py`). Opt-in, single-node, **train only** — `eval test` was
measured input-bound (53-79% GPU with every DataLoader worker pegged), so DDP
buys it nothing and would only add risk to the path that produces the scores.
At `--gpus 1` no process group is created, no object changes identity, and the
RNG draw is what it was; `tests/test_distributed_training.py` pins that.

**`--batch-size` stays the GLOBAL batch and is split across ranks.** The
PyTorch convention is the opposite — per-rank, so the effective batch grows
with the GPU count — and it is wrong here, because a leech run is one arm of a
paired comparison: the same command line has to mean the same recipe at any
`--gpus`, or every number already measured needs re-measuring. Splitting leaves
the optimizer-step count, the LR schedule, `ClipGrad`'s quantile buffer and the
`grad_accum_split` arithmetic exactly where they are, and DDP's gradient
average over equal shards *is* the single-GPU batch mean.

**The LR schedule here is epoch-indexed, so nothing about it needs correcting.**
`linear_warmup_cosine_decay` drives a `LambdaLR` that `train()` steps once per
epoch, as do the plateau path and the manual warmup ramp. Nothing in the
trainer counts optimizer steps. Worth knowing before "fixing" a step count that
does not exist.

**Every rank must draw a disjoint shard, and `WeightedRandomSampler` does
not.** Handed to N ranks it gives each of them the *same* oversampled draw: the
run converges, reports plausible metrics, and has trained on `world_size`
copies of one shard, with nothing raised. `DistributedWeightedSampler` draws
the same global multinomial on every rank — private `torch.Generator`, seeded
`seed + epoch`, never the global RNG, which would diverge the moment one rank
consumed a random number the others did not — and takes
`draw[rank::world_size]`. The union of the shards is then *exactly* the
single-GPU draw rather than a resemblance of it, which is what the test
asserts. `set_epoch()` is mandatory: without it every epoch is the same shard.
The corpus this matters on is ~13% positive, so the weighted path is the one in
use, not a corner case.

**The checkpoint must keep the single-GPU keys.** DDP prefixes `state_dict`
keys with `module.`; `torch.compile` already prefixes them with `_orig_mod.`,
and every consumer (`model_loading.py`, `bundling.py`, `inference/bundle.py`)
strips exactly that one. So the model is wrapped as `DDP(compile(model))` and
`self.model` stays the *unwrapped* module — that is what `state_dict()`, the
best-weights deepcopy and `enable_repr_capture`'s head lookup use, the last
because DDP does not forward attribute access to its module while compile does.
A prefixed `model_best.pt` either fails to load downstream or, under any
`strict=False` path, loads nothing and exports an untrained graph.

**The auxiliary heads need their own wrapper.** `AdversarialHead` and
`RegressionHead` are in the optimizer but live outside the model, so a DDP
around the model alone never allreduces their gradients: each rank keeps a
private head while the backbone stays in sync. Each is wrapped separately, and
`test_auxiliary_heads_are_wrapped_for_gradient_sync` fails if a head is added
without one.

**BatchNorm converts to SyncBatchNorm before every CUDA DDP wrap.** Left
alone, a BN-default architecture (`TCNDwell`, every `*BN*` ConvLSTM variant,
`ResNetDwell`, `ConvOnly`, ...) normalizes over its own rank's shard of the
global batch instead of the whole thing — the same silent-divergence shape as
the checkpoint prefix and the unwrapped aux heads. `_wrap_ddp` calls
`nn.SyncBatchNorm.convert_sync_batchnorm` when `self.dist.enabled` *and* the
device is CUDA, never on the gloo/CPU path that exists only to exercise DDP's
mechanics in tests — PyTorch's own DDP refuses to wrap a `SyncBatchNorm` on a
CPU module. The conversion swaps `BatchNorm*d` children in place and keeps
their parameter/buffer names, so it does not disturb the single-GPU
checkpoint keys above. The cross-rank reduction is SyncBatchNorm's own forward
pass, so it runs on every accumulation micro-step, not just the final one —
`no_sync()` only defers DDP's backward-hook allreduce.

**Accumulation runs under `no_sync()` on the non-final micro-steps.** Every
`backward()` triggers an allreduce, so N sub-batches otherwise pay N times the
communication for identical arithmetic.

**Validation shards too, and gathers before it scores.** Leaving it on rank 0
caps the whole change near 2x whatever the GPU count — ~5 min of validation
against 20.4 min of training is Amdahl's whole argument. It shards with
`DistributedEvalSampler`, which strides *without padding*: `DistributedSampler`
repeats rows to equalize the shards, and those duplicates would land in the
AUROC. Predictions are gathered and the metrics computed once, globally, so
they are equal to the single-GPU numbers rather than close to them. The one
exception is the validation loss, which is a mean over batches whose boundaries
sharding moves; at `world_size > 1` it is reported as a sample-weighted mean
instead.

**Each rank loads its own copy of the corpus, so memory scales with N.**
Measured end to end on the production charging corpus (`TCNDwellResidualLN`,
6.72M chunks, 36.5 GiB of npz, 2 epochs on one 4×A30 node):

| `--gpus` | job wall | speedup | peak RSS |
|---|---|---|---|
| 1 | 24:31 | 1.00x | 40.6 GiB |
| 2 | 16:40 | 1.47x | 88.3 GiB |
| 4 | 10:53 | 2.25x | 157.6 GiB |

Roughly 1:1 with the corpus per rank, so **`--gpus` and the job's `mem_mb` move
together** or the second rank is OOM-killed during its load rather than running
slowly; `pipeline/workflow/rules/train.smk` scales `mem_mb` and `gres` off one
`train_gpus` config key for that reason. Taking 4 GPUs takes the whole node
anyway, so the 63% of its RAM displaces nothing.

The speedup is sublinear and the wall clock says why: ~3 min of per-rank corpus
load and the final eval do not shard, so they set the floor. Epoch time alone
scales better (18:30 -> 10:14 -> 8:55). Report the end-to-end number.

**A spawned rank must put its children back on `fork`.**
`multiprocessing.spawn.prepare` forces a spawned child's default start method
to match how it was created, so inside a rank every DataLoader builds its
workers by *spawn* — which pickles the dataset's stacked tensors through
`/dev/shm` rather than COW-sharing them. `LeechDataset` stacks into contiguous
buffers precisely so a fork shares them for free, and that invariant is void at
`--gpus > 1` without `distributed.use_fork_for_dataloader_workers()`.

It does not fail where it happens, and it does not look like memory: shm pages
are charged to the cgroup but not to RSS, so the run died at 176 GiB RSS
against a 244 GiB allocation, in the *fourth* rank's validation loader, as
`No space left on device`. Fixing it took the same run to 157.6 GiB.

Three requests are refused up front rather than failing later: `--gpus > 1`
inside a daemonic process (a grid-search pool worker cannot spawn children),
with pre-loaded chunks (they would be pickled to every rank), or above
`torch.cuda.device_count()` (which otherwise hangs in NCCL init instead of
raising).

### Interrupt-safe resume: `model_resume.pt` is undeclared on purpose

`--resume` used to only accept `model_last.pt`, which `Trainer.train()` writes
exactly once, after the epoch loop exits (issue #330). A SLURM walltime kill
is not a loop exit — it never writes `model_last.pt` at all — so a Snakemake
`restart-times` retry found nothing to resume from and started over from a
fresh random seed, every time, for the whole `4h`-vs-`8.3h` cost of the run
that timed out.

`Trainer.save_checkpoint("model_resume.pt", ...)` now runs at the end of
every epoch (atomically — `_atomic_torch_save` writes a sibling `.tmp` file
and `os.replace`s it in, so a kill mid-write leaves the *previous* epoch's
file intact, never a truncated one). It carries the complete resumable
state — `history`, `patience_counter`, the adversarial head, the `ClipGrad`
buffer, per-rank RNG/DataLoader-generator state (gathered via
`distributed.gather_objects`, a collective every rank must call even though
only rank 0 writes — see the warning below), the run seed, and a recipe +
corpus fingerprint `_resume_from_checkpoint` refuses to resume across if
either changed — and is deleted the moment a run finishes cleanly
(`Trainer._finalize`). The recipe fingerprint (`_recipe_snapshot`) is scoped
to exactly what `Trainer.__init__` itself can vary — optimizer, scheduler,
loss, auxiliary-head settings — not the wider provenance `TrainConfig` also
carries (motif, seq_encoding, batch_size, sampling strategy, ...), which only
`train_model`'s fuller `cfg=None` fallback populates; a `Trainer` built
directly (a real, tested path — ~60 call sites) never sets those, so guarding
on them would refuse a legitimate direct-`Trainer` resume regardless of
whether anything that actually matters changed.

**Every `save_checkpoint` call site must be reached by every rank, or the
RNG-state gather hangs.** It is a collective, called ahead of the
`_is_main` early return specifically so every rank joins it even though only
rank 0 goes on to write. `_ensure_best_checkpoint`'s no-stored-best fallback
(reached when validation never ran, so nothing was ever "best") used to sit
behind its own `_is_main`-gated early return — meaning only rank 0 would ever
call `save_checkpoint`, and its collective would wait forever on peers that
already returned. Fixed by making the *branch decision* (`best_path.exists()`,
`self._best_model_state`) rank-invariant and gating only the actual writes on
`_is_main`; `test_two_rank_run_without_validation_does_not_hang` is the
regression test, with its own timeout since a reintroduction of this bug
hangs rather than fails.

**`model_resume.pt` is deliberately not a rule `output:`.** Snakemake deletes
every declared output of a job that fails (`restart-times` is not
`keep-incomplete`), so a rolling checkpoint filed under `model_last.pt` — or
under a new declared name — would vanish along with the run it was meant to
resume, the instant the walltime kill that necessitates it also makes the job
"failed". Its whole value is surviving that deletion. `train.smk` and
`compare_models.smk` pass `--resume {output_dir}/model_resume.pt`
unconditionally (ignored when absent, i.e. every first attempt) precisely
because it sits outside `output:` and a retry can still find it. Do not
"clean up" this asymmetry by declaring it, moving its content into
`model_last.pt`, or writing it only when `--resume` was passed — any of those
puts it back where Snakemake deletes it before the retry starts.

### CTC-CRF: a second task, and five rules that do not announce themselves

`leech.crf` maps a signal window to a *sequence* rather than a label — a CRF
over `n_base ** state_len` states whose Viterbi traceback emits one base per
move. The formulation is ONT's, introduced in bonito; the architecture is
SeqTagger's published parameters. Ported here from `escapepod_models.crf`
(rnabioco/escapepod-models#40), which now imports it from leech.

**The equivalence checks that prove this code correct live in escapepod-models**
(`scripts/ldx/analysis/verify_crf_*.py`), because they run the reference
implementation as the oracle and leech carries no dependency on it. Keep them
there, and do not "simplify" them by dropping that comparison — it is the
evidence.

**`import leech.crf` must pull only torch and numpy, and only on demand.** Not
pysam, polars, escapepod, sklearn or click — ever. escapepod-models installs
leech `--no-deps` into a conda-forge pixi environment precisely so its solver
never has to reconcile leech's POD5/BAM stack against conda's pytorch, and the
CRF path is all it needs; one convenience import at the top of `encoder.py`
turns that into an install that breaks at first use. The config path is eager
and everything else is lazy (PEP 562, as in `leech.models`), so
`from leech.crf import DEFAULT_CONFIG` costs no torch import: escapepod-models'
`ldxlib` exposes it as a module constant and is imported by two dozen scripts
that want only edit distances and panel lookups. `tests/test_crf_package.py`
fails if either property regresses.

**The model cannot emit the first `state_len` bases of its target.** They fix
the initial state and nothing else, so a `target_len` target decodes to
`target_len - state_len` bases *at any window width* — widening the signal
window recovers exactly nothing. Match decodes against `target[state_len:]`;
matching the full-length target calls the same sequence but inflates every edit
distance and compresses the confidence margin that ranking depends on. Size
targets so the sacrificial bases come from a constant prefix.

**Blank is entry 0 of each state group, and the score width is 1280.**
`score_index = state * (n_base + 1) + label`, `label == 0` meaning stay. 1024 is
the *linear layer's* width (`n_base ** (state_len + 1)`); the blank is spliced in
per state afterwards. This is the layout `escapepod-demux`'s Rust decoder
assumes — move the blank to the end of each group and every shape still lines
up while every call is wrong. Output is also **time-major** `(T, N, n_score)`,
the opposite of the boundary CNN's batch-major `[B, 2, L]` in the same stack.

**The loss runs in fp32, outside autocast, and `_UNREACHABLE` is -1e30, not
-inf.** The lattice scan accumulates over `chunk // stride` timesteps and fp16
loses the tail of that sum; autocast the encoder, where the matmuls are, and
cast back before the loss. And `logaddexp(-inf, -inf)` is `-inf` forward but
differentiates to `nan`, which poisons every upstream gradient — the loss looks
perfect and training silently does nothing. A large finite floor underflows to
zero weight against any real path while keeping the backward pass finite.

**The decode is two passes and both are load-bearing.** Log-semiring
forward/backward for per-timestep edge posteriors, then max-semiring over
`log(post + 1e-8)` for the argmax edge. A one-pass Viterbi over the raw encoder
scores is a different and worse decode, and is the obvious thing to simplify
away. The floor goes on the probability, not the log, so it cannot be folded
into the softmax.

**The manifest is the seam, and vocabulary stays on the far side of it.**
`leech.crf.manifest` takes one table — `read_id, pod5, anchor_end, target` plus
optional `label`/`group`/`batch`/`quality_score`/`quality_margin`/`split` — and
nothing about where those facts came from. Which reads belong to which barcode,
which flowcell, how a label's trustworthiness was scored: that is the producing
project's business. `target` is the **resolved sequence**; a class name may ride
along in `label` for reporting, but nothing here looks one up. escapepod-models'
extractor took a `--panel` argument purely to turn a class name into a target
string, and that one thread is what kept it tied to a single assay.

Two rules the manifest exists to enforce, both silent when broken:

- **Label quality travels as numbers, never as a `keep` boolean.** The gate is
  applied at training time so it stays sweepable — gating the ldx labels moved
  accuracy from 0.875 to 0.97, and a boolean decided at extraction would mean
  re-cutting an 8 GB corpus per threshold. `quality_coverage()` is there because
  an *unscored* read cannot pass a gate and is therefore dropped without a word:
  a partially scored table once cut a corpus from 56% to 13.5% of its reads,
  non-randomly.
- **`anchor_end` and `target` are coupled.** `check_geometry` refuses a window
  too short to hold its target rather than warning, because a short window
  trains, converges, and quietly discriminates on fewer bases than designed.
  Pass a *measured* `samples_per_base` — leech has dwell times — not a constant.

**Corpus planning is separate from extraction, and that is where the rules
are.** `crf.plan_corpus` decides which reads and which split without touching a
POD5; `crf.build_corpus` streams their signal to a memmap. Four rules, all
silent when broken: a cap only caps if every class can reach it (`per_group="auto"`
= the rarest class's *trainable* depth, test fraction reserved first); the split
is carved before capping and ranked per class **globally across batches**, since
per-`(batch, class)` ranking multiplies the cap by the batch count whenever
classes are crossed with batch; batches are **interleaved, not concatenated**,
or the whole test set comes from whichever batch sorts first and the headline
number measures batch; and sharding happens **after** planning, so each shard
keeps its share of one global split. Validated against the production ldx
manifest: 1.14M rows plan to 391,174 reads, the same count that repo's extractor
reports, with train balanced exactly across all 16 groups.

**Evaluation splits the same way the corpus does: generic here, vocabulary
there.** `crf.evaluate` decodes, matches to a reference set by edit distance and
reports per group; which classes exist and which share a flowcell belongs to
whatever defines the panel. Three rules live here because each yields a
plausible wrong number: match `target[state_len:]` and never the full-length
target (an aligner puts the forced leading deletions where they help most, which
discounts wrong references more than the right one, compressing the margin
ranking depends on); report per group and **raise** on an empty grouping, since
a null headline serializes fine and ships; and average recall per class, not
per read, or the deepest class decides the number.

`lev_vs_refs` scores one decode against the whole reference set at once. Its
vectorisation recovers the serial insertion term as `j + cummin(tmp[k] - k)` —
exact, not approximate, and asserted against the scalar implementation rather
than commented. Keep `_lev_py` under its own name: `lev` is edlib where edlib
imports, so a test written against `lev` would compare edlib with itself
precisely on the machines that have it.

The analytic forward-backward in `_analytic.py` is the loss path; the plain
scans in `loss.py` are the readable reference the tests check it against, and
the Triton kernels check against those. Keep all three — the fallback chain is
what makes a wrong kernel visible.

### The sequence encoding is decided once, from the whole corpus, and recorded

`--seq-encoding signal_kmer` (the default) needs two per-chunk fields the
corpus may not carry: the base-to-signal map and
`sequence_with_kmer_context`. When it cannot, `LeechDataset` falls back to
`base_onehot` — `(4, kmer_len)` where `signal_kmer` is `(36, signal_len)`. That
is a **different model input, not a tuning difference**, and every rule below
exists because it is one (#230).

**The decision is a count over the whole corpus, never chunk 0.**
`_signal_kmer_coverage` is one vectorised pass over the CSR offsets and the
context column on the streaming path. Chunk 0 was wrong in both directions: one
empty first row flipped an entire corpus to `base_onehot`, and a corpus whose
first row was fine encoded every *later* row that had no map from data that
isn't there — all-zero sequence channels, per chunk, nothing raised and nothing
logged. Report the affected fraction; a warning that does not say how much of
the corpus it covers is the one that gets read past.

**A corpus carries the maps for every chunk or for none, and partial coverage
raises.** None is version skew, which the fallback exists for. In between is
damage, where both answers are the same silent representation change: encoding
the uncovered rows gives them all-zero channels, and switching the whole corpus
on a few bad rows discards the encoding for every good one. Do not pick one —
`--seq-encoding base_onehot` is the caller's escape hatch, and it is explicit.

**An encoding named on the command line is not a preference to be overruled.**
`leech model train` distinguishes the two cases with click's
`get_parameter_source`: the default falls back, an explicit `--seq-encoding`
raises, and `--encoding-fallback` / `--no-encoding-fallback` overrides either
way. In code it is `LeechDataset(allow_encoding_fallback=...)`, default True,
so nothing outside training changes behaviour.

**Build the model and write the config from
`LeechDataset.effective_seq_encoding`, never from the requested value.** The
two halves have to agree: with the dataset falling back and the model built
from the request, a run dies at the first forward pass with a channel-count
`RuntimeError` naming neither the corpus nor the encoding — and for a
sequence-blind arm it does not die at all. A checkpoint that records the
request instead of what it trained on cannot be audited afterwards, which is
how this stayed invisible for four releases; and the ONNX contract below is
derived from that same config, so the lie propagates to the one artifact whose
whole purpose is to be trusted by a non-Python consumer.

### ONNX export: one exporter, and what a graph cannot carry

`leech.onnx_export` serves both the classifier arms (`leech model export
--format onnx`) and the CRF encoder (`leech.crf.export`). It exists because
`torch.export` makes a model loadable by anything with PyTorch and by nothing
else — escapepod-rs consumes ONNX and could not load a leech model at all.

**Always the dynamo exporter, opset 18.** `dynamo=False` is the obvious first
attempt and fails on these architectures with `Unsupported: ONNX export of
operator adaptive_avg_pool1d`. That is an exporter limitation, not a model
problem, but the message reads like one; `tests/test_onnx_export.py` pins the
working path so a regression to the legacy exporter says so. Re-measured on
torch 2.12 after the pool below stopped emitting an aten adaptive pool — the
reason still holds, because `torch.jit.trace` turns `.shape[-1]` into a Tensor
and takes the replacement's dynamic-length fallback straight back to the aten
op.

**But dynamo alone is not sufficient — "it exports" is a weaker claim than "a
runtime can load it", and only the second one ships.**
`charging_tcn_rna004@v0.1.0` shipped a graph no released `escpod` could load
(rnabioco/escapepod-models#96); onnxruntime loads it happily, which is exactly
why `verify_onnx` had nothing to say and the failure surfaced at integration
instead of at build time. Two independent causes, both fixed here, both
invisible to the round-trip check:

- **`adaptive_avg_pool1d` with an output size that does not divide the input**
  (390 -> 11). Dynamo open-codes it as a rank-8 `GatherND` over an
  all-constant index, which tract refuses pinned, unpinned and with
  `value_info` cleared; no post-hoc rewrite helps.
  `models.components.AdaptiveAvgPool1d` writes the same arithmetic as one
  matmul against a constant `[L_in, L_out]` segment-mean matrix, using
  PyTorch's own bin rule, in float32 outside autocast. **Do not swap
  `nn.AdaptiveAvgPool1d` back in** for a non-dividing size — one
  implementation is what keeps the registry layer, `resnet_dwell`,
  `transformer_dwell` and the `tests/reference_*` oracles bit-exact against
  each other. `signal_cnn`'s `AdaptiveAvgPool1d(1)` is deliberately left
  alone: 1 divides everything and exports as `GlobalAveragePool`.
- **`value_info`.** Dynamo writes one entry per intermediate (667 for that
  model) carrying the batch axis as the *symbol* `batch`, because that is what
  `dynamic_axes` asked for — so a consumer that pins the batch cannot unify,
  and tract dies at the first convolution. `strip_value_info` drops them and
  `export_onnx` always calls it. Nothing needs them: every runtime re-infers,
  `onnx.checker` is satisfied, and the legacy exporter never wrote any, which
  is why its graphs always loaded.

**Every export writes a contract beside the graph**, because two things a
consumer needs are invisible in it: which input is which (arity and channel
counts are visible, roles are not), and what the output means. That second
part is not one fixed claim — `describe_output` derives it from the
checkpoint's `num_out` (#357): `num_out <= 1` is leech's original single BCE
logit, not a two-class softmax, and reading it as the latter makes every call
wrong without erroring; `num_out > 1` (`loss_type: cross_entropy`) is the
opposite shape of wrong — a `(batch, num_out)` softmax, with the class order
read from `label_map` when the checkpoint has one (a multiclass checkpoint
auto-detected from raw integer labels can lack it — the contract then says
`"classes": null` and warns rather than refusing to export, since the column
order is still correct and only the names are unknown), and a calibration's
`method` named when `calibration.json` sits beside the checkpoint (applying it
to the logits before the softmax is still the consumer's job). The exported
graph's own output width is checked against `num_out` before any of this is
trusted and written. The CRF's contract adds standardisation (in neither the
config nor the checkpoint) and the emitted references (`target[state_len:]`,
computed from the `state_len` the encoder declares so no caller can pass
full-length targets by hand).

**The `signal_kmer` sequence input is not in the graph, and that is deliberate.**
It is `encode_signal_kmer` output — a scatter of the one-hot k-mer context along
the signal axis, built in the *dataset* from the base-to-signal map. Two options
were on the table: bake it into the graph as an ONNX prefix, or keep it a
documented call. **It stays a documented call**, because the scatter needs the
base-to-signal map, which comes from the move table — an ONNX prefix would still
have to take that map as an input, so it moves where the scatter happens without
removing the consumer's obligation, and it would bake `signal_kmer_context` into
the graph. The contract names the function and its parameters rather than
leaving them to be re-derived — the same choice escapepod-rs's charging bundle
makes by carrying its recipe in `metadata.json`.

**And the rule has exactly one definition, upstream.** It briefly did not:
`leech_core` held the only copy, inside a `crate-type = ["cdylib"]` Python
extension module that Rust cannot link, so a native runtime had to transcribe
it. `escapepod_signal::seq_encoding` owns it now (escapepod-rs#271 / #272), and
`rust/src/encoding.rs` is a call into it — the natural pairing, since
`escapepod_signal::mapping` *produces* the base-to-signal map this consumes.
A Rust consumer links the crate; a Python one calls `_rs_encode_signal_kmer`,
which is the same code. **Do not reimplement it on either side.**

**Verification crosses the serialization boundary.** `verify_onnx` runs
onnxruntime against torch and returns the max absolute difference, which is what
an in-process assert cannot check. The CRF encoder measures 3.58e-07 against a
float32 eps of 1.19e-07; the production classifier arms measured 4.77e-07 and
1.19e-06 (rnabioco/leech#217). It also pins onnxruntime's thread pool, whose
default affinity call fails inside any cgroup-restricted allocation and floods
stderr.

### DNA: the chemistry contract belongs to the model (issue #514)

**Chemistry is declared, verified, and then read from the model.** `data
prepare --chemistry rna004|dna-r10` is checked against the POD5 run info and the
BAM header's basecaller model; a contradiction raises, unset means direct RNA,
and data that says it is DNA raises. `rna004` reverses the signal (POD5 stores
RNA 3'->5'); `dna-r10` does not, refines against the bundled R10.4.1 table at its
dominant base (6), and orients minus-strand reads under `--strand both` (its
default). All of it is recorded in the model, and `leech predict` takes
orientation, table and strand policy from there, never from a flag: an explicit
flag can only contradict the model and be refused. `--no-reverse-signal` is
legacy.

**Standard `MM`/`ML`/`MN` only when a binary model declares a mod code**
(`model train --mod-code CODE --mod-base BASE`, recorded as `mod_code` /
`mod_canonical_base`). Without one predict writes leech's own `MP`/`lm`, never a
lone `ML`. Positions are in original read orientation; a site that cannot be
represented (deleted base, mismatch, hard clip) is skipped and counted, never
guessed. `modbase.py` is the one writer.

**The contract's `preprocessing` block is escapepod's, key for key.**
`leech.deployment.deployment_preprocessing` writes exactly `strand_policy`,
`molecule`, `sample_rate` and `refine_revision`, the optional keys escapepod
(>= 0.37.0) accepts in `waveform_model.preprocessing`. That block is
`deny_unknown_fields`, so adding a key here before escapepod accepts and
releases it breaks every bundle built from the contract; anything else
(chemistry name, table hash) goes in `provenance`. Values come from the
checkpoint's recorded config, never a CLI default, and one the config cannot
support is omitted and logged, never guessed. `leech model bundle` stores the
same block and members must agree on it; predict refuses a stored block that
disagrees with the bundle's own config, or a POD5 whose run info contradicts
the declared rate or molecule. Beside it, `geometry`/`channels` carry the windows
and rows the model reads *after* training narrowed them (`dwell_offset` is
already folded into the feature window), and `escpod_blockers` lists settings
escapepod has no key for and would mis-score in silence (`signal_context_bases`,
`mask_seq_side`, `anchor=basecall`): marked and warned, never put in
`preprocessing` (issue #561). A model recording neither chemistry nor molecule
is legacy direct RNA, and a contradiction there only warns.

### The label-divergence guard (issue #402)

Where two classes differ by library chemistry (adapters that share a common arm,
then diverge), the sequence past the divergence is the label. `--label-divergence-position`
(`leech.leakage`) makes `data prepare` refuse a window that stores it. Rules that
do not announce themselves:

- **The declaration is motif-start-relative, never focus-relative, and never
  hardcoded.** `P` is 0-based from the first base of `--motif`; leech derives
  `D = P - motif_offset`. A focus-relative number silently shifts by one base
  between offset 2 and 3. `P` is a property of the library, declared per
  experiment -- no default, none in the shipped config, none in code.
- **Reach is a table, and the boundary is exclusive.** `features` = resolved
  `feature_end` (always via `resolve_feature_window`, never the raw flag);
  `kmer_*` channels = `feature_end + L`; raw signal = `R` exactly for
  `--signal-context-bases`, `ceil(theta + R / s) - 1` for sample windows;
  `signal_residual` = signal `+ L`; `sequence` = `kmer_context`;
  `sequence_with_kmer_context` = signal `+ 4`. A present input reaching `D`
  refuses; `D - 1` passes. `tests/test_label_divergence.py` iterates the pinned
  examples.
- **`L` is read from the refiner's k-mer table (`kmer_len - 1 - center_idx`),
  never hardcoded.** The expected level at a base is a function of the 9-mer
  around it, so those channels carry identity `L` bases past the base they
  describe. Without a refiner there are no `kmer_*` channels and no residual.
- **`--mask-seq-side right` discounts only the sequence branches.** The k-mer
  feature channels and the residual are computed from the same reference slice
  and keep their reach.
- **The check lives in `handle_prepare`, before reference loading**, next to the
  negative-`signal_context_bases` guard, so Snakemake and notebook callers that
  bypass click get it. `leech.leakage` must stay torch-free: the Snakefile imports
  it at parse time and runs the same function as a DAG-build pre-flight
  (`check_label_divergence_config`), which is why the context-grid parser moved to
  `leech.context_grid` (`leech.gridsearch` imports torch).
- **The verdict travels as data.** `prepare_config.json["label_divergence"]` ->
  `data merge` (`merge_blocks`: disagreement or declared-with-undeclared raises)
  -> `config.json` -> `metrics["leakage"]`. Absent means `undeclared`, and the
  summary tables say so explicitly rather than leaving a blank.
- Guards what `prepare` stores only; it does not audit an existing corpus, and
  sample windows are bounded by a rate floor (24 samples/base), not measured per chunk.

### Key Classes and Functions

**`MoveTable` (features.py)**
- Parses move table from BAM `mv` tag
- `to_seq_to_sig_map()`: converts moves to base→signal index mapping
- Core data structure for dwell time computation

**`BamReader` (io/bam_reader.py)**
- Reads BAM files and extracts alignment information
- Handles move table tags and quality filtering
- Coordinates with POD5Reader for signal extraction

**`POD5Reader` (io/pod5_reader.py)**
- Reads raw signal from POD5 files
- Maps read IDs from BAM to POD5 signal data

**`ChunkExtractor` (chunking/extractor.py)**
- Extracts training chunks centered on motifs
- Handles signal/sequence/feature context windows
- Creates chunk dictionaries with all features aligned

**`MotifSearcher` (io/motif_search.py)**
- Searches for motifs in reference or basecalled sequences
- Maps motif positions from reference to query coordinates using CIGAR
- Filters reads with indels in motif regions (optional)

**Config-driven models (`models/nn.py`, `models/configs/*.toml`)**
- `models/nn.py` is a bonito-style layer registry: `register`, `to_dict`,
  `from_dict`, plus `Serial`, `Stack`, `Parallel` and `Graph`.
- `Graph` is the multi-branch container: nodes are installed as *direct*
  attributes of the root module, so a TOML-declared architecture has the same
  `state_dict()` keys as the hand-written class it replaced.
- TOML values may be expressions: `"${lstm_hidden * 2}"`, `"${DEFAULT_KMER_LEN}"`.
  A node may be conditional (`when = "${has_features}"`), which is how one
  config serves several registry names via `[[variants]]`.
- Nodes execute in declaration order. When module-construction order must
  differ from dataflow order (as for the TCN Motor / DwellAttn variants, whose
  classes appended layers after their parent's head), declare an explicit
  `build_order` — it fixes the `state_dict()` key order and the seeded-init
  RNG order without changing execution.
- The ConvLSTM and TCN families (22 of 29 registry names) are declared this way;
  `kind = "graph"` is the only config kind.
- Adding a normalization/pooling variant should be a `[[variants]]` entry, not
  a new class.

**`ConvLSTMDwell` (models/configs/conv_lstm.toml)**
- PyTorch model with three branches:
  - Signal branch: Conv1d on raw signal
  - Sequence branch: Conv1d on one-hot encoded k-mers (or signal_kmer encoding)
  - Feature branch: Conv1d on dwell+level features (NEW vs. Remora)
- Branches merge → BiLSTM → FC output
- Compare with `ConvLSTMBase` (no dwell features) to measure impact

**Remora-compatible models** (`models/conv_lstm_remora.py`)
- `ConvLSTMRemora`: Remora-compatible architecture with dwell features
- `ConvLSTMRemoraBase`: Remora-compatible architecture without dwell features
- `RemoraModelWrapper` (`models/remora_compat.py`): Wraps Remora models for leech inference

**Model bundling** (`bundling.py`)
- Bundle multiple trained models into a single versioned .pt file
- Supports pairwise and one-vs-all aggregation modes
- Provenance tracking: motif, motif_offset, base_justify stored per model

**`PlattScaling` / `calibrate_model()` (calibration.py)**
- Post-hoc Platt scaling for probability calibration
- Fits two parameters (a, b) per model: sigmoid(a*logit + b)
- Essential for one-vs-all bundles with different positive-class rates

### Module Organization

```
src/leech/           # Main package source
├── cli.py           # Command-line interface (rich-click based)
├── cli_config.py    # Rich-click styling configuration
├── cli_options.py   # Shared option decorators for CLI commands
├── commands/        # CLI command handlers
│   ├── prepare.py   # Prepare command implementation
│   ├── merge_split.py  # Merge-and-split command
│   ├── train.py     # Train command handler
│   ├── bundle.py    # Bundle, bundle-info, export handlers
│   ├── calibrate.py # Platt scaling calibration handler
│   ├── eval.py      # Test command handler
│   ├── optimize.py  # Grid search optimization handler
│   ├── predict.py   # Inference/predict handler
│   ├── benchmark.py # Training-step benchmark handler
│   ├── release_model.py  # model release/list/fetch handlers
│   └── train_crf.py # CTC-CRF train-crf handler
├── confounds.py     # Confound mappings for adversarial training
├── modbase.py       # Standard SAM MM/ML/MN writer for models that declare a mod code (torch-free)
├── leakage.py       # Label-divergence guard: reach table, prepare check, pipeline pre-flight (torch-free)
├── context_grid.py  # Context-grid parsing shared with gridsearch (torch-free)
├── io/              # Input/output operations
│   ├── bam_reader.py    # BAM file reading
│   ├── pod5_reader.py   # POD5 signal reading
│   ├── motif_search.py  # Motif searching in sequences
│   ├── reference.py     # Reference sequence handling
│   └── tsv_writer.py   # TSV prediction output writer
├── preparation/     # Data preparation orchestration
│   ├── orchestrator.py  # Main preparation logic
│   ├── parallel.py      # Parallel processing
│   ├── reader.py        # Read iteration
│   └── encoding.py      # Sequence encoding
├── chunking/        # Training chunk extraction
│   ├── extractor.py     # Chunk extraction logic
│   ├── serialization.py # Save/load chunks
│   └── table.py         # Per-chunk metadata as columns (ChunkTable)
├── splitting/       # Data splitting
│   └── splitter.py  # Train/val/test split
├── release/         # `leech model release/list/fetch` (GitHub Releases)
│   ├── spec.py          # ReleaseSpec: YAML model-release specification
│   ├── notes.py         # Release-note rendering
│   └── github.py        # gh CLI wrapper
├── crf/             # CTC-CRF sequence models (torch + numpy ONLY)
│   ├── encoder.py       # CrfEncoder: signal -> transition scores
│   ├── loss.py          # CtcCrfLoss + the readable reference scans
│   ├── _analytic.py     # Analytic forward-backward (autograd Functions)
│   ├── _triton.py       # Optional CUDA lattice kernels
│   ├── decode.py        # Two-pass Viterbi -> sequences
│   ├── config.py        # Architecture TOML reader
│   ├── manifest.py      # Per-read manifest: corpus vocabulary <-> signal contract
│   ├── corpus.py        # plan_corpus/build_corpus: which reads/split, then signal
│   ├── training.py      # CrfTrainer: train a CTC-CRF model on a corpus
│   ├── evaluate.py      # crf.evaluate: decode, edit-distance match, per-group recall
│   ├── export.py        # ONNX export of the CRF encoder (decode stays off-graph)
│   ├── _flags.py        # LEECH_* / ESCAPEPOD_* switches
│   └── configs/         # Packaged crf_ctc.toml (the shipped geometry)
├── features.py      # MoveTable, dwell times, signal levels, normalization
├── dataset.py       # PyTorch Dataset classes, collate_fn, DataLoader sizing
├── training.py      # Training loop with Trainer class
├── evaluation.py    # Model evaluation and testing
├── inference/       # Inference engine (multi-model, Remora compat)
│   ├── single.py        # Single-model inference
│   ├── bundle.py        # Bundled multi-model inference
│   ├── aggregation.py   # Pairwise / one-vs-all vote aggregation
│   └── helpers.py       # Shared inference helpers
├── gridsearch.py    # Grid search for chunk context optimization
├── bundling.py      # Bundle models into one versioned .pt
├── model_loading.py # Checkpoint loading, seeding
├── model_export.py  # TorchScript / torch.export packaging
├── onnx_export.py   # ONNX export (dynamo, opset 18) shared by classifiers and CRF
├── seeding.py       # setup_random_seed, torch-free at import time
├── metrics.py       # Metric computation, printing, serialization
├── profiling.py     # Per-phase step timing for `model benchmark`
├── losses.py        # Loss function implementations (BCE, focal, cross-entropy)
├── calibration.py   # Post-hoc Platt scaling for model calibration
├── signal_refine.py # Signal map refinement via kmer level tables
├── _rust_accel.py   # Rust acceleration wrapper for vectorized operations
├── distributed.py   # DDP ranks, sharded samplers, collectives (`--gpus N`)
├── configs.py       # Dataclass-based configuration management
├── constants.py     # Project-wide constants and defaults
├── logging_config.py  # Logging setup
├── data/            # Packaged ONT kmer level tables (RNA004, R10.4.1 DNA) + MPL-2.0 notice
└── models/          # Model architectures
    ├── __init__.py            # Model registry and get_model()
    ├── nn.py                  # Layer registry + composition primitives
    ├── config_loader.py       # TOML -> model class (torch-free discovery)
    ├── configs/               # TOML-declared architectures
    │   ├── conv_lstm.toml         # ConvLSTMBase/BN, ConvLSTMDwell/BN
    │   ├── conv_lstm_attn.toml    # the six *Attn variants
    │   ├── tcn_dwell.toml         # TCNDwell + GN/LN
    │   ├── tcn_dwell_residual.toml        # TCNDwellResidual + GN/LN
    │   ├── tcn_dwell_split_residual.toml  # TCNDwellSplitResidual + LN
    │   ├── tcn_dwell_residual_motor.toml  # + motor-region pooling
    │   └── tcn_dwell_residual_dwell_attn.toml  # + dwell-only cross-attention
    ├── components.py          # Reusable components (conv branches, TCN blocks)
    ├── inference_wrapper.py   # Inference wrapper pattern
    ├── conv_lstm_remora.py    # ConvLSTMRemora / ConvLSTMRemoraBase
    ├── transformer_dwell.py   # TransformerDwell architecture
    ├── resnet_dwell.py        # ResNetDwell architecture
    ├── conv_only.py           # ConvOnly architecture
    ├── signal_cnn.py          # SignalCNN (signal-only classifier)
    └── remora_compat.py       # RemoraModelWrapper for Remora model inference

tests/               # pytest tests
```

## Implementation Details

### Feature Engineering
- **Dwell times**: Number of signal samples per base, computed from move table using `np.diff(seq_to_sig_map)`
- **Dwell offset**: Tunable motor-sensor offset (`dwell_offset` param) for correcting the physical delay between motor and pore
- **Base justification**: Controls signal chunk centering relative to the focus base (`start`, `center`, `end`)
- **Signal normalization**: Median-MAD (default) is robust to outliers; z-score, quantile, and pa_scaling (physics-aware) methods available
- **Signal map refinement**: Optional kmer-level-table-based refinement of base boundaries (`--refine-signal-map`, `--kmer-table`)
- **Signal orientation**: declared with `--chemistry`: `rna004` reverses the signal (POD5 stores RNA 3'→5'); `dna-r10` does not, refines against the bundled R10.4.1 table at its dominant base, and orients minus-strand reads under `--strand both`. Recorded in the model, which is where `leech predict` reads it; `--no-reverse-signal` is legacy. See "DNA: the chemistry contract belongs to the model"
- **Base-defined signal window**: `--signal-context-bases L R` cuts the window at base-to-signal map offsets rather than a fixed sample count, so reads at different translocation speeds cover the same bases of context; padded/centre-cropped to `--signal-len`. Mutually exclusive with `--signal-context`; both the prepare and predict Rust pipelines implement it (issue #278, #341), resolving the per-chunk window through the same shared `resolve_signal_context_bases` (`rust/src/inference_pipeline/types.rs`)
- **Sequence masking**: `--mask-seq-side left|right` blanks sequence-branch characters strictly on that side of the focus base (never the focus base itself), so a feature+signal model can't read tRNA-body identity through bases upstream of a 3'-end motif. Python-only extraction; carried into model config and reapplied automatically at predict time
- **Sequence encoding**: `base_onehot` (default 4-channel) or `signal_kmer` (36-dimensional signal-level kmers)
- **Feature concatenation**: Models expect 3 inputs: (signal, sequence, features) where features combines dwell and signal statistics

### Platt Scaling and Balance-Groups
- **Platt scaling** (`calibration.py`): Post-hoc calibration fitting `sigmoid(a*logit + b)` on validation data. Essential for one-vs-all bundles where models trained with different positive-class rates must produce comparable probabilities for argmax aggregation.
- **Balance-groups sampling**: When `--balance-groups` is enabled, training balances sampling across `source_group` labels (tracked per chunk) so each group contributes equally per epoch. Prevents dominant groups from biasing the model.
- **K-fold cross-validation**: `leech data merge --k-fold K` creates K stratified read-level splits for cross-validation. Bundle discovery auto-selects the best fold by validation F1 when k-fold directories are present.

### Move Table Format
The BAM `mv` tag format:
- First element: stride (basecaller downsampling factor, typically 5)
- Remaining elements: binary array where 1 = new base, 0 = same base
- Convert to signal indices: `signal_idx = move_position * stride + trim_offset` (Remora convention)
- Final entry is `num_samples` (from `ns` tag)

### Training Data Structure
Training chunks are dictionaries:
```python
{
    'signal': np.ndarray,      # Raw signal chunk [signal_len]
    'sequence': str,           # K-mer context sequence
    'dwell': np.ndarray,       # Per-base dwell times [kmer_len]
    'features': np.ndarray,    # Stacked features [num_features, kmer_len]
    'label': int,              # 0=uncharged, 1=charged
    'read_id': str,
    'base_idx': int,
    'source_group': str,       # Source group label (e.g., amino acid identity)
    'junction_indel': int,     # CIGAR-measured indel at the motif junction (0 = exact); issue #282
    'junction_mapped': bool,   # Whether the motif junction mapped to the reference at all
}
```
`junction_indel`/`junction_mapped` are always populated (no-motif/all-bases
mode carries the `MotifMatch` defaults `0`/`False`); serialized as the npz
columns `junction_indels`/`junction_mappeds` (`chunking/table.py`). `sequence`
and `sequence_with_kmer_context` have `N` in place of the real base wherever
`--mask-seq-side` blanked it (never at `base_idx` itself).

### Snakemake Integration
The Snakemake workflow is included in this repository under `pipeline/`. It provides production-ready pipelines for:
- Charged vs uncharged tRNA classification
- Pairwise amino acid classification
- Grid search optimization
- Model comparison across architectures
- HPC cluster integration (SLURM/LSF)

The workflow is designed to integrate with the leech CLI commands and supports both local and cluster execution.

## Important Constraints

1. **Move table requirement**: BAM files MUST have `mv` and `ns` tags (from dorado/guppy basecaller)
2. **Read ID matching**: POD5 read IDs must match BAM query names exactly
3. **Motif-based extraction**: Training focuses on specific motifs (e.g., "CCAGGC" for tRNA); motif_offset specifies the focus base within the motif
   - **Reference-based search (default)**: Searches for motif in reference sequence, maps to query via CIGAR. Avoids bias from basecalling errors at modification sites.
   - **Basecalled search**: Searches in basecalled sequence (backward compatible). Use `--motif-reference bam` to enable.
4. **Anchor modes**: `reference` (default) anchors chunks to reference coordinates via CIGAR (matches Remora `--reference-anchored` behavior); `basecall` anchors to basecalled coordinates
5. **Reference sequences**: For reference-based motif search, BAM must contain @SQ sequences in header OR provide `--reference-fasta` path
6. **Chemistry**: declare `--chemistry rna004|dna-r10` at `data prepare`. It is verified against the POD5 run info and BAM header. Unset means direct RNA, and data that says it is DNA raises. Predict takes orientation from the model, never from a flag
7. **Edge handling**: Chunks require sufficient context (default: 225 samples left/right for signal -- `DEFAULT_SIGNAL_CONTEXT` in `constants.py`, not 200 -- 5 bases for k-mer)
8. **Feature alignment**: All three model inputs (signal, sequence, features) must be temporally aligned after convolution layers

## Dependencies

- **PyTorch** (2.5+): Neural network training
- **pod5** (0.3+): Reading ONT POD5 format
- **pysam** (0.22+): BAM file parsing
- **rich-click**: CLI framework (click + rich formatting)
- **polars**: Fast dataframe operations
- **numpy/scipy/scikit-learn** (1.5+): Numerical operations and ML utilities
- **pydantic**: Config validation
- **ruff**: Linting and formatting (replaces black/flake8)
- **ty**: Type checking (replaces mypy)

## Current Status

The codebase is feature-complete (v0.18.0):
- ✓ Feature extraction with dwell offset tuning and signal map refinement
- ✓ 29 model architectures: ConvLSTM (Base/Dwell × BN/GN/LN/Attn), TCN (Dwell/DwellGN/DwellLN/DwellResidual/DwellResidualGN/DwellResidualLN/DwellResidualMotor/DwellResidualDwellAttn/DwellSplitResidual/DwellSplitResidualLN), Transformer (Dwell/DwellResidual), ResNet, ConvOnly, SignalCNN
- ✓ Config-driven model layer: bonito-style layer registry (`models/nn.py`) + TOML architecture declarations (`models/configs/`)
- ✓ CLI organized into 4 command groups: `data` (prepare, merge), `model` (train, train-crf, optimize, bundle, bundle-info, calibrate, export), `eval` (test), `predict`
- ✓ Training with focal loss, cross-layer augmentation (time mask, shift, feature noise), cosine annealing, gradient clipping, adversarial training, CL regression
- ✓ Grid search with range syntax, parallel execution, dwell offset tuning
- ✓ Model bundling for multi-model pairwise deployment
- ✓ Inference engine with leech and Remora model auto-detection
- ✓ Parallel data preparation and parallel inference
- ✓ Reference-anchored mode matching Remora convention
- ✓ Rust acceleration via escapepod-rs for 10x faster inference
- ✓ Snakemake workflow for production pipelines
- ✓ Platt scaling and multiclass temperature scaling for model calibration
- ✓ Balance-groups sampling for equal source group contribution
- ✓ K-fold cross-validation with read-level stratification
- ✓ TorchScript export for standalone model deployment
- ✓ TSV prediction output for downstream analysis
- ✓ `--signal-context` CLI option for asymmetric signal windows
- ✓ `--min-confidence` / `--min-margin` predict thresholds
- ✓ Cross-layer augmentation (time mask, shift, feature noise)
- ✓ Auto-read anchor and reference_fasta from model config at predict time
- ✓ `--backend auto|rust|python` on predict; `auto` falls back to Python (with a
  warning) for options the Rust pipeline cannot honor, `rust` raises instead
- ✓ `--no-require-query-mapping` for modifications that mis-call the motif
- ✓ Process-global POD5 reader cache in Rust (`rust/src/pod5_cache.rs`) and
  concurrent batch dispatch on both prepare backends
- ✓ Chunk-set parity between the prepare backends, one shared
  `find_focus_bases`, and a logged read yield on both
- ✓ Identical `signal_kmer` encodings across backends (shared
  `escapepod_signal::chunk::signal_kmer_inputs`)
- ✓ Field-by-field backend parity enforced in CI (`tests/test_backend_parity.py`)
- ✓ One extraction-sequence rule (`chunking.extraction_sequence`) shared by
  prepare and predict; `base_justify`, `dwell_offset` and
  `require_query_mapping` reach the Rust inference path
- ✓ One DataLoader worker rule (`dataset.resolve_dataloader_workers`) for
  training, validation and eval: auto on GPU (capped by the job's CPU
  allocation), serial on CPU, never workers inside a daemonic pool worker;
  `eval test` takes `--num-workers`
- ✓ Single-node multi-GPU training (`leech model train --gpus N`): DDP with
  global-batch splitting, sharded weighted sampling, `no_sync` accumulation,
  distributed validation, and single-GPU-identical checkpoint keys. Measured
  2.25x end to end at `--gpus 4` on the production charging corpus
- ✓ Daily check that the two escapepod pins agree
  (`.github/workflows/escapepod-sync.yml`), opening the matching bump when
  dependabot moves the crate without the PyPI package
- ✓ CTC-CRF sequence models (`leech.crf`): encoder, training objective with an
  analytic forward-backward, optional Triton lattice kernels, and the two-pass
  Viterbi decode — ported from escapepod-models, torch + numpy only. Plus the
  manifest seam, the corpus builder (`plan_corpus`/`build_corpus`), the trainer
  (`CrfTrainer`, `leech model train-crf`), the ONNX export, and the generic half
  of evaluation (`crf.evaluate`: decode, edit-distance matching, per-group
  balanced recall). Panels and reporting buckets stay with whatever defines
  them.
- ✓ ONNX export for the classifier arms and the CRF encoder
  (`leech model export --format onnx`, `leech.crf.export`), dynamo exporter at
  opset 18, each with a contract sidecar and a round-trip check against torch
- ✓ Exported graphs load in a non-PyTorch runtime: matmul-based
  `AdaptiveAvgPool1d` (no rank-8 `GatherND`) and `strip_value_info` on every
  export — neither is visible to `verify_onnx`
- ✓ `--signal-context-bases L R` for a base-defined (rather than
  sample-defined) signal window, resolved and padded/centre-cropped to
  `--signal-len` -- implemented in both Rust pipelines (prepare since #278,
  predict since #341) via one shared `resolve_signal_context_bases`;
  `--mask-seq-side left|right` to blank sequence-branch identity on one side
  of the focus base remains Python-only at both prepare and predict, since
  Rust has no implementation of the masking itself
- ✓ `junction_indel`/`junction_mapped` recorded on every chunk (both prepare
  backends); `--sample-weight-field` generalizes `--balance-groups` to any
  chunk metadata field, `leech predict --abstain-on-junction-indel` applies
  `--min-margin` only to disrupted-junction reads, and `leech eval test`
  reports junction-stratified metrics automatically when the field is present
- ✓ `--loss noise_corrected_bce` with `--label-noise-rate group=rate[,...]`
  for known, per-`source_group` label noise (Patrini et al. forward
  correction); `--focal-neg-gamma` for an asymmetric focal loss
- ✓ `--checkpoint-metric`/`model optimize --selection-metric` accept
  `tpr_at_fpr:<f>` and `callable_at_precision:<p>` alongside
  `auto`/`val_acc`/`val_f1`/`val_auc`, for selecting a checkpoint in a
  low-FPR operating regime (binary tasks only)
- ✓ `--augment-time-stretch MIN,MAX` resamples each chunk's signal window by a
  per-sample factor for speed invariance, scaling the base-to-signal map and
  dwell-derived feature channels to match; `--strict-window` raises (instead
  of the default one-warning-per-dataset) when a requested crop window
  zero-pads past the stored chunk
- ✓ Optional per-channel feature standardization (`--standardize-features`)
  and symmetric (non-causal) TCN padding (`--model-config '{"causal": false}'`)
  for training stability
- ✓ `ReadInfo` accepts either `CL` or lowercase `cl` for the charging-level
  BAM tag (preferring `CL` when both are present), so a renamed tag no longer
  silently zeroes `--cl-regression` gradients
- ✓ Interrupt-safe `--resume`: an atomically-written, per-epoch
  `model_resume.pt` (undeclared in the Snakemake rules on purpose, see
  "Interrupt-safe resume") carries the full resumable state -- history,
  early-stopping patience, the adversarial head, the `ClipGrad` buffer,
  per-rank RNG state, the run seed -- and a recipe/corpus fingerprint
  `--resume` refuses to cross, so a SLURM walltime kill recovers on retry
  instead of restarting from a fresh seed
- ✓ First-class R10.4.1 DNA training (issue #514): `--chemistry dna-r10`
  verified against the data, both strands oriented, refinement against the
  bundled DNA table at its dominant base, genome-scale focus selection
  (IUPAC motifs, `--focus-positions`, `--max-chunks-per-read`), the contract
  carried through merge/train/predict, standard `MM`/`ML`/`MN` for a declared
  mod code, and the escapepod `preprocessing` block in every export and
  bundle. Validated on fixtures only: real 5 kHz R10.4.1 training and
  accuracy (#514 V1-V8) are still open

All core functionality is implemented and ready for use.

## Git Conventions

- Do not add `Co-Authored-By` lines to commit messages.
