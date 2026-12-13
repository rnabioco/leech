# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

New entries are no longer added to this file by hand — see
[`changelog.d/README.md`](changelog.d/README.md).

<!-- towncrier release notes start -->

## [0.18.0] - 2026-12-12

### Added

- **`--chemistry {rna004,dna-r10,custom}` for `data prepare`** sets signal reversal, refinement and the level table together. Without it the historical direct-RNA defaults still apply (output unchanged) but a warning says they are being assumed; `dna-r10` and `custom` raise instead of falling back to the bundled RNA004 table when refinement has no `--kmer-table`. Contradictory flags are refused, the choice is recorded in `prepare_config.json`, and the pipeline takes a `chemistry` config key on all four prepare rules. ((#148))
- **Label-divergence guard for `data prepare` and the pipeline.** `--label-divergence-position P` (0-based from the first base of `--motif`) declares where the label-defining sequence starts; leech derives the focus-relative `D = P - --motif-offset` and refuses, before any read is opened, a window in which any stored input (features, k-mer feature channels, raw signal, signal residual, sequence) can reach `+D`, unless `--allow-window-past-divergence` is given. The verdict is recorded in `prepare_config.json`, carried through `data merge` (which refuses disagreeing or half-declared inputs) into the model's `config.json` and `eval test`'s `metrics["leakage"]`. The pipeline requires `label_divergence_position` (null accepted), checks it at DAG build, forwards it from all four `data prepare` rules, and surfaces `leakage_status` in its summary tables. ((#402))
- **Per-read `label_quality` with a train-time gate and a noise diagnostic.** `leech data prepare --label-quality-table PATH` (TSV/CSV, optionally gzipped, or Parquet with `read_id`, `label_quality`) stamps scores into the optional `label_qualities` corpus member, `leech model train --min-label-quality Q` gates the train set only, and raises when the corpus is unscored or partly scored. Binary `eval test` adds `label_noise_diagnostic`, a per-`source_group` mixture-model estimate of implied label flip rates. Corpora written now always carry `label_qualities`, so merging one with an older corpus raises on the member mismatch. ((#473))
- **Seed logit-average ensembles and paired-seed ablation SD.** `create_seed_ensemble_bundle`, `load_seed_ensemble` and `LogitAverageEnsemble` bundle same-task seeds (identical `label_map`, at least two members) and average their logits; there is no CLI command or predict wiring yet. The ablation aggregate reports `<metric>_paired_diff_mean/_sd` and `n_paired_seeds`, and the default ablation seeds go from 3 to 6. ((#474))
- **`leech data merge --split-from DIR`** reuses the read-level split in `DIR/{train,val,test}.npz` so arms compare on identical read sets. Reads absent from `DIR` are dropped and counted per input, `merge_provenance.json` records the source, and it raises if a read sits in two splits or none of the inputs' reads are listed. Refused with `--k-fold`, `--comparison-spec`, `--split-by` and `--holdout-run`. ((#511))
- **`dwell_rel` opt-in feature channel and a dwell-confound ablation.** `dwell_rel = dwell / (read median dwell + 1e-6)` is available via `--feature-channels` (and `all`) but is not in the defaults, so existing corpora and models are unchanged. `python -m leech.dwell_baseline` fits a logistic regression on log read-median dwell as a confound baseline, and the pipeline ablation gains `dwell_confound` arms and a `time_stretch` hook. ((#512))
- **`leech data prepare --kmer-center-idx`: the k-mer center index is resolved once, in Python, and handed to both backends as a non-negative integer.** The default (unset) is the midpoint, `k // 2` (4 for a 9-mer), so rna004 corpora are unchanged; a table whose levels sit elsewhere (the DNA fixture's dominant base is 6) can now say so explicitly, and the resolved value is what `prepare_config.json` records. A level table that is not a full table (`4**k` entries) is refused instead of silently defaulting the missing k-mers, an out-of-range index raises, and a negative value is read only from legacy sidecars. The label-divergence guard's lookahead follows the declared center (`k - 1 - center`). ((#514))

### Changed

- **`--cl-regression` warns that the `CL`/`cl` BAM tag may be a prior classifier's output**, in which case the regression head is a distillation of that classifier. No behaviour change. ((#470))
- **`leech predict` reports every motif site per read in bundle and multiclass output.** Bundle inference no longer caps a read to one chunk, `--positions-per-read` limits it (default all sites, lowest position first), and the TSV gains one row per site and a `position` column after `ref_name`. In BAM output the scalar tags still describe the first site, and reads with more than one site also get `sp`, `sa` and `sc`. Downstream parsers of the TSV see more rows and a new column. ((#471))
- **Raised dependency floors to what the lock resolves:** `torch>=2.15`, `numpy>=2.5`, and `escapepod>=0.36.0` (see the refinement-frame entry below). Python 3.13 and 3.14 are now tested as non-blocking canaries; 3.12 remains the supported baseline. ((#492))
- **`leech.cli` is now a package** (`_common`, `_data`, `_model`, `_eval`, `_predict`) instead of a 2.3k-line module. Options, defaults and `--help` output are unchanged, and `leech.cli:main`, `from leech.cli import ...` and `python -m leech.cli` keep working. ((#513))
- **`data merge` raises when corpora disagree on the data contract.** `reverse_signal`, signal normalisation, anchor, `refine_signal_map`, refinement scale iterations and half-bandwidth, the resolved k-mer center index and the level-table hash were a logged warning (and, for the last four, not compared at all) with the first input's values kept; they now raise, naming both values. An input with no `prepare_config.json` counts as legacy direct RNA instead of being skipped, a legacy `-1` center resolves to the 9-mer midpoint, and an unknown table hash is unverified rather than a mismatch. `model train` records the `chemistry` name in `config.json` and refuses a `--feature-channels` selection that needs level channels (`kmer_*`) on a corpus prepared without a level table. ((#514))
- **A declared `--chemistry` is verified against the data, and DNA data with no `--chemistry` raises.** `data prepare` now reads the POD5 run info (sequencing kit, sample rate, experiment type) and the BAM header's basecaller model and compares them with the declared chemistry (new `leech.chemistry.REGISTRY`, `leech.io.run_info`): a contradiction (`--chemistry rna004` on an R10 library, an R9.4.1 model under `dna-r10`, an off-spec sample rate or kit) raises, absent metadata is recorded as `unverified`, and the result is written to `prepare_config.json` as `chemistry_verification`. Data that says DNA with no `--chemistry` used to get reversed signal and the RNA004 table silently (#148); it now raises and names `--chemistry dna-r10`. `--chemistry custom` opts out. The pipeline's chemistry-name check reads the same registry. ((#514))
- **Bumped the `escapepod` pins to v0.36.0, which changes the signal-map refinement frame.** The banded refinement DP used to slide the whole base-to-signal map toward the read start (escapepod-rs#546) and pulled boundaries toward the read's median dwell; both are fixed, so every refined boundary, dwell and level-derived feature differs from earlier releases. **Corpora prepared, and models trained, before this bump must be re-prepared and retrained**; they are not comparable. New `prepare_config.json` / `config.json` record `refine_revision` (`current`) and `escapepod_version`; a sidecar without the record is the legacy frame, `data merge` refuses to mix the two, and `predict` warns when a model was trained on the legacy frame. The Rust backend sets `RefineRevision::Current` explicitly. `tests/test_refinement_registration.py` no longer carries the #546 xfails. ((#514))
- **Translocation-rate bounds are per chemistry and checked against the data (can refuse existing runs).** RNA004's 24 samples/base floor (the label-divergence guard) and 36 samples/base ceiling (the default `--signal-len` of `--signal-context-bases`) are no longer applied to everything: DNA (`--chemistry dna-r10`, ~11 samples/base at 4-5 kHz) has no measured bound, so a sample-defined window with `--label-divergence-position` needs an explicit `--min-samples-per-base` (or `--signal-context-bases`, which is exact), and `--signal-context-bases` without `--signal-len` needs `--max-samples-per-base`. No `--chemistry` and `rna004` keep 24/36. `data prepare` now measures samples/base (`ns` over read length, first 1000 reads), records it in `prepare_config.json["samples_per_base"]` with the bounds used, and raises when the data runs faster than the floor the guard relied on, so an RNA run that uses a sample-defined window with a declared `--label-divergence-position` and whose reads translocate faster than the floor (under 24 samples/base) is now refused where it used to pass. `--chemistry custom` no longer inherits the RNA ceiling, so `--chemistry custom` with `--signal-context-bases` and no `--signal-len` raises unless `--max-samples-per-base` is given. ((#514))

### Fixed

- **Motif indel tolerance scales with motif length.** The length tolerance for indel-bearing motifs (previously fixed at 3 bp) and the `allow_edge_indels` core region (previously `min(3, len // 2)`) now default to `max(1, len // 2)` and `len // 2`, identical for 6-7 bp tRNA motifs. `ReferenceMotifSearcher` takes `max_length_delta` / `edge_tolerance` overrides. ((#146))
- **`leech predict` stacks `signal_residual` only when the model asks for it** (`signal_in_channels`), and a config error in a worker is re-raised instead of warned per read. Zero predictions from non-empty input now gives one summary warning. ((#457))
- **`leech predict --backend` is honored before `--workers`, and `--backend python` disables every Rust call**, including per-base statistics and signal-kmer encoding. `--backend rust` that cannot be honored raises instead of falling into the Python process pool. ((#472))
- **`summary.json` records whether training completed**, so a finished run can be told from an interrupted one. ((#477))
- **Binary `ML` scores are rounded like the multiclass writer**, and the quick-start documents which BAM records `predict` does not copy to its output. The five `_orig_mod.` prefix-stripping copies are one `strip_compile_prefix` helper. ((#501))
- **Checkpoints of models taking `**kwargs` keep their config.** `_instantiate_model` dropped every config kwarg for such models, so a non-default `num_out` was rebuilt as a 2-output model (`ConvLSTMRemoraBase`, `SignalCNN`). ((#502))
- **`leech predict` torch.compile no longer recompiles on short tail batches.** The compiled forward zero-pads a short final batch to `batch_size` and slices the output, CL-regression bundles compile with the representation hook (`mode="default"`), and predict has its own compile threshold (`PREDICT_COMPILE_MIN_SAMPLES`, 2M samples) separate from the one `eval test` uses. GPU speedup is not benchmarked in this release. ((#503))
- **Adversarial and CL-regression training raise if representation capture fails.** `_adversarial_loss` and `_cl_regression_loss` used to return 0.0 (the adversarial path returned the labels as the loss) when the captured representation was missing, so the auxiliary head trained on nothing without any error. ((#504))
- **`kmer_context` is honored in the focus-base edge guards and the feature-window fallback.** `find_focus_bases` and the focus-map clip used a hardcoded 5, and the serialization fallback a hardcoded `-5/5`; behaviour at the default `kmer_context=5` is unchanged. ((#505))
- **`leech predict` logs how many BAM records were dropped at read time** (unmapped, secondary, supplementary, below `--min-mapq`, missing `mv`/`ns`) via `BamFilterStats`; dropped records are still not written to the output BAM. `--recover-softclip-signal` help now says it forces the Python backend at any worker count, and the duplicated multiclass ECE in `evaluation.py` is now the one in `calibration.py`. ((#509))
- **Reverse-strand alignments and split reads are excluded and counted, on prepare and predict.** BAM SEQ/CIGAR/MD are reference-forward while `mv`/`ts`/`ns` are in read order, so a reverse-strand alignment processed as forward was registered against the wrong bases; split reads (dorado `pi` tag) were reported as absent from the POD5. Both now have their own `BamFilterStats` counters (`reverse_strand`, `split_reads`), are written to `prepare_config.json` as `bam_filter`, `prepare_config.json` records `strand_policy: "forward"`, and a run with nothing left after the exclusion raises naming them instead of reading as a motif problem. Output of an existing direct-RNA run changes only if its BAM held reverse-strand alignments or split reads. ((#514))
- **A read with no resolvable reference is skipped and counted, never silently re-anchored to the basecall.** Under `--anchor reference`, a BAM without MD tags (minimap2 and the dorado aligner do not write them by default) used to fall back to basecall anchoring while FASTA-mode motif search still returned reference-relative positions. There is now one resolver: MD first, an indexed FASTA second, compared when both exist; a read with neither (`no_reference`) or whose MD disagrees with the FASTA (`reference_mismatch`) is skipped under its own attrition cause, none resolving raises naming `minimap2 --MD` / `samtools calmd` / `--reference-fasta`, and `prepare_config.json` records `reference_source`. Predict applies the same rule. The pipeline's `align_rebasecalled` rule now passes `--MD` and fails if `mv`, `ns` or `MD` is missing instead of warning. ((#514))
- **`leech predict` takes signal orientation and the level table from the model, not from the CLI default.** A checkpoint's recorded `reverse_signal` decides whether the signal is reversed (a DNA model was previously scored on reversed signal unless `--no-reverse-signal` was passed); an explicit flag that contradicts it raises, and Remora models read it from their metadata. The refinement table is identified by the model's recorded `kmer_table_sha256`: a mismatch against the bundled RNA004 table raises (it used to warn and proceed) and new `--kmer-table` supplies the table a model was trained with. A model recording no hash is logged as unverified. ((#514))


## [0.17.0] - 2026-11-07

### Added

- **`leech data prepare --spill-dir PATH`** puts the `ChunkSpool` temp files somewhere other than `--output-dir` (default unchanged; the final `.npz` still lands in `--output-dir`). The spill directory and its free space are logged at the start of a run, and the pipeline takes an optional `prepare_spill_dir` config key. (#451)

### Changed

- **Requires `escapepod>=0.34.0`**, with the Rust extension built against escapepod-signal v0.34.0 (which moved its POD5 types under `escapepod_signal::pod5`). (#454)

### Fixed

- **`run_grid_search --parallel N` now uses one GPU per worker.** Every worker used to get `device="cuda"`, so all N ran on `cuda:0`, and the daemonic pool forced zero DataLoader workers. `cuda` is now assigned round-robin over visible GPUs (explicit `cuda:K` / `cpu` pass through), workers are non-daemonic, and a grid point that raises is recorded as `status: failed` while the search continues. (#449)
- **Cluster profile defaults fit the production corpus.** The SLURM `train_pairwise_aa` walltime goes from 60 to 480 minutes, and the merge rules' memory from 16 GB to 64 GB (LSF `merge_chunks_pairwise` likewise), matching measured use. (#450)


## [0.16.0] - 2026-10-16

### Added

- **Per-class read attrition in `data prepare`.** Reads lost to no motif, indel, unmapped junction, length, missing POD5 or failure are logged and written to `prepare_config.json` under `attrition`; `summarize_metrics.py` flattens junction-stratified metrics. (#414)
- **Run identity per chunk and run-held-out splits.** Every chunk records `run_id` (POD5 `acquisition_id`) and `flow_cell_id`; `leech data merge --split-by run_id` / `--holdout-run` hold out whole runs as test and write `split_runs.json`, and `leech eval test` reports `run_stratified` (cross-run vs within-run) metrics. (#415)

### Changed

- **The pipeline no longer drops disrupted-junction reads by default** (`skip_motif_indels: false`, new `require_query_mapping: false`), since the gate is class-selective. (#414)
- **Pipeline splits default to `split_mode: run_holdout`.** A class with fewer than 2 runs is refused by name; set `allow_single_run_classes: true` or `split_mode: read` (which warns) to keep read-level splitting. (#415)


## [0.15.0] - 2026-09-30

### Changed

- **`TransformerDwell`, `TransformerDwellResidual`, `ResNetDwell` and `ConvOnly` reject unknown constructor keyword arguments.** A misspelled or unsupported name now raises `TypeError` at construction instead of being ignored. A registry-wide test asserts every architecture's output width equals `num_out`. ((#387))
- **escapepod pins bumped to 0.31.0** (the `escapepod` PyPI floor and the `escapepod-signal` crate tag, together). The daily pin-sync check now also opens the bump when both pins agree but trail the latest upstream release, not only when they disagree. ((#388))

### Fixed

- **`TransformerDwell`, `TransformerDwellResidual`, `ResNetDwell`, `ConvOnly` and `SignalCNN` now honor `num_out`.** Each hard-coded a single-logit head and silently absorbed `num_out`, so multiclass training crashed with `IndexError: Target N is out of bounds`. `SignalCNN`'s `num_out` aliases `num_classes`; under training it now gets one logit instead of two. `TransformerDwell`'s signal and sequence encoder towers also start from independent weights instead of identical copies (state-dict keys are unchanged). ((#387))


## [0.14.1] - 2026-09-26

### Fixed

- **`--dwell-template-table` now guards against a table built for a different `motif_offset` than the run using it.** The TSV's `position` column is counted from the focus base, but a bare `aa, position, dwell_mean` table never recorded which `motif_offset` that was, so pairing a table built at one offset with a corpus/model at another silently misaligned every lookup (every row still produced a finite ratio, so nothing raised on its own). The table may now carry `# motif_offset: N` / `# motif: ...` header lines recording what it was built against; `model train`, `eval test`, `model calibrate` and bundle predict all check the table's recorded offset against the run's own and raise on a mismatch, warning instead when an unlabelled table is paired with a non-default `motif_offset`. The checkpoint's `config.json` now also records the table's own `dwell_template_motif_offset`/`dwell_template_motif` for provenance. ((#364))
- **`--dwell-template-table` now divides the actual `dwell` feature row, not whichever row happens to sit at index 0.** Since `--feature-channels` (issue #358) let a corpus/checkpoint's feature rows be a reordered subset, "dwell is row 0" was only a convention nothing checked -- a run with `--feature-channels level_mean,dwell,...` silently divided `level_mean` by the expected dwell instead, at both train and predict time, with every ratio still coming out finite. `LeechDataset` and bundle inference now resolve the row by name (`effective_feature_channels.index("dwell")` / `spec.feature_channels.index("dwell")`), log it once, and raise (`ValueError` / `InferenceConfigError`) when a template is configured but no `dwell` channel is present. ((#366))
- **`--dwell-template-table`'s position coverage of the training/inference feature window is now checked, logged and recorded.** A template table covers a fixed `position` range, and every feature column outside it silently got a constant ratio of 1.0 -- a `--feature-end` wider than the table trained some channels that were constant over part of their width, invisibly. `LeechDataset` and bundle inference now log the table's range against the resolved feature window at INFO, warn when some columns fall outside it, and raise `ValueError` when there is no overlap at all. `load_dwell_template_table` returns a `DwellTemplate` dataclass (replacing the 5-tuple from #365) that also carries every `# key: value` header line the table has, verbatim; `config.json` now records `dwell_template_positions`, `dwell_template_uncovered_columns` and `dwell_template_header` alongside #365's `dwell_template_motif_offset`/`dwell_template_motif`. ((#367))
- **`--augment-time-stretch` and `--dwell-template-table` now refuse to combine.** Time-stretch rescales the `dwell` feature channel per sample, but the dwell-template ratio channels are computed once at construction and were never rescaled to match, so under stretch they silently stopped equalling `dwell / expected`. `LeechDataset` now raises `ValueError` at construction when both are set, the same shape as the existing `shift_max_bases`/`time_mask_bases` refusal. ((#368))
- **`--dwell-template-table` no longer ties a checkpoint to the CLI's original (often repo-relative) path.** `model train` now copies the TSV into `<output_dir>/dwell_template_table.tsv` and records the bare filename in `config.json`, alongside the original absolute source path and a sha256 for provenance. `eval test`, `model calibrate`, and bundle predict resolve the recorded path against the checkpoint directory via the new `leech.model_loading.resolve_dwell_template_path` (falling back to the CWD-relative path, with a warning, for a pre-existing checkpoint). `model bundle` embeds the table as bytes in the bundle file itself when the source checkpoint has one, so a bundle -- a single `.pt` file -- no longer depends on that checkpoint directory surviving; `bundle-info` reports whether a table is embedded. ((#369))
- **`leech predict --model` on a checkpoint trained with `--dwell-template-table`.**
  Single-model predict never loaded `config["dwell_template_table"]`, so a
  template checkpoint (`num_features = base + n_aa`) failed shape validation on
  the first chunk. `run_inference` now applies the template the same way
  `run_bundle_inference` always has, through one shared loader
  (`inference/helpers.load_inference_dwell_template`) both call. ((#370))
- **`leech predict --workers N`/bundle predict on a checkpoint trained with `--dwell-template-table` and a stored feature window wider than the model's k-mer window.** The `num_workers > 0` pool path (`_inference_worker`) narrowed each chunk's feature array with no knowledge of the dwell template, then appended the template afterward in the main process keyed to the *stored* window's origin -- wrong by `(-kmer_context + dwell_offset) - feature_start` columns whenever narrowing actually did anything. The template is now applied inside the worker, before narrowing, the same order training and every other extraction path already use; the post-hoc appends in `run_inference` and `run_bundle_inference` are gone. ((#376))


## [0.14.0] - 2026-09-25

### Added

- **`leech data prepare --feature-channels` records and configures the corpus's feature-channel list, and adds `level_skew`/`level_kurtosis`.**
  The per-base feature rows a corpus is prepared with -- previously a hard-coded
  list positioned identically in four places (`merge_feature_channels`,
  `rust/src/inference_pipeline/{types,inference}.rs`, and a test's own copy) --
  are now a recorded setting, the way `escapepod_signal::chunk::ChunkSpec.feature_channels`
  already modeled it upstream. `--feature-channels dwell,dwell_log,...` selects
  and orders the rows; omitting it uses the historical twelve, verbatim, so
  every existing corpus and checkpoint behaves byte-identically. The list is
  recorded in `prepare_config.json`, carried into the trained model's
  `config.json` by `model train`, and extracted exactly by `leech predict` --
  never re-chosen at predict time. `data merge` refuses to combine corpora
  whose lists differ, since merging would silently misalign the feature tensor.
  Both extraction backends (the Rust pipeline via `FeatureChannel::from_name`,
  and the Python fallback) honor the configured list; unknown names are
  refused at prepare time, before any read is touched.

  Two new channels are available (not in the default list): `level_skew`
  (population skewness) and `level_kurtosis` (Fisher excess kurtosis) of each
  base's signal span, `scipy.stats.skew`/`kurtosis` at their defaults, `0.0`
  (not `NaN`) for a degenerate span. Backed by escapepod-signal 0.28.0's
  `features::span_stats` skew/kurtosis outputs and `chunk::FeatureChannel::LevelSkew`/`LevelKurtosis`
  on the Rust side, and matching numpy f64 central moments on the Python
  fallback, with Rust-vs-Python parity tests over both rows.

  `dataset.py`'s time-stretch augmentation, which used to assume the dwell
  feature family occupied feature rows 0-2 by position, now looks up
  `dwell`/`dwell_log`/`dwell_mean` by name in the corpus's recorded channel
  list, so a non-default `--feature-channels` order no longer silently
  mis-scales the wrong rows.

  **Channel ablation without re-preparing per arm.** `leech data prepare
  --feature-channels all` expands to every known channel (`leech.constants
  .ALL_FEATURE_CHANNELS` -- the historical twelve plus `level_skew`/
  `level_kurtosis`), recorded expanded, never as the literal word `all`.
  `leech model train --feature-channels a,b,c` (and `model optimize`, which
  passes it through to every grid point) then selects and orders a *subset* of
  that corpus's recorded list for one training run -- by name, never by
  position, and validated against the corpus before training starts (an
  unknown or absent name is refused, naming the missing channels and the
  corpus's list). `LeechDataset` applies the selection once, where the feature
  tensor is loaded, so `num_features`, per-channel standardization stats,
  feature-noise augmentation and time-stretch's by-name dwell lookup all see
  the selected rows; a recorded `kmer_*` channel that never actually landed in
  the corpus (no k-mer level table configured) is reconciled the same way
  `merge_feature_channels` already treats it, rather than corrupting the
  selection. The checkpoint's `config.json` records the *selected* list as
  `feature_channels` (what `leech predict` extracts) and the corpus's full
  recorded list separately as `corpus_feature_channels`, for provenance.
  Leaving `--feature-channels` unset at train time is unchanged: every row the
  corpus has, exactly as before this existed.

  Every place that scores or profiles an already-trained checkpoint against a
  corpus honors the same selection: `leech eval test`, `leech model calibrate`
  (both binary Platt scaling and multiclass temperature/matrix/dirichlet
  scaling), and `leech model benchmark` (via a `feature_channels` key in a
  `--model-config` snippet) all resolve the checkpoint's declared list against
  the corpus's own recorded/actual channels
  (`leech.constants.resolve_corpus_feature_selection`) before building their
  `LeechDataset`, instead of always taking every row the corpus has. This is
  what makes ablation-sweep scoring work at all -- every arm is typically
  evaluated against the SAME all-channel corpus a subset checkpoint was never
  going to match by row count alone -- and it also lets an OLD checkpoint (no
  recorded key, so the historical twelve) evaluate correctly against a NEW
  `--feature-channels all` corpus. When the checkpoint's list already matches
  the corpus, no selection is applied at all (an unresolvable mismatch, e.g. an
  old test fixture with a hand-picked reduced channel set, also falls back to
  no selection rather than a new, surprising failure mode) -- every existing
  checkpoint/corpus pair is unaffected. ((#358))
- **A channel-ablation workflow for the Snakemake pipeline (`use_channel_ablation: true`).**
  Building on #358's feature-channels-as-data work, `pipeline/workflow/rules/ablation.smk`
  sweeps `leech model train --feature-channels` across configurable arms --
  `baseline` (the default twelve), leave-one-out per channel, add-one for
  `level_skew`/`level_kurtosis`, and free-form `custom` lists -- each repeated
  over several training seeds so a channel's effect can be judged against
  seed-to-seed noise. The train/val/test corpus is prepared and merged *once*
  per pairwise comparison with `--feature-channels all`, under a path that
  names that corpus, and reused by every arm; only the training call varies.
  The aggregate rule writes one compressed table
  (`channel_ablation_comparison.tsv.gz`) with a row per (pair, arm, seed),
  `leech eval test`'s own metrics, and, per (pair, arm), the mean/sd across
  seeds and the delta against that pair's baseline. Off by default, and not
  part of `rule all`. `pipeline/config/config.yaml` also gains a top-level
  `feature_channels` key threaded through `prepare_chunks` and the grid-search
  re-prepare rules as `--feature-channels`, independent of the ablation
  workflow. See [Channel ablation](docs/pipeline.md#channel-ablation). ((#361))

### Changed

- **Bumped the pinned `escapepod-signal` crate to v0.28.0** (from v0.27.1), for
  `features::SpanStatsOut`'s new `skew`/`kurtosis` builder outputs and
  `chunk::FeatureChannel::{LevelSkew,LevelKurtosis}` (escapepod-rs#396). The
  crate's `SpanStatsOut` is now `#[non_exhaustive]`, so
  `rust/src/inference_pipeline/features_stats.rs` moved from a struct literal
  to `SpanStatsOut::new(..).with_median(..).with_range(..).with_skew(..).with_kurtosis(..)`;
  `compute_per_base_stats`/`compute_signal_stats` now return six arrays
  (mean, median, std, range, skew, kurtosis) instead of four. ((#358))

### Fixed

- **The ONNX export contract now describes a multiclass checkpoint's output correctly instead of always claiming a single BCE logit.** `leech model export --format onnx` hardcoded the sidecar's output block to `shape: ["batch", 1]` and a sigmoid convention even for a `num_out > 1` checkpoint (`loss_type: cross_entropy`), whose graph actually emits `(batch, num_out)` and expects a softmax — a consumer trusting the sidecar applied the wrong transform silently. `leech.onnx_export.describe_output` now derives the block from the checkpoint's `num_out`: unchanged for `num_out <= 1`, and for `num_out > 1` a softmax convention with `shape: ["batch", num_out]`, the class order read from `label_map` (`"classes": null` with a warning if the checkpoint has none — refused outright if `label_map`'s length disagrees with `num_out`), and a present calibration's method named (applying it is still the consumer's job). `export_single_model_onnx` also checks the exported graph's actual output width against `num_out` before writing the contract, and raises if they disagree. ((#357))


## [0.13.1] - 2026-09-17

### Fixed

- **`data prepare --signal-context-bases` with `--seq-encoding signal_kmer` (the default) could scatter a chunk's k-mer sequence identity at the wrong signal positions, and `leech predict`'s Rust path inherited the same bug.** Whenever a read's requested base-defined window was wider than `--signal-len`, `seq_to_sig_map` was built from the pre-crop request rather than the window `place_window` actually placed the signal in — a shift of up to hundreds of samples, invisible to the Python/Rust backend-parity suite because both prepare backends shared the identical bug. Fixed in the Python extractor and the Rust `data prepare` path directly; predict's Rust path relies on `escapepod_signal::chunk::cut_chunk`'s internal `SignalKmer` arm, which carried the same mismatch in the pinned upstream crate (rnabioco/escapepod-rs#388) — fixed there in `escapepod-signal` v0.27.1, which this pins to, so predict inherits the fix with no code change of its own. ((#343))
- **`leech data merge`'s base-to-signal-map gather is now block-streamed like the rest of the merge, instead of loading one whole input file's CSR values array at a time.** `_load_s2s_csr`'s per-file `np.load` bounded the merge's transient memory to the largest single input file's `seq_to_sig_values`, which scales with `--signal-context-bases`'s window width; the new `iter_npz_csr_value_blocks` (`leech.chunking.serialization`) reads it in row-aligned byte blocks the same way the fixed-width members already are. A benchmark confirmed the merge itself scales linearly with context width at fixed corpus size, so this is a preventive fix rather than a response to a known incident. Also adds the first test coverage for the genuinely ragged (`signals`/`dwells`/`features`) object-array merge fallback, which no fixture had ever exercised. ((#344))
- **`encode_signal_kmer`'s pure-Python fallback (used by any install without the `leech[rust]` extra) no longer crashes with `IndexError` on a chunk whose k-mer context runs off the edge of a read.** The pinned `escapepod-signal` crate treats a `sequence_ints` index past the end of the array as "nothing to encode at this k-mer position," matching an explicit upstream test (`missing_context_is_skipped_not_padded`); the Python fallback indexed unconditionally instead and raised. Invisible until now because every CI job and dev environment has the Rust extension built, so the fallback was never exercised — new tests force `HAS_RUST=False` to close that gap for good. ((#347))


## [0.13.0] - 2026-09-16

### Added

- **`leech predict` now runs a model trained with `--signal-context-bases` through the fast Rust extraction path instead of always falling back to Python.** `rust/src/inference_pipeline/inference.rs` mirrors the per-chunk `ChunkSpec` resolution `data prepare`'s Rust path already used (issue #278): for a base-defined window it resolves the sample interval via a base-to-signal map lookup shared with `training.rs` and cuts with a spec cloned just for that chunk. Predict's Rust and Python paths now produce byte-identical signal windows for such a model, held equal by a new backend-parity test. ((#342))


## [0.12.3] - 2026-09-16

### Fixed

- **`--pod5` can now point at a directory of POD5 files (a MinKNOW run) on the Rust extraction path, not just a single file.** `rust/src/pod5_cache.rs` now resolves reads through `escapepod_signal::cached_dataset` (escapepod-rs#384) instead of `cached_reader`, with no file/directory branch — a single-file input costs nothing extra, since every file a dataset touches is opened through the same per-file reader cache either way. `--backend auto`/`--backend rust` both work on directory input now; `--backend python` already did. ((#339))


## [0.12.2] - 2026-09-16

### Fixed

- **`--resume` can now recover a run an external kill (SLURM walltime, OOM, `scancel`) cut off mid-loop, not only a clean exit.** `model_last.pt` was written exactly once, after the epoch loop exited, so an interrupted run left `--resume` nothing to find and every retry started over from a fresh random seed -- the whole reason a Snakemake `restart-times` retry existed was defeated by the checkpoint design it depended on. A new rolling checkpoint, `model_resume.pt`, is written atomically at the end of every epoch and carries the full resumable state (history, early-stopping patience, the adversarial head, the `ClipGrad` buffer, per-rank RNG state, the run seed) plus a recipe and corpus fingerprint that `--resume` now refuses to cross rather than silently warm-starting a different run. It is deleted on a clean finish and deliberately left undeclared in the Snakemake rules, since a declared output would be deleted by Snakemake itself the moment a walltime kill "fails" the job -- exactly when the retry needs it most. `train.smk` and `compare_models.smk` now pass `--resume {output_dir}/model_resume.pt` unconditionally. ((#330))


## [0.12.1] - 2026-09-15

### Fixed

- **`data prepare` against a POD5 pre-filtered to a subset of the BAM's reads
  no longer aborts the whole run.** A read the POD5 does not carry was counted
  as a per-read failure on both backends, so the expected BAM/POD5 mismatch
  produced by `escpod bam-filter` (and the pipeline's own Filter stage) crossed
  `MAX_FAILED_READ_FRACTION` and raised, discarding a corpus whose every present
  read had extracted correctly. Absent reads are now their own expected-exclusion
  bucket, reported as `reads_missing_from_pod5` in the stats and in the "Read
  yield" log line, and the failed fraction is measured over the reads actually
  attempted. Issue #265's zero-tolerance policy is unchanged for genuine
  failures: `leech_core.extract_training_chunks` now returns
  `(chunks, n_missing_from_pod5)` so the Rust dispatcher's "reads went in, no
  chunks came out" check can still fire on reads that *were* found in the POD5. ((#325))
- **`leech model train --model-config best_params.json` no longer crashes on `leech model optimize`'s own output.** `best_params.json` always records `selection_metric` for provenance, but `train`'s model-config loader passed it straight through to the model constructor, raising `TypeError: model got unexpected keyword argument(s): selection_metric` on the very first run of the documented optimize-then-train workflow. `selection_metric` is now dropped before model construction, the same way `checkpoint_metric` already was. ((#326))
- **`leech data merge` no longer silently collapses a same-body contrast to one class.** Pairwise relabeling matched chunks against each input file's *original* `labels` values rather than which `-i` argument supplied the file, so two files sharing an internal label (e.g. two preparations of the same tRNA body, contrasted by attached ligand rather than body identity) resolved every chunk to the same class — with the log still printing a correct-looking `0`/`1` assignment. `_parse_and_validate_inputs` and `merge_and_split_chunks`/`merge_and_kfold_split_chunks` now track group membership by file provenance (`relabel_by_file`) instead of re-deriving it from label values; the remaining value-based path (`process_comparison_spec`'s TSV workflow) now raises if the two groups' label sets overlap instead of collapsing silently. ((#327))


## [0.12.0] - 2026-09-13

### Added

- **`LeechDataset` warns when a signal crop reaches outside the stored chunk.**
  `left_context`/`right_context` crop `[focus - left_context, focus +
  right_context)`; when a corpus was prepared with a narrower
  `signal_context` than that window, the shortfall was zero-padded with
  nothing logged. In `2026-aa-trna-models`, production corpora stored
  `signal_context [225, 225]` and trained with `right_context 300`, so the
  last 75 samples of every chunk were zero for two production retrains before
  anyone noticed. `LeechDataset` now logs one warning per dataset the first
  time this happens, naming the requested window, the stored window, and the
  number of padded samples; `strict_window` (`leech model train
  --strict-window`) raises instead. The same silent zero-pad also existed in
  the plainer symmetric case (a `--signal-len` wider than the stored chunk with
  no `left_context`/`right_context` set at all), which now warns/raises through
  the same path. Detection lives in one shared `_warn_or_raise_padding` used by
  the asymmetric (`_note_crop_padding`) and symmetric (`_note_plain_pad`)
  cases, called from both the row (`_prepare_signal`) and block
  (`_prepare_signals_block`) fill paths, so pre-loaded and streamed corpora are
  both covered. `strict_window` is also recorded in the saved `config.json` so
  a checkpoint's guard setting can be audited later. ((#255))
- **`leech data prepare --mask-seq-left-of-focus`/`--mask-seq-right-of-focus`
  blanks sequence-branch bases on one side of the focus base.** With
  `seq_encoding: signal_kmer` (the default), `sequence_with_kmer_context`
  begins with acceptor-stem bases 5' of a 3'-end motif and identifies a tRNA's
  body outright, so every model trained so far had tRNA identity leaked to it
  through the sequence branch regardless of what the signal/feature branches
  learned. The new flags write `N` over sequence-branch characters strictly to
  one side of the focus base — in both `sequence` (`base_onehot`) and
  `sequence_with_kmer_context` (`signal_kmer`) — reusing the existing
  "non-ACGT maps to -1 and is skipped" convention (`sequence_to_int`,
  `encode_signal_kmer`) rather than a new mechanism; the focus base's own
  character is never masked. Masking is baked into the corpus at `data prepare`
  time (`ChunkConfig.mask_seq_side`, applied once in `LeechRead.get_chunk` from
  the exact local geometry, not reverse-engineered from stored arrays later),
  recorded in `prepare_config.json`, carried into the trained model's
  `config.json` by `model train`, and auto-applied by `predict` to live chunks
  so inference sees the same masked geometry the model was trained on. Not
  implemented in the Rust extraction path — `data prepare` falls back to the
  Python workers and `predict --backend rust` raises; `--backend auto` falls
  back with a warning, matching the existing `recover_softclip_signal` gating.
  No `leech model train` flag: the mask is a property of the corpus, not a
  training-time choice. Fixes #256. ((#256))
- **`leech data prepare --signal-context-bases L,R`: a base-defined signal
  window.** Mutually exclusive with `--signal-context`. Instead of a fixed
  number of samples on each side of the focus base, the window is cut at the
  base-to-signal map positions of offsets `-L` and `+R` (inclusive), so a fast
  and a slow read cover the same *bases* of context rather than the same
  *samples* — a sample-defined window can't reach a base at `+24` on a slow
  read (~36 samples/base) without also reaching `+25` on a fast one
  (~24 samples/base), which for the charging assay is where the LDX barcode
  starts.

  The resolved sample interval is padded (right-aligned zero-fill, the
  conservative default) or centre-cropped to a fixed `--signal-len`, which
  defaults to `(L + R + 1) * 36` samples/base (sized off a conservative
  slow-read rate so a typical read pads rather than crops) and can be
  overridden explicitly. A focus base near either edge of a read gets a
  narrower window rather than a dropped chunk, matching the one existing drop
  rule (a focus base with no signal boundaries at all).

  Implemented in both `data prepare` backends (Python `LeechRead.get_chunk` and
  the Rust training pipeline), held to identical output by
  `tests/test_backend_parity.py`. The resolved window is logged, recorded in
  `prepare_config.json`, and carried into the trained model's `config.json` so
  `predict` re-derives the same window and the ONNX contract sidecar states it
  (the Rust predict pipeline does not yet implement it and falls back to the
  Python predict path, as it already does for a few other options only the
  training-side Rust pipeline supports). ((#278))
- **`--loss noise_corrected_bce`: a label-noise-aware loss for enrichments with a known, per-group impurity rate.** `losses.NoiseCorrectedBCEWithLogitsLoss` applies a forward correction (Patrini et al. 2017) using a per-sample label-flip probability looked up from each chunk's `source_group` via `--label-noise-rate group=rate[,group=rate,...]` (e.g. `--label-noise-rate gold=0.09,enzymatic=0.17`); groups not named get rate 0 and the loss reduces to plain BCE exactly. Rates are measured upstream (leech does not estimate them) and are recorded verbatim in `config.json`; `predict` is unaffected. Reduces by element count like the other losses, so it decomposes correctly under `--gpus N`. ((#279))
- **Checkpoint selection and loss shaping for the low-FPR operating regime.**
  `--checkpoint-metric` (and grid search's `--selection-metric`) now also
  accept `tpr_at_fpr:<f>` (TPR at a fixed FPR) and `callable_at_precision:<p>`
  (fraction of validation reads callable at a precision floor) alongside the
  existing `auto`/`val_acc`/`val_f1`/`val_auc` -- binary tasks only, computed
  once on the gathered predictions under `--gpus N` like the others, and
  reported back in a run's `summary.json`/`eval test` output when selected, so
  two runs using the same threshold can be compared after the fact.
  `leech.metrics.tpr_at_fpr`/`callable_at_precision` implement the two metrics
  directly from `(labels, probs)`. `FocalBCEWithLogitsLoss` gains an optional
  `--focal-neg-gamma`, making the focal loss asymmetric: a higher gamma on
  negatives than positives down-weights easy negatives harder, concentrating
  gradient on the hard negatives that set FPR at a given threshold. Leaving it
  unset (or set equal to `--focal-gamma`) reproduces the current loss
  bit-for-bit. ((#280))
- **Time-stretch augmentation for speed invariance.** `--augment-time-stretch MIN,MAX` (`leech model train`/`optimize`) resamples each training chunk's signal window by a per-sample factor drawn uniformly from `[MIN, MAX]`, about the focus position, cropped/padded back to `signal_len`. The CSR base-to-signal map is scaled by the same factor so `signal_kmer` stays aligned, and the `dwell`/`dwell_mean` feature channels scale with it (`dwell_log` shifts by `log(factor)`; `dwell_ratio`, `dwell_std` and level channels are unchanged). Implemented on the batched `LeechDataset.__getitems__` fetch path (one `(B,)` factor draw per batch, numpy gather rather than a torch `index_select`); off by default, recorded in `config.json`, and never applied to validation. Targets the ~7-point sensitivity gap the charging model shows on translocation speeds it never saw during training. ((#281))
- **A per-chunk `junction_indel`/`junction_mapped` field, plus a predict-time
  abstention rule that uses it.** `data prepare` now records, for every chunk
  whose motif was found through a `ReferenceMotifSearcher`, the CIGAR-measured
  disruption at the motif's mapped span (`junction_indel = mapped_len -
  len(motif)`, 0 when exact) and whether that measurement was possible at all
  (`junction_mapped`) — the value the motif searcher already computed to decide
  whether to keep or reject a motif, previously discarded once that decision was
  made. Both prepare backends emit it identically, since the measurement is made
  once in Python and both backends consume the same motif search result.
  `--sample-weight-field FIELD` generalizes `--balance-groups`'s inverse-
  frequency sampling to any chunk metadata field (`--balance-groups` is now a
  named instance of the same mechanism), so `--sample-weight-field
  junction_indel` over-samples chunks whose motif junction is disrupted.
  `leech predict --abstain-on-junction-indel` enforces `--min-margin` only on
  calls whose junction is disrupted, writing `unc`/`BELOW_THRESHOLD_LABEL` for
  those below threshold while an intact junction bypasses the margin check
  entirely; `junction_indel`/`junction_mapped` are always recorded (BAM `ji`/`jm`
  tags, or `junction_indel`/`junction_mapped` TSV columns) so the rule can be
  re-applied offline. `eval test` reports accuracy/F1 (and, for binary models,
  the full metric set) stratified by `junction_indel == 0` vs `!= 0` whenever the
  test corpus carries the field. The field is not fed to any model as an input
  channel — it is a sampling/abstention signal only. ((#282))
- **Symmetric (non-causal) TCN padding and recorded per-channel feature standardisation, both opt-in.** `TemporalBlock`/`TCN` gain a `causal: bool = true` param (`components.py`); `causal = false` splits the same total padding evenly across both sides instead of putting it all on the left, doubling the receptive field on either side of a position for the fixed-window classifiers this project trains (parameter shapes are unchanged, so a checkpoint loads either way, but the trained values aren't a meaningful initialization for the other mode). It reaches every TCN-family TOML config (`tcn_dwell*.toml`) as a `[params]` entry, settable via `--model-config` or a future `[[variants]]` pin, same as `norm_type`.

  `--standardize-features` computes per-channel feature mean/std once over the training corpus (`LeechDataset.__init__`, reusing the tensor the `feature_noise` augmentation already stacks) and freezes them into a new `AffineStandardize` buffer-only layer prepended to the feature branch's first conv — every TOML config with a `feature_branch` node (the ConvLSTM and TCN families) now accepts `feature_mean`/`feature_std` params. `config.json` records both fields, so `predict`, `eval`, bundles and ONNX export all reconstruct the same frozen transform with no dataset-side step (`model_loading._instantiate_model` already rebuilds a model purely from `config.json` + its constructor signature). Off by default in both cases; no existing default or checkpoint is affected. ((#283))

### Changed

- **The Rust chunk-extraction pipeline now delegates to `escapepod_signal::chunk`
  instead of a local copy.** `rust/src/inference_pipeline/{processing,features,
  features_stats*,numeric,refinement,types}.rs` (~850 lines duplicating
  `escapepod_signal::chunk::{process_read,read_rows,cut_chunk}` and its
  supporting per-read normalization, anchoring, refinement, per-base statistics
  and sequence encoding) are gone; `inference.rs` and `training.rs` are now thin
  adapters that call the upstream pipeline once per read and once per focus
  position. `escapepod_signal::chunk::signal_kmer_inputs` (now `pub`, v0.26.0)
  replaces leech's own copy for the chunk-local `seq_to_sig_map`/
  `sequence_with_kmer_context` training always records. No array values change
  — `tests/test_backend_parity.py`, `tests/test_rust_python_parity.py`,
  `tests/test_rust_refinement_parity.py` and `tests/test_parallel_prep.py` all
  pass unchanged.

  (*`features_stats.rs` itself stays — it serves the standalone
  `compute_signal_stats` pyfunction, a separate consumer from this port.) ((#258))
- **`signal_kmer` sequence encoding is batched once per DataLoader batch,
  instead of once per chunk.** `LeechDataset.__getitems__`, and both predict
  worker paths (`_inference_worker`, `_extract_one_read` in
  `inference/single.py`), now call the new Rust `encode_signal_kmer_batch`
  (rayon-parallel, one pyo3 call and one allocation for the whole batch) rather
  than looping the single-row `encode_signal_kmer` binding — the structural
  reason `eval test` measured input-bound. `LeechDataset` also stores
  `_seq_to_sig_tensor` as int32 instead of int64, halving its resident memory
  on a multi-million-chunk corpus (values are always in `[0, signal_len]`).
  Every row of the batched output is bit-identical to the single-row encoding
  (`tests/test_signal_kmer.py::TestEncodeSignalKmerBatch`). `inference/bundle.py`'s
  mega-batch predict path still encodes per-chunk — its per-read loop extracts
  one chunk per read rather than the multi-chunk-per-read pattern this change
  targets, and batching it would substantially overlap with #268's planned
  rewrite of that same loop; left there as a known, deliberate gap. ((#260))
- **Training recipe fields are now backed by one `TrainConfig` dataclass.** `train_model` and `Trainer` accept an optional `cfg: TrainConfig` (grouped into `OptimConfig`, `SchedulerConfig`, `AugmentConfig`, `AuxHeadConfig`); when omitted, one is built from the existing individual keyword arguments so every current caller keeps working unchanged. `handle_train` now builds `cfg` once instead of re-listing ~35 options. `config.json`'s contents and every default are unchanged. ((#270))
- **Training hot-path fixes, each measured with `leech model benchmark`
  (issue #272):**

  - Batch tensor H2D copies are async: `ModelInferenceWrapper.forward_batch`
    and the label/confound/cl-target transfers in `training.py` pass
    `non_blocking=True` (both loaders already set `pin_memory=True`, so the
    previous blocking copy paid a stream sync for nothing).
  - `sequence_to_int(seq_ctx).astype(np.int8)` copied an array that is already
    int8 (`_BASE_LOOKUP`'s own dtype); now `copy=False`. (`_seq_to_sig_tensor`'s
    own int64->int32 move landed with #260, which touches the same tensor.)
  - `num_features`/`signal_in_channels` no longer draw a full batch from the
    train loader just to read `.shape` -- both come straight from
    `LeechDataset`'s own already-computed state. Drawing a batch spawned
    persistent DataLoader workers and, under `WeightedRandomSampler`
    (`--oversample-minority`), one draw from the multinomial -- a 6.7M-way
    draw on the production corpus, purely to inspect a shape.
  - `torch.compile(model)` now passes `dynamic=False`. The validation loader
    has no `drop_last` (dropping validation rows would corrupt every metric),
    so its smaller tail batch used to mark the batch dimension dynamic from
    epoch 1 on -- and every *training* step from epoch 2 on then ran the
    slower dynamic-shape graph, despite training's own batches all being one
    size. `dynamic=False` compiles every shape it sees statically instead;
    verified on a GPU node that it compiles and runs correctly across a
    training-sized batch, a smaller batch, and back.
  - `AdaptiveAvgPool1d` caches its `[L_in, L_out]` segment-mean matrix per
    `(length, output_size, dtype, device)` in eager mode instead of rebuilding
    and re-copying it to the device every forward call. The cache is bypassed
    under `torch.compiler.is_compiling()` (covers both `torch.compile` and
    `torch.export`, per its own documented contract) so nothing traced under
    `FakeTensorMode` is ever written to or read from it -- the exact hazard
    the class's existing numpy-only cache already guards against for the
    weights themselves. GPU benchmark: 53.6 us/call (uncached) -> 27.8 us/call
    (cached), 1.9x.

  ((#272))
- **Model registry: `requires_features`/`wide_features`/vmap-compatibility are derived, not hardcoded.** `ModelInferenceWrapper.FEATURE_MODELS` and `WIDE_FEATURE_MODELS`, and `bundling._VMAP_INCOMPATIBLE_ARCHITECTURES`, were hand-maintained name sets that a new architecture had to be added to by hand or it silently trained as a two-input model or bundled as vmap-compatible when it was not. `leech.models.requires_features(name)` and `wide_features(name)` now read this structurally — from the TOML graph's resolved nodes (or a hand-written class's `forward` signature) and from a `wide_features` config flag respectively — and `leech.models.is_vmap_compatible(model)` checks the instantiated module for `nn.LSTM`/`nn.BatchNorm1d` directly. Every registered name's derived value was verified to match the old hardcoded sets exactly.

  Every registry name now also carries a tier (`leech.models.model_tier`): production (`TCNDwellResidual`, `TCNDwellResidualLN`, `ConvLSTMDwell`, `ConvLSTMBase`), reference (`ConvLSTMRemora`, `ConvLSTMRemoraBase`), deprecated (`ConvOnly`), experimental (everything else). `docs/reference/cli.md`'s architecture table now lists production and experimental names only, including four TCN motor/dwell-attention variants and `SignalCNN` it had dropped.

  `dwell_margin`, declared in every TOML `[params]` and hand-written `__init__` but read by no layer, is documented as accepted for constructor-signature/checkpoint compatibility rather than left to look load-bearing; the dead `self.dwell_margin` attribute write is removed from the hand-written model classes (`self.signal_len` stays — external code reads it). `predict_proba`'s sigmoid-or-softmax logic (three copies) is now one `logits_to_positive_prob`, also used by `RemoraModelWrapper`. ((#274))
- **`data prepare` uses one dispatcher at every `--workers` value, including 1.**
  The Python `mp.Pool` path now resolves the motif searcher and `PrepareConfig`
  once per worker process (`mp.Pool(initializer=...)`) instead of once per
  batch, and the read-level train/val/test split goes through the same
  vectorised assignment `_merge_arrays_by_split` already used rather than
  building one stand-in dict per chunk. `LeechRead.get_chunk` slices its
  per-base feature rows as one `(F, num_bases)` matrix instead of looping over
  each channel, and the redundant `extract_levels`/normalization-diagnostics
  calls inside `build_leech_read` are computed once per read instead of three
  times. ((#275))
- **escapepod-signal Rust pin bumped to v0.26.0.** Adds
  `seq_encoding::encode_signal_kmer_batch`/`_into` and makes
  `chunk::signal_kmer_inputs` `pub` (escapepod-rs#380), both needed by the
  upcoming Rust chunk-pipeline port and batched `signal_kmer` encoding work.
  Purely additive on the upstream side — no parity change. The PyPI `escapepod`
  floor stays at `>=0.25.0` deliberately: the matching PyPI release isn't
  published yet, so bumping it now would require a version that doesn't exist.
  `.github/workflows/escapepod-sync.yml` will open the matching bump once it
  is. ((#293))
- **CI now fails fast on a hung test run instead of burning an hour of compute.** `pytest-timeout` caps every test at 120s, using the `thread` method rather than the platform-default `signal` one — a watchdog thread dumps every stack and force-exits the process, which also catches a hang stuck in a C-level lock that a `SIGALRM` can't interrupt. `.github/workflows/ci.yml`'s test job additionally carries a 20-minute job-level `timeout-minutes` backstop for hangs outside pytest's control (test collection, the pre-test Rust build). Prompted by PR #308's "Run tests" job hanging for ~55 minutes with nothing to stop it until a human noticed and cancelled it. ((#309))

- **`eval test` and `predict` now share one precision policy.** `eval test`
  no longer autocasts unconditionally on CUDA; it takes the same
  `--mixed-precision/--no-mixed-precision` flag as `model train`, off by
  default to match `predict` (which never autocasts). **This flips the
  default for any existing pipeline invoking `eval test --device cuda`
  without the new flag** — previously always autocast on GPU, now eager
  fp32 — so `evaluate_model`'s returned/saved metrics now record a
  `mixed_precision` field to make the regime that produced a given
  `metrics.json` auditable after the fact. `eval test` also gains
  `--no-compile` and reuses `predict`'s torch.compile size threshold
  (PR #253) — and no longer invokes torch.compile on CPU at all, where it
  previously compiled unconditionally, `mode=None` included. (#264)
- `constants.DEFAULT_REFINE_HALF_BANDWIDTH` was `300`; the real default (`5`)
  was hardcoded as a literal fallback in seven places across
  `inference/single.py`, `inference/bundle.py`, `inference/helpers.py` and
  `training.py`, while `configs.SignalConfig` already had the correct
  default. The constant is now `5` and is the single place all eight sites
  read it from. `DEFAULT_LOSS_TYPE`'s comment now lists `cross_entropy`
  alongside `bce`/`focal`, matching `losses.py`. (#277)
- `leech model export`'s summary always printed "TorchScript export
  complete!", including for `--format onnx` and the default `torch.export`
  path. It now names the format actually written. (#277)
- Rust: `TrainingChunkResult.kmer_len` was computed and stored but never read
  by the PyO3 conversion loop that builds the returned chunk dicts; removed
  along with the `#[allow(dead_code)]` that was hiding it. (#277)

- **Rust batch extraction no longer re-marshals the k-mer refinement table or
  move tables on every call.** `extract_training_chunks` /
  `extract_inference_chunks` / `extract_chunks_from_preloaded` used to convert
  the 262,144-entry 9-mer level table from a Python `dict` to a Rust
  `HashMap<String, f64>` on *every batch call*, under the GIL and before
  `py.detach` — measured at 51.8ms min / 71.7ms median per call (0.0ms without
  the table), serializing the `ThreadPoolExecutor` workers `_iter_rust_batches`
  exists to overlap. Move tables crossed as `list[int]` via `.tolist()`
  despite `extract_move_table` already holding an int8 ndarray.

  A new `KmerLevels` handle (`leech_core.KmerLevels`, built once per run via
  `leech._rust_accel.make_kmer_levels`) now owns the table; every batch call
  borrows it by reference instead of converting it again.
  `preparation/parallel.py` and `inference/helpers.py` build the handle once,
  at the start of a `data prepare` / `predict` run, and thread it through every
  batch. Move tables now cross as zero-copy `uint8` numpy arrays
  (`PyReadonlyArray1<u8>`) instead of Python lists.

  Measured with a pre-built `KmerLevels` handle and zero reads (isolating the
  argument-conversion cost, same methodology as the numbers above): **0.080ms
  min / 0.091ms median per call**, down from 51.8ms / 71.7ms — roughly 650x
  and 790x. Transport-only change: the table's contents, every chunk value,
  and `tests/test_backend_parity.py` / `tests/test_parallel_prep.py` /
  `tests/test_rust_python_parity.py` are unaffected. (#259)

- **Snakemake pipeline rules passed CLI options `leech` does not have.**
  `train.smk` and `compare_models.smk` passed a grid search's `best_params.json`
  to `leech model train --config`, but that flag is `--model-config` — and even
  the right flag name would have been wrong, since `best_params.json` holds
  `left_context`/`right_context`/`dwell_offset` (data preparation parameters,
  the signal-context window) rather than architecture kwargs. Both rules now
  train on chunks re-extracted at the selected geometry via two new rules,
  `reprepare_chunks_optimized_pairwise`/`merge_chunks_optimized_pairwise`
  (grid_search.smk) and their `{architecture}`-wildcarded twins in
  compare_models.smk, which re-run `leech data prepare --signal-context` from
  the winning `left_context`/`right_context` before training.
  `grid_search_architecture_pairwise` also passed `--max-epochs`/`--param-grid`
  to `leech model optimize`, which has never had either flag (`optimize`
  searches signal context and dwell offset, not learning rate / batch size /
  layer sizes) — rewritten to mirror the working `grid_search_pairwise_aa`
  pattern with an `{architecture}` wildcard. All four `model train`/
  `model optimize` invocations across both files were also missing `--motif`,
  which both commands mark `required=True` (for inference provenance) — added.
  `test_pairwise_aa`/`test_architecture_pairwise` now evaluate against the
  same optimized-or-base test split their matching train rule trained on,
  instead of always the base one (a `signal_len` mismatch under
  `use_grid_search: true`). A new `tests/test_pipeline_rules.py`
  regex-extracts every `uv run leech ...` invocation from every `.smk` file
  and asserts every `--flag` it passes is real and every `required=True`
  option is actually present, so this class of drift fails a test instead of
  a job partway through a real run. (#266)
- **`chunk_context` config key wired to `data prepare --signal-context`.**
  Previously read by no rule, so `prepare_chunks` always ran at the CLI's
  `DEFAULT_SIGNAL_CONTEXT` regardless of what `config.yaml` said. The CLI help
  string and CLAUDE.md also claimed that default was `(200, 200)`; it is
  `(225, 225)` (`src/leech/constants.py`) — both corrected to match the code,
  and `chunk_context` set to `[225, 225]` (was `[200, 200]`) so wiring it in
  doesn't itself change any existing run's behavior. `kmer_len` (also unread,
  and with no `data prepare` flag to wire it to) was removed from
  `config.yaml` rather than left as dead documentation. (#266)
- **Stale cluster profile entries and hard-coded partitions.**
  `pipeline/cluster/slurm/config.yaml` named three `set-resources` rules that
  no longer exist (`merge_chunks_charged`, `compare_architectures_charged`,
  `summarize_charged_vs_uncharged` — the real rules are the `_pairwise`
  versions) — removed. Per-rule `slurm_partition`/`runtime`/`cpus_per_task`
  lambdas that switched on `use_cpu_training` (train.smk, grid_search.smk,
  evaluate.smk, inference.smk, compare_models.smk) moved into the cluster
  profile as static `set-resources`, split across a new CPU profile
  (`pipeline/cluster/slurm-cpu/config.yaml`) and the existing GPU one, since
  Snakemake's profile `set-resources` always overrides a rule's own
  `resources:` — a single profile could never express both modes for one rule
  name. `train_pairwise_aa`'s `mem_mb`/`gres`, which scale with the `train_gpus`
  count rather than the CPU/GPU toggle, stay in the Snakefile. Its memory
  formula (`18000 * train_gpus` MB) also under-provisioned against the 40.6
  GiB/rank peak RSS CLAUDE.md documents measuring; it now derives from a new
  `train_mem_mb_per_gpu` config key (default 45000, ~10% headroom). Stale
  `profiles/slurm`/`profiles/lsf` path references (the real directory is
  `pipeline/cluster/{slurm,lsf}`) corrected throughout the pipeline docs and
  comments. (#266)

### Deprecated

- **`ConvOnly` is deprecated.** It has zero references anywhere in escapepod-models (checked 2026-09-13, same as most experimental-tier names), and its `AdaptiveMaxPool1d` with a non-dividing output size hits the same rank-8 `GatherND` ONNX export failure #233 fixed for `AdaptiveAvgPool1d` — so unlike every other experimental name it cannot reach the one artifact format models ship as. `get_model("ConvOnly", ...)` now issues a `DeprecationWarning`. ((#274))

### Removed

- **`--feature-set` on `data prepare`, and the sequential preparation pipeline**
  (`leech.preparation.orchestrator.prepare_training_data`,
  `prepare_training_data_with_split`, `leech.preparation.reader.iter_bam_with_pod5`).
  The option was threaded through but never read; `--workers 1` now routes
  through the same parallel dispatcher every other worker count uses. ((#275))
- **`data prepare`'s `--rough-rescale`/`--no-rough-rescale` flag, and the inert
  `SigMapRefiner` fields it fed.** Signal-map refinement has delegated entirely
  to escapepod-signal's `refine_signal_map` since #193; nothing in `refine()`
  has read `do_rough_rescale`, `algo` or `sd_params` for a while; escapepod
  always applies its own rough rescale and exposes no switch, so
  `--no-rough-rescale` only ever logged a warning and then wrote
  `refine_do_rough_rescale` to `prepare_config.json` and the model
  `config.json` sidecar as a setting that had no effect. `SigMapRefiner`'s
  remaining fields (`kmer_to_level`, `kmer_len`, `half_bandwidth`,
  `scale_iters`, `center_idx`) are exactly what escapepod's `refine_signal_map`
  takes; `REFINE_PRESET_DOC` is now the only statement of leech's refinement
  settings. The banded-Viterbi DP reference implementation this used to run
  locally (`compute_dwell_pen_array` through `refine_signal_mapping`,
  `rough_rescale_quantile`) was reachable only from tests and moves to
  `tests/reference_signal_refine.py` as a frozen oracle; `_theil_sen_rescale`
  and `_compute_slopes`, which had zero callers anywhere, are deleted outright.
  escapepod carries its own golden tests pinning the same NumPy body
  (rnabioco/escapepod-rs#204), so nothing here changes what leech actually
  computes. `leech_core`'s `seq_banded_dp`, `extract_levels` and
  `rough_rescale_quantile` Rust bindings, which only ever served comparisons
  against that reference implementation, are also removed. ((#276))

- **`leech eval compare`, `leech eval importance` and `leech eval ablation`.**
  All three were wired to `src/leech/commands/analyze.py`, which imported
  `leech.analysis.*` — a package that was never committed. `git log --all`
  has no history for it. The commands' own module imported cleanly (its
  top-level imports were stdlib-only), so `leech eval --help` looked fine and
  only calling one of the three raised `ModuleNotFoundError`; nothing in CI
  ever invoked them. Removed the commands, their `cli.py` registrations,
  `commands/analyze.py`, and the corresponding docs. `leech eval test` is
  unaffected. Re-implementing feature importance or sequence ablation is a
  new feature with its own spec, not this fix. (#262)

Dead-code sweep (#277): every name below was grep-verified to have zero
readers in `src/`, `tests/`, `pipeline/` and `docs/` before removal, or was
moved into `tests/` because only the test suite called it.

- **Dependencies**: `nvitop` (required dependency, referenced nowhere) and
  `pymupdf` (`dev` dependency group, referenced nowhere). The `dev` extra's
  duplicate `ruff`/`ty` entries are deduped to one each. The `pod5` no-op
  extra alias is dropped from the `ci.yml`/`release.yml` install lines (the
  extra itself, `pod5 = []`, stays for one more minor per its own comment).
- **Constants** (`constants.py`): `DWELL_FEATURES`, `SIGNAL_FEATURES`,
  `KMER_RESIDUAL_FEATURES`, `NORMALIZATION_METHODS`, `DEFAULT_NORMALIZATION`,
  `DEFAULT_REFINE_ROUGH_RESCALE`, `LOSS_TYPES` — all unread. Also
  `logging_config.get_logger`, which had no callers (every module uses
  `logging.getLogger("leech.x")` directly).
- **Python API with no callers**: `io.bam_reader.BAMReader`,
  `io.reference.ReferenceManager`, `chunking.serialization.get_chunk_statistics`,
  and the `_rs_read_pod5_batch` Rust binding in `_rust_accel.py` (imported,
  never called).
- **Test-only API moved out of `src/`**: `io.pod5_reader.get_cached_reader`
  and `read_pod5_signals_batch` (production uses
  `read_pod5_signals_batch_cached`), the `POD5Reader(backend=...)` kwarg (a
  no-op backward-compat shim — the value was stored and never read),
  `preparation.encoding.seq_to_int` / `int_to_seq` / `one_hot_encode_sequence`,
  `io.bam_reader.collect_read_infos` (prepare's two-pass design uses
  `collect_read_infos_from_bam`/`iter_read_info_batches` instead),
  `chunking.serialization.ChunkNpzWriter` (both prepare paths use
  `ChunkSpool` directly; `save_chunks` remains as the byte-compat oracle),
  and `model_export.trace_model` / `serialize_traced_model` (the legacy
  TorchScript tracer — `export_model`/`torch.export` is the supported path).
  Each now lives as a local helper next to its only remaining caller in
  `tests/`.

### Fixed

- **BAM readers now accept the lowercase `cl` charging tag, not only uppercase
  `CL`.** The aa-tRNA-seq pipeline renamed the classifier's charging-score tag
  to lowercase `cl` so it would not collide with dorado's modified-base
  `MM`/`ML` tags; `ReadInfo` (`io/bam_reader.py`) only ever looked for `CL`, so
  every chunk from a reprocessed BAM got `cl_value = None` (written as the `-1`
  "missing" sentinel), silently zeroing the gradient on `--cl-regression`
  heads — observed downstream as a head that output 0.44-0.56 regardless of
  true charge. Both spellings are now read (`CL` preferred when a BAM somehow
  carries both), each accepting a scalar (`C`/`i`) or a one-element `B` array.
  `iter_read_info_batches` also warns once per BAM if none of the first
  `CL_TAG_CHECK_READS` reads carry either tag, and `data prepare` now logs the
  fraction of chunks that ended up with a real CL value. ((#254))
- **Bundle predict shares the single-model pipeline's chunk extraction and GPU
  submission instead of carrying its own copies.** `chunks_for_read` is now the
  one place the per-chunk array-building triplet (signal padding/cropping,
  sequence encoding, feature-window narrowing) runs for the Python serial
  extraction path, used by both `run_inference` and `run_bundle_inference` —
  before this, only the bundle copy applied dwell templates, and only the
  bundle copy skipped `prepare_signal_channels`'s `signal_len` padding/cropping
  on the raw signal itself (a real, if narrow, correctness gap found while
  unifying, not by design). `GpuBatchRunner` is the shared double-buffered,
  single-worker async GPU submission PR #253 introduced for predict, now also
  used by every one of `run_bundle_inference`'s three extraction paths (Rust,
  `num_workers>0`, serial) via a new `BundleScorer`. Bundle predict on the
  serial Python path picks up the same overlap-extraction-with-scoring
  speedup single-model predict already had.

  Fixed along the way: `run_inference`'s sequential-path GPU submission bound
  its scoring closure's `pending` dict by value at construction, so once
  `_finalize_mega_batch` rebound the name to a fresh dict for the next
  mega-batch (the mechanism that lets the async BAM-write thread keep draining
  the old one safely), every later mega-batch's predictions were computed and
  silently dropped instead of written — caught by a new parity test, not by
  inspection. ((#268))
- **One `InferenceSpec` resolver replaces four copies of predict's config-resolution
  logic.** `run_inference` and `run_bundle_inference` each carried their own
  ~90-line block resolving motif/anchor/base_justify, signal-map refinement,
  and the feature-window fallback chain; the two had drifted into real
  disagreements. `is_multiclass` was `num_out > 1` in predict but `> 2` in
  `eval test` and `model calibrate`, so a 2-output cross-entropy model got
  multiclass BAM tags from predict but binary Platt calibration from
  calibrate. `seq_encoding`'s missing-key fallback was `"signal_kmer"` in
  predict/eval and `"base_onehot"` in calibration/export — `"base_onehot"` is
  correct (it's the model classes' own default, not the CLI's), so every site
  now agrees on it. The Rust-path `refine_scale_iters` default was hardcoded
  `2` even for Remora models, which use `-1`. `_check_config_consistency` now
  takes click's real parameter source, so an explicit `--motif-offset 0` that
  disagrees with the checkpoint raises instead of silently losing to it. The
  feature-window resolver (`chunking.feature_window_from_metadata`) reads a
  whole corpus's column and asserts it is constant, rather than trusting chunk
  0 — training's own `_raw_chunk = train_dataset.chunks[0]` read was exactly
  that failure mode, generalized from issue #230. ((#269))
- **`leech model optimize --parallel > 1` now honors `--oversample-minority`.** `_grid_point_worker` used to hand-list a subset of `run_grid_point`'s parameters and had missed this one, so every grid point trained with minority oversampling silently disabled under `--parallel`, unlike the sequential path. The worker now forwards its whole `args` dict, which also closes off this class of bug for any future grid-search option. ((#270))
- **Bundle architecture configs no longer leak training-only fields.** `_TRAINING_PARAMS` (the denylist `_architecture_config` uses to strip training hyperparameters out of a bundle's stored config) was missing about 15 keys `config.json` now writes — `label_smoothing`, the newer augmentation and adversarial/CL-regression knobs, `checkpoint_metric`, `gpus`, and others — so those leaked into pairwise-model architecture comparisons and the config a bundle ships. `tests/test_training_advanced.py` now imports the real `_TRAINING_PARAMS`/`_architecture_config` instead of re-declaring a stale copy inline. ((#270))

- **BatchNorm models under `--gpus N` now sync statistics across ranks.**
  `_wrap_ddp` converts BatchNorm to `SyncBatchNorm` before the CUDA DDP wrap,
  so a BN-default architecture (`TCNDwell`, every `*BN*` ConvLSTM variant,
  `ResNetDwell`, `ConvOnly`, `TransformerDwell`'s feature conv,
  `NormMLPHead(norm_type=batchnorm)`) computes its running statistics over the
  full global batch instead of its own rank's shard
  (`--batch-size / world_size`). Previously silent: the run still converged
  and reported plausible metrics, just for a different recipe than the
  command line asked for, breaking the "same command line, same recipe at any
  `--gpus`" invariant for a norm-type grid search. Gated on CUDA rather than
  `world_size > 1` alone — SyncBatchNorm cannot run on CPU, and the
  conversion never touches the `--gpus 1` path or checkpoint keys. (#273)

- **`data prepare` no longer exits 0 on a run that lost every batch.**
  Previously a failed Rust batch was swallowed to an empty result, a per-read
  exception was `warning; continue`, and zero chunks extracted was a warning
  and a normal return — so a systematic failure (a Rust panic on every batch,
  a bad config, a dtype error) looked identical to "0 chunks, exit 0" plus N
  warnings in an sbatch log. The parallel dispatcher
  (`preparation/parallel.py`) now counts failed reads and failed batches per
  run and raises if any batch failed outright, or if more than
  `MAX_FAILED_READ_FRACTION` (50%, a module constant) of individual reads
  failed; `handle_prepare` now raises rather than warning-and-returning when
  zero chunks were extracted, on both the parallel and sequential paths. The
  "read yield" log line breaks out failed reads/batches from "no motif
  match" instead of folding them together. (#265)

- **A `PrepareConfig` corner that diverged the two prepare backends is now
  refused at construction.** `SignalConfig(refine_signal_map=False,
  signal_refiner=<refiner>)` — constructible through the Python API, not
  reachable from the CLI — gave the Python backend 3 more k-mer residual
  feature rows than Rust, since Python computed them off the refiner alone
  while Rust also required `refine_signal_map=True`. `SignalConfig.__post_init__`
  now raises `ValueError` on the combination rather than unifying it (Rust's
  own pipeline ties the residual computation to `refine_signal_map`
  internally, not just at the dispatch call site, so unifying would mean
  changing Rust rather than the Python driver). (#265)

- **`data prepare` no longer imports torch before `preparation/parallel.py`
  forks its worker pool.** `setup_random_seed`'s numpy/random seeding logic
  moved to a new torch-free module, `leech.seeding` (torch is now imported
  lazily, inside the function body, only when the seed call actually runs);
  `leech.model_loading` re-exports the name so training code is unaffected.
  Fork-after-torch-init is a known OpenMP hang hazard, and the CPU-only
  `data prepare` path no longer pays for a torch import at all. (#265)

- **AUROC and prediction probabilities were computed in float16 under
  `--mixed-precision`.** Under autocast the final `Linear` emits float16, and
  `torch.sigmoid` is not on autocast's fp32 promotion list (unlike `softmax`,
  which autocast already promotes on its own) -- sigmoid rounds to exactly
  1.0 above logit≈11 and keeps only ~3 significant digits near 0.5.
  `Trainer.train_epoch`/`validate` (`training.py`) and `evaluate_model`
  (`evaluation.py`) now cast logits to float32 before computing
  probabilities, or rank on the raw logits directly where the metric permits
  it (AUROC and a 0.5-probability threshold are both invariant to a
  monotonic transform); any array written to disk via `--emit-scores` is
  float32. **`val_auc` is the checkpoint-selection criterion, so this can
  change which epoch's checkpoint gets kept for any training run that passes
  `--mixed-precision`** — leech's own `train.smk` does not, but
  escapepod-models' production charging recipe does. (#264)

- **`predict`'s `torch.compile` never actually took effect.**
  `ModelInferenceWrapper` keeps `.model` and `.forward_module` as separate
  attributes so DDP can wrap one without the other, and `forward_batch()` —
  every real caller's forward path — dispatches through `.forward_module`.
  `run_inference`'s compile step reassigned only `.model`, so the compiled
  graph was built and immediately orphaned: every predict-path forward pass
  stayed eager despite the "torch.compile enabled" log line. Fixed by
  updating `.forward_module` too, the same way `training.py`'s DDP wrapping
  already does. (#264)

- **A `leech_core` build failure can no longer pass CI silently.** `ci.yml`
  and `release.yml` installed with
  `uv pip install -e ".[test,rust,pod5,onnx]" || uv pip install -e ".[test,pod5,onnx]"`,
  so a maturin/escapepod-signal build break silently dropped the Rust
  extension and the job stayed green with ~20 `pytest.importorskip("leech_core")`
  call sites across 8 test modules skipped — including
  `tests/test_backend_parity.py`, the parity net
  CLAUDE.md describes. The fallback is gone; both workflows now call one
  composite action (`.github/actions/install-with-rust`) so their extras
  cannot silently diverge again, and `tests/test_workflows.py` asserts no
  workflow reintroduces a `|| uv pip install` fallback.
- **`pytest -rs` skip counts land in the job summary.** A jump in skips (a
  dropped `leech_core`, or anything else) is now visible without opening the
  raw log. Both workflows call the same `.github/actions/pytest-skip-summary`
  composite action, for the same reason as the install action below: two
  copies kept in sync by a comment invite exactly the drift this issue is
  about.
- **`release.yml`'s `release` job now depends on `test`, and the release
  test install includes the `onnx` extra**, matching `ci.yml`'s coverage.
  Previously the build jobs alone gated the GitHub Release, and the release
  revision's test install skipped the ONNX export round-trip tests.
- **`cargo test` runs in the existing Rust lint job**, with new unit tests for
  `cigar_kind` (an unknown CIGAR op consumes neither query nor reference),
  `chunk_signal_kmer_inputs` (an underflowing window, a window past the end
  of the signal, and a `seq_to_sig` map shorter than the sequence it
  accompanies), and the `PipelineConfig` `kmer_win`/`dwell_width` derivations
  (`rust/src` had no `#[test]` at all before this). (#261)
- **The Python-callable test-only exports `_test_process_read` and
  `_test_ref_to_signal`** (used by `tests/test_rust_python_parity.py` and
  `tests/test_data_prep.py` to compare the Rust pipeline against the
  pure-Python reference) **are now gated behind a `test-utils` Cargo feature**,
  on by default everywhere. `_rust_accel.py` imports `_test_process_read` in
  the same `try`/`except` block as every real production symbol, so a build
  without the feature raises `ImportError` before any of them bind — the
  feature stays on for `release.yml`'s wheel build too until that import is
  split out, rather than shipping a wheel that silently loses Rust
  acceleration.

## [0.11.1] - 2026-09-12

### Changed

- **escapepod pin bumped v0.21.0 -> v0.24.3** (`rust/Cargo.toml` tag and the
  `escapepod` PyPI floor, moved together as always). Picks up upstream's DP
  speedups to `dp_step_with_dwell_penalty` — the exact function leech's own
  refinement preset (`RefineSettings::move_table_refinement`, which resolves
  to `RefineAlgo::DwellPenalty`) drives on every base of every chunk during
  `data prepare` and `predict`. Upstream measured roughly 8-11x on the DP
  loop itself (criterion) and +25.5% / +8.7% end-to-end wall clock across the
  contributing releases (v0.24.1, v0.24.3).

  **Not bit-identical to v0.21.0 output.** Two of the upstream changes
  (v0.24.1's cumsum-prefix-sum reordering, v0.24.3's halved `max_check`) are
  documented, deliberate correctness tradeoffs for `RefineAlgo::DwellPenalty`
  — escapepod's own real-data A/B saw up to 1.76% of reads shift `p_charged`
  by some amount and 0.025% flip a discrete call. A `data prepare` run
  against this release will not bit-match chunks prepared under leech
  <=0.11.0. leech's own Python/Rust backend parity is unaffected, since both
  backends call the same upstream function with the same settings. (#250,
  #251)

## [0.11.0] - 2026-09-07

### Added

- **Single-node multi-GPU training: `leech model train --gpus N`.** N
  data-parallel ranks on one node, opt-in, train only — `eval test` measured
  input-bound (53-79% GPU with every DataLoader worker pegged), so DDP buys it
  nothing and would only add risk to the path that produces the scores.

  **`--batch-size` stays the GLOBAL batch and is split across ranks.** The
  PyTorch convention is the opposite — per-rank, so the effective batch grows
  with the GPU count — and it is wrong here, because a leech run is one arm of
  a paired comparison: the same command line has to mean the same recipe at any
  `--gpus`, or every number already measured needs re-measuring. Splitting
  leaves the optimizer-step count, the LR schedule, `ClipGrad`'s quantile
  buffer and the `grad_accum_split` arithmetic exactly where they are.

  Measured on the production charging corpus (6.72M chunks, 36.5 GiB npz,
  2 epochs, one 4xA30 node):

  | `--gpus` | job wall | speedup | peak RSS |
  |---|---|---|---|
  | 1 | 24:31 | 1.00x | 40.6 GiB |
  | 2 | 16:40 | 1.47x | 88.3 GiB |
  | 4 | 10:53 | 2.25x | 157.6 GiB |

  2.25x rather than 4x because ~3 min of per-rank corpus load and the final
  eval do not shard. Memory is ~1:1 with the corpus per rank, so **`--gpus` and
  the job's `mem_mb` have to move together** or the second rank is OOM-killed
  during its load; `pipeline/workflow/rules/train.smk` scales both off one
  `train_gpus` key.

  Four things that would each have been silent: `WeightedRandomSampler` handed
  to N ranks gives every rank the *same* oversampled draw, so
  `DistributedWeightedSampler` shards one global multinomial and the union of
  the shards is exactly the single-GPU epoch; validation shards without padding
  and gathers before it scores, so the metrics are equal to the single-GPU
  numbers rather than close to them; the checkpoint keeps the single-GPU
  `state_dict` keys, since a `module.` prefix either fails to load downstream or
  loads nothing under `strict=False` and exports an untrained graph; and the
  auxiliary heads are wrapped individually, because they sit in the optimizer
  but outside the model and a DDP around the model alone never allreduces them.

- **Daily check that the two escapepod pins agree**
  (`.github/workflows/escapepod-sync.yml`). `rust/Cargo.toml` tags the
  `escapepod-signal` crate and `pyproject.toml` floors the `escapepod` PyPI
  package; they are one upstream released in lockstep, and leech drives both.
  Dependabot bumps the tag-pinned crate on its own schedule (#236) and cannot
  know the Python package has to follow, so merging one of its PRs leaves main
  skewed with nothing red. The check compares them daily and opens the matching
  bump rather than failing dependabot's PR, which would leave a human to do the
  second half by hand.

- **Dependabot PRs merge themselves once CI has passed**
  (`.github/workflows/dependabot-auto-merge.yml`). Not GitHub's native
  auto-merge, which needs `allow_auto_merge` and required status checks on
  `main` to mean anything — without required checks it merges immediately
  rather than waiting for CI. Triggering on `workflow_run` makes "CI finished
  and it was green" the entry condition instead. `escapepod-signal` and any
  major bump stay with a person: the first because its PyPI twin has to move in
  the same commit, the second because a green suite says the tests still run,
  not that the semantics held.

### Fixed

- **Weighted `CrossEntropyLoss` is normalized by the global summed weight under
  DDP.** Every other loss in the trainer reduces by element count, which equal
  shards make exact; `CrossEntropyLoss(weight=...)` divides by the summed weight
  of the samples it sees, so each rank normalized by its own shard's class
  composition and the averaged gradient was the single-GPU one only when the
  shards happened to draw alike. 8% off on a fixture whose shards differ, with
  nothing raised.

- **DataLoader workers fork inside spawned ranks.**
  `multiprocessing.spawn.prepare` forces a spawned child's default start method
  to match how it was created, so every DataLoader a rank built pickled the
  dataset's stacked tensors through `/dev/shm` instead of COW-sharing them —
  voiding the invariant those contiguous buffers exist for. It surfaces nowhere
  near the cause and does not look like memory: shm pages are charged to the
  cgroup but not to RSS, so the run died at 176 GiB RSS against a 244 GiB
  allocation, in the fourth rank's *validation* loader, as `No space left on
  device`. Fixing it took the same run to 157.6 GiB.

- **Spawned ranks configure their logging.** `setup_logging` runs in the click
  entry point, which a rank never reaches, so the `leech` logger had no handler
  and every INFO line was dropped — including rank 0's, where the effective
  batch, the sampler statistics and the encoding-fallback warning are reported.
  The run worked and said nothing about itself.

### Changed

- **escapepod moved to v0.21.0 on both backends** — the `escapepod-signal`
  crate and the `escapepod` PyPI package together, since a skew between them
  lets the two prepare backends compute different dwells and different
  level-derived features from the same read (the divergence behind #193).
  Validated with `tests/test_backend_parity.py` against a `leech_core` actually
  built on v0.21.0; a compile only says the API still exists.

### Internal

- `tests/test_workflows.py` fails when a GitHub Actions workflow does not
  parse. Nothing else in the repo reads those files, and a scheduled workflow
  that never fires is indistinguishable from one with nothing to report.

## [0.10.0] - 2026-08-30

### Fixed

- **Exported ONNX graphs load in a runtime that is not PyTorch.**
  `charging_tcn_rna004@v0.1.0` shipped from this exporter with a graph no
  released `escpod` binary could load — tract parses it and then gives up
  during shape analysis (rnabioco/escapepod-models#96). onnxruntime loads it
  fine, which is why `verify_onnx` had nothing to say and the failure surfaced
  at integration rather than at build time: *"it exports and round-trips"* is a
  weaker claim than *"a runtime can load it"*, and only the second one ships.

  Two independent causes, both measured against tract 0.23.5 through the load
  path `escapepod_classify` actually uses:

  - **`adaptive_avg_pool1d` with an output size that does not divide the
    input** (390 -> 11 here). The dynamo exporter open-codes it as
    `Unsqueeze -> Transpose -> GatherND -> Transpose -> Where`: a rank-8 gather
    over an all-constant index and mask, which tract refuses pinned, unpinned,
    and with `value_info` cleared. No post-hoc rewrite helps.
    `models.components.AdaptiveAvgPool1d` now writes the same arithmetic as one
    matmul against a constant `[L_in, L_out]` segment-mean matrix, using
    PyTorch's own bin rule (upsampling included — `ResNetDwell` pools 4 up to
    11), in float32 outside autocast so the accumulation matches the aten op
    under AMP. Agreement with the aten op is 2.4e-07 over a grid of lengths and
    output sizes. One implementation, so the registry layer, `resnet_dwell`,
    `transformer_dwell` and the `tests/reference_*` oracles move together and
    the config-vs-reference parity tests stay bit-exact. `SignalCNN`'s
    `AdaptiveAvgPool1d(1)` is untouched: 1 divides everything and exports as
    `GlobalAveragePool`.
  - **`value_info`.** Dynamo writes one entry per intermediate — 667 for this
    model — carrying the batch axis as the *symbol* `batch`, because that is
    what `dynamic_axes` asked for. A consumer that pins the batch then cannot
    unify, and tract fails at the first convolution. `strip_value_info` drops
    them, and `export_onnx` always calls it. Nothing needs them: every runtime
    re-infers, `onnx.checker` is satisfied, and every graph escpod loads today
    has zero. Initializers are untouched, external data references included.

  Measured on the shipped `TCNDwellResidualLN` weights, no retrain: 479 -> 319
  nodes, `GatherND` 2 -> 0, `Gather` 76 -> 0; tract loads, optimizes and runs at
  batch 1 and 32 (was: five distinct failures), max |dlogit| 5.72e-06 against
  torch over 256 real chunks with 0 decision disagreements; onnxruntime vs torch
  1.335e-05 over 4096 real chunks (shipped graph: 1.4305e-05).

### Changed

- Numerical output moves by ~2.4e-07 for the architectures that use a
  non-dividing adaptive pool (`ResNetDwell`, `TransformerDwell`, the TCN family
  and any config using the `AdaptiveAvgPool1d` registry layer). Same weights,
  same decisions — existing checkpoints load and predict as before, but exact
  float equality with a v0.9.0 run does not hold.

### Documentation

- The exporter's case for the dynamo path is re-measured rather than inherited,
  since the pool no longer emits an aten adaptive pool and that could have
  retired the reason. It did not: `dynamo=False` still refuses both the aten
  pool and leech's replacement, because `torch.jit.trace` turns `.shape[-1]`
  into a Tensor and takes the dynamic-length fallback. A test pins it.

## [0.9.0] - 2026-08-26

### Added

- **`leech.crf.evaluate`: decode a corpus, match it to references, report per
  group.** The generic half of CRF evaluation — what a *panel* is (which classes
  exist, which share a flowcell) stays with whatever defines the panel; what
  arrives here is a reference set, a grouping and a corpus.

  Three rules it holds rather than leaving to callers, because each produces a
  plausible-looking wrong number:

  - **Match what the model emits.** `emitted_references` applies
    `target[state_len:]` once. Scoring against full-length targets forces
    `state_len` leading deletions into every alignment, which inflates every
    distance *and compresses the margin* — an aligner puts those deletions where
    they help most, discounting wrong references more than the right one.
  - **Report per group.** When classes are crossed with batch, one pooled table
    measures batch. `balanced_recall` takes the grouping as an argument (only
    the caller knows whether their classes are confounded) and **raises** when
    no group has reads, because a null headline serializes fine and ships.
  - **Balanced, not raw.** A pooled accuracy over unbalanced classes is
    dominated by the deepest class.

  `lev_vs_refs` scores one decode against the whole reference set at once, which
  is the shape of every evaluation loop; scoring R references one at a time is R
  DP tables per read. Its vectorisation recovers the serial insertion term
  exactly (`j + cummin(tmp[k] - k)`), and that identity is asserted against the
  scalar implementation on random strings rather than assumed. edlib is used
  where importable, with the pure-Python fallback kept under its own name so a
  test compares the two rather than comparing edlib with itself.

  Validated end to end on the production ldx corpus: 16 references at emitted
  length 44 from 48, 4000 held-out reads decoded, and per-flowcell reporting
  that correctly finds 8 classes in each — the pilot's code-flowcell confound,
  which is exactly why pooling would be wrong.

- **ONNX export, for the classifier arms and the CRF encoder** (#217).
  `leech model export --format onnx` beside the existing `--format torch`
  (unchanged default), and `leech.crf.export.export_crf_onnx`. `torch.export`
  makes a model loadable by anything with PyTorch and by nothing else; a runtime
  consuming ONNX — which is what escapepod-rs runs — could not load a leech
  model at all.

  Both use the **dynamo exporter at opset 18**. `dynamo=False`, the obvious
  first attempt, fails on these architectures with an `adaptive_avg_pool1d`
  error that reads like a model problem and is an exporter limitation; that is
  documented where someone will hit it, and a regression test pins it.

  Each export writes a **contract** beside the graph, carrying the two things a
  consumer needs and cannot recover from it: which input is which (including
  that the `signal_kmer` sequence input is built in the dataset, not the model,
  and that `leech-core` ships that encoder), and what the output means — a
  single BCE logit, not a two-class softmax. The CRF's contract additionally
  carries standardisation, which is in neither the config nor the checkpoint,
  and its emitted references (`target[state_len:]`), computed from the
  `state_len` the encoder declares.

  Verified across the serialization boundary rather than in process:
  onnxruntime against torch, 3.58e-07 for the CRF encoder against a float32 eps
  of 1.19e-07.

  New `onnx` extra (`onnx`, `onnxruntime`, `onnxscript`). CI installs it so the
  round-trip tests run rather than skip.

- **`leech model train-crf`**, the CLI for the CTC-CRF trainer. Sits beside
  `model train` rather than in a group of its own: it is the same workflow step,
  a different task. Every `CrfTrainConfig` field is exposed, and a test asserts
  each option actually reaches the config — a click option that silently does
  not is how a sweep ends up running the default every time.

  The summary reports the emission rule (`target_len -> emits target_len -
  state_len`) because widening the window to get a longer decode is the mistake
  it prevents, and prints a second table only when the run discarded steps or
  saw non-finite gradients, since a discarded step is otherwise invisible.

- **`leech.crf.training`: a CTC-CRF trainer.** `CrfTrainer` runs the schedule
  and writes `model.pt` plus a `model.json` sidecar. The sidecar is not optional:
  the standardisation constants live in neither the architecture config nor the
  checkpoint, so weights alone cannot be used correctly.

  Separate from `leech.training.Trainer`, which is classification-locked through
  `pos_weight`, `num_out`, BCE/focal/CE and AUROC/F1 checkpointing — a sequence
  task shares none of it, and forcing it through would put the production
  classifier path at risk. The decisions are split out as plain functions
  (`compute_standardisation`, `apply_quality_gate`, `resolve_split`,
  `encode_targets`, `select_checkpoint`) so they are testable without a GPU; the
  loop is mechanical, the decisions are where runs go wrong quietly.

  Verified against production data, not just fixtures: standardisation over the
  391,174 x 3000 ldx corpus reproduces the shipped model's recorded constants
  (61.8216743766 / 9.5716818880) with a delta of **0.000e+00** on both, and the
  train/test counts match what `plan_corpus` derives independently from the
  manifest (283,296 / 107,878). A two-epoch GPU run trains at ~40 s/epoch with
  loss falling 0.4446 -> 0.0639.

- **`leech.crf.corpus`: cut a CRF training corpus from a manifest.**
  `plan_corpus` decides which reads and in which split, touching no POD5;
  `build_corpus` extracts their signal, streaming it to a memory-mappable
  `<out>_X.npy` beside a `<out>_meta.npz`. The signal is never held in RAM as a
  whole — an 80-plex corpus is tens of gigabytes, and the memmap is what makes
  the size a disk question instead of an allocation that fails.

  The two stages are separate because everything subtle is in the plan, and a
  corpus planned wrongly still trains and still reports a number. Four rules,
  each pinned by a test: a cap only caps if every class can reach it
  (`per_group="auto"` is the rarest class's *trainable* depth, with the test
  fraction reserved first); the split is carved before capping and ranked per
  class globally across batches, since per-`(batch, class)` ranking multiplies
  the cap by the batch count whenever classes are crossed with batch; batches
  are interleaved rather than concatenated, or the whole held-out set comes from
  whichever batch sorts first and the headline number measures batch; and
  sharding happens after planning, so every shard keeps its share of one global
  split. Extracting nothing, or less than half the plan, is a hard error with a
  different message for each — the causes differ, and a 0-row corpus otherwise
  exits cleanly and reaches a GPU job.

  Validated against the production ldx manifest: 1,139,602 rows plan to 391,174
  reads at `chunk=3000`, the same count escapepod-models' extractor reports for
  that input, with the training pool balanced exactly across all 16 groups and
  held-out reads drawn from both flowcells.

  `load_corpus` / `load_corpus_meta` read both this layout and the legacy
  single-`.npz` one, so corpora written before the split layout keep loading.

### Changed

- **The signal-level k-mer encoding comes from escapepod-signal** rather than
  being held here (escapepod-rs#271 / #272; requires escapepod 0.16.0).
  `rust/src/encoding.rs` and `sequence_to_int` are now calls into
  `escapepod_signal::seq_encoding`.

  leech held the only copy of this rule, inside a `crate-type = ["cdylib"]`
  Python extension module — so a native runtime for a leech `signal_kmer` model
  could not link it and had to transcribe it, which is a second definition that
  diverges silently. It is also the natural pair to `escapepod_signal::mapping`,
  which *produces* the base-to-signal map the encoding consumes: the producing
  half was already upstream and the consuming half was not.

  This is a delegation, so the only acceptable outcome is identity: 198 parity
  tests pass unchanged, including `test_backend_parity.py`, which compares every
  array in the npz between the Rust and Python backends against a Python
  reference this change does not touch.

  The k-mer *context slice* delegates too, via `sequence_bases_with_context`
  (escapepod-rs#274, escapepod 0.16.1). It could not at first: leech needs the
  window as **bases**, since the corpus serializes `sequence_with_kmer_context`
  as a string, where upstream only offered ints. Upstream now exposes both forms
  over one windowing rule, with `sequence_to_int(bases) == ints` pinned by a
  test there — so the three halves of the signal-level k-mer path (the map, the
  window, the encoding) all live in `escapepod-signal` and none is duplicated
  here.

  That third one is the highest-stakes of the three: it is where `before` and
  `after` are not interchangeable, and swapping them displaces every k-mer
  silently because the encoder only sees the total width. It is also the most
  directly checkable — `sequence_with_kmer_context` is one of the fields
  `test_backend_parity.py` compares array-by-array between backends.

  Only `rust/Cargo.toml`'s git tag moves to v0.16.1; the `escapepod` Python pin
  stays `>=0.16.0`, because the new function is in the Rust crate and not in the
  Python bindings.

### Fixed

- **`signal_kmer` degraded to `base_onehot` on the strength of one chunk, and
  the checkpoint did not record that it had** (#230). Three separable defects
  that combined into a run which finishes, looks fine, and trained on a
  different model input than was asked for.

  The `--seq-encoding` default is `signal_kmer`, so a corpus written by one
  leech version and read by another that finds no base-to-signal maps warns and
  carries on. That reached production through a project running two pixi
  environments: merges ran from the updated one, training from the stale one,
  and eight arms trained on `(4, kmer_len)` instead of `(36, signal_len)`. They
  were caught only because an unrelated memory ceiling OOM-killed the jobs; at
  the previous ceiling all eight would have completed with AUROC values in the
  right range from the wrong representation.

  - **The decision was made from chunk 0.** It is now a whole-corpus count —
    one vectorised pass over the CSR offsets and the context column, data
    already in memory — and the message says what fraction is affected. Chunk 0
    was wrong in both directions: one empty first row flipped a whole corpus to
    `base_onehot`, and a corpus whose first row was fine encoded every later row
    that had no map from data that isn't there. Those came out as **all-zero
    sequence channels**, per chunk, with nothing raised and nothing logged —
    the one defect of the three that was still silent rather than loud.

    A corpus carries the maps for every chunk or for none. None is the
    version-skew case the fallback exists for; anything in between is damage,
    and it now raises rather than resolving, because both available answers are
    the same silent representation change — encoding the uncovered rows anyway
    gives them the all-zero channels above, and switching the whole corpus on
    the strength of a few bad rows throws the encoding away for every good one.
    `--seq-encoding base_onehot` reads such a corpus if that is what you want.
  - **An encoding named on the command line is no longer substituted.**
    `--seq-encoding signal_kmer` over a corpus that cannot supply it now stops
    the run; taking the default still falls back, which is the case the fallback
    exists for. `--encoding-fallback` / `--no-encoding-fallback` overrides the
    choice either way (`LeechDataset(allow_encoding_fallback=...)` in code).
  - **The config records what the run used, not what it asked for.** The model
    is built from `LeechDataset.effective_seq_encoding` and `config.json` stores
    it, so a fallen-back arm is auditable after the fact — one field, where
    before there was no way to find out at all. That also keeps #217's ONNX
    contract honest: it is derived from the same config, and exists precisely so
    a non-Python consumer can trust the input spec. A config that misstates its
    encoding is refused at export rather than published, which
    `test_onnx_export.py` now pins.

  Before this, the middle state was the worst of the three: the dataset half
  fell back and the model half did not, so a run died at the first forward pass
  with a channel-count `RuntimeError` naming neither the corpus nor the
  encoding. Now the two halves agree, and the disagreement is reported where it
  happens.

- **CRF training: the batch order no longer replays the split's shuffle.**
  `resolve_split` seeds a generator from `seed`, and on the corpus-split and
  held-out-batch paths it shuffles an array of the *same length* the epoch loop
  goes on to shuffle. `CrfTrainer.train` then opened a second
  `default_rng(seed)`, which replayed that generator's first draw exactly — so
  epoch 1 trained on `pi(pi(train))`, a batch order determined by the split
  rather than independent of it, and every later epoch was the split stream
  shifted by one.

  Nothing about a run looks wrong when this happens: the order is still a
  permutation and the loss still falls, which is why it needed a test rather
  than an eye. `epoch_order_rng` spawns a distinct stream from the same seed,
  so runs stay reproducible and the two orders are independent.

  This changes which batches a given seed sees, so numbers from a seed will not
  reproduce across this release. Batch order alone moves a 32-epoch run's final
  training loss by more than 2x — measured on this corpus with one loop body and
  only the RNG stream varied — so treat a seed as one draw from that spread,
  not as a fixed point.

- **The k-mer context padding branch was compared by nothing.** At the default
  `signal_context=(200, 200)` no fixture read's context window runs off the end
  of the read — 0 of 18 chunks contain an `N` — so `test_backend_parity.py`,
  which otherwise compares every array in the npz between the two `data prepare`
  backends, only ever exercised the in-range path.

  That is the failure shape this stack keeps hitting: a golden that missed a
  wrong fallback because all 19 fixture reads took the other branch, caught only
  against a real corpus in 4 reads out of 842. It mattered more once the
  windowing became a call into escapepod-signal (#222), since the two sides pad
  against bounds that *sound* different (`len(sequence)` in Python, the sequence
  slice in Rust) and nothing compared them where it shows.

  `test_kmer_context_padding` widens the signal window until the branch is
  reached (9 of 18 chunks at 2000, all 18 at 6000) and asserts the padding
  actually happened — without which a fixture change that stopped producing edge
  chunks would leave it passing while testing nothing. The backends do agree,
  and now demonstrably rather than by inspection.

## [0.8.0] - 2026-08-25

Minor rather than patch: one new capability, no change to anything that
existed. Everything in 0.7.0 behaves identically — `leech.crf` is additive, and
nothing outside it was touched.

### Added

- **`leech.crf`: CTC-CRF sequence models — encoder, training objective and
  decode.** A second task alongside the chunk classifiers: where a classifier
  maps a signal window to a label, a CRF maps one to a *sequence*, over
  `n_base ** state_len` states whose Viterbi traceback emits one base per move.
  Ported unchanged from `escapepod_models.crf`, which now imports it from here.
  The formulation is ONT's, introduced in bonito; the architecture is
  SeqTagger's published parameters (Genome Res 35:956). The equivalence checks
  that prove it correct stay in escapepod-models, where the reference
  implementation is available to run as the oracle. The port is pinned by an A/B against
  the pre-move copy: encoder forward, loss forward *and* backward, the analytic
  forward-backward's posteriors, and the decoded strings are all bit-identical
  on CPU and on GPU (Triton kernels included).

  Contents: `CrfEncoder` (3 convs -> 5 alternating LSTMs -> linear -> tanh/scale
  -> per-state blank splice), `CtcCrfLoss` with an analytic forward-backward
  that replaces a 300-step autograd replay with one elementwise multiply,
  optional Triton lattice kernels, the two-pass Viterbi `decode_batch`, and the
  packaged architecture config `leech/crf/configs/crf_ctc.toml`.

  The subpackage imports **only torch and numpy, and only on demand** — the
  config path is eager and the rest is lazy (PEP 562, as in `leech.models`), so
  `from leech.crf import DEFAULT_CONFIG` costs no torch import. That is what
  lets escapepod-models install leech `--no-deps` into a conda-forge pixi
  environment, and it is enforced by `tests/test_crf_package.py`.

  Not included yet: the trainer, the ONNX export, and the corpus paths.

- **`leech.crf.manifest`: the seam between a corpus's vocabulary and its signal.**
  One table, one row per read — `read_id, pod5, anchor_end, target` plus optional
  `label`/`group`/`batch`/`quality_score`/`quality_margin`/`split` — and nothing
  about where those facts came from. `target` is the *resolved* sequence: a class
  name may ride along in `label` for reporting, but nothing here looks one up.
  Everything above the manifest is vocabulary (panels, codes, oligos, gates) and
  belongs to whatever project defines it; everything below is signal ML.

  Two rules it exists to enforce, both silent when broken. Label quality travels
  as **numbers, never a `keep` boolean**, so the gate stays sweepable at training
  time — gating one panel's labels moved accuracy from 0.875 to 0.97, and a
  boolean decided at extraction would mean re-cutting an 8 GB corpus per
  threshold; `quality_coverage()` reports partial scoring, because an unscored
  read cannot pass a gate and is dropped without a word (this once cut a corpus
  to a non-random 13.5%). And `check_geometry` **raises** on a window too short
  to hold its target rather than warning, because a short window trains,
  converges, and quietly discriminates on fewer bases than designed.

### Fixed

- **README claimed 20 model architectures; the registry has 29.** The count had
  not moved as families were added. It also did not mention the CRF task at all,
  which is now a section of its own.

## [0.7.0] - 2026-08-25

### Fixed

- **Optional text fields wrote `None` as the literal string `"None"`.**
  `chunk.get("label", "")` returns the default only when the key is *missing*,
  so a key present with the value `None` — which is what `data prepare`
  produces when `--label` is not passed, and what `load_chunks` produces for an
  absent source group — reached `np.array(..., dtype=str)` and was stringified.
  Two consequences: an unlabelled prepare stored the label `"None"` for every
  chunk, and a save/load round trip was not idempotent (`"" -> None ->
  "None"`), so merging a corpus renamed its empty source groups to a group
  *called* `"None"` — which `--balance-groups` then weighted like a real one,
  and which pairwise relabelling (matching on the stored label) matched
  against nothing, leaving `label_int` at -1 so the dataset dropped those
  chunks. `None` is now written as `""`, which is the convention every reader
  already honours. **Corpora written before this fix keep their `"None"`
  strings** — the readers are not changed to reinterpret them, because a group
  legitimately named "None" would then be silently destroyed. Check with
  `np.load(f)["source_groups"]` and re-prepare or rewrite if affected.
- **Calling `run_inference` twice in one process could hang forever.** The
  sequential path shut its `ThreadPoolExecutor`s down with `wait=False`,
  leaving worker threads alive past the return; the parallel path then forks an
  `mp.Pool`, and a fork inherits the memory of a process with running threads —
  including any lock those threads hold — but not the threads themselves, so
  nothing releases it. `num_workers=0` followed by `num_workers>0` deadlocked
  with no error and no timeout. The CLI never hit this (one predict per
  process); anyone scripting the Python API did. The pools are drained by that
  point anyway, so they now shut down with `wait=True`.
- **`data merge --k-fold` crashed on multiclass inputs.**
  `merge_and_kfold_split_multiclass` carried its own inline copy of the merge,
  and that copy never learned about the CSR base-to-signal members added in
  0.6.8 — it masked `seq_to_sig_values` (one row per map *entry*) with the
  per-chunk mask and raised `IndexError: boolean index did not match indexed
  array`. Every k-fold multiclass merge of a corpus written by the current
  `save_chunks` failed. It now calls the shared `_merge_arrays_by_split`, like
  the binary k-fold path always did. No test covered any merge entry point,
  which is why the drift shipped; `tests/test_splitter_merge.py` now covers all
  four.
- **Merging corpora with different member sets wrote a misaligned column.**
  An input missing `focus_signal_pos` (or the residual channel) contributed no
  rows for that member but full rows for every other one, and nothing checked
  the row counts agreed. Depending on input order the result either raised
  `IndexError` on load or — silently — gave every affected chunk another read's
  focus position, and so the wrong asymmetric signal crop. Mismatched inputs are
  now rejected up front, naming the file and the missing member, and every
  output member is asserted to have one row per chunk before it is written.
- **The per-base mean absorbed any signal past the end of the map.**
  `np.add.reduceat` segments on starts alone and runs its final segment to the
  end of the array, so `level_mean` for the last mapped base summed the whole
  tail: a map of `[0, 3, 6]` over ten samples reported 135.33 instead of 2.0.
  Median, std and range come from the explicit loop over both boundaries and
  were always right, which is why nothing caught it. Python fallback only
  (`HAS_RUST` False) — what an install without the `rust` extra runs, and what
  any caller of the exported `compute_signal_levels` with a partial map gets.
  Values on a map that covers its signal are bit-identical to before.

- **`LeechDataset` no longer holds three copies of the corpus while it loads**
  (#211). `load_chunks` read every npz member, the tensorize loop built one
  tensor per chunk from them, and `torch.stack` allocated the whole contiguous
  output while that list was still alive — a 41 GB npz peaked at 116 GB and
  hit the 120 GB cgroup limit before epoch 1. The fields now fill a
  preallocated tensor in bounded batches (`torch.stack(..., out=)`), and the
  arrays are read from the npz in row blocks rather than materialised, so the
  numpy source is never resident alongside the tensors built from it. Measured
  on a 300k-chunk corpus (1.8 GB npz, 1.6 GB of output tensors): peak RSS
  6.19 GB -> 2.36 GB, load time 21.5 s -> 19.7 s, tensors bit-identical.
- **Only the members a run consumes are decompressed.** `signal_residuals_flat`
  is skipped for `--signal-mode signal`, `features_flat` for models without a
  feature branch, and the base-to-signal maps unless `--seq-encoding
  signal_kmer` asks for them — up to 20 GB of decompression that used to
  happen on every load regardless.
- **Chunk metadata is stored as columns, not a dict per chunk** (#211). The
  dicts measured 780 bytes each — 5.2 GB for a 6.7M-chunk corpus — holding a
  handful of small integers and a few hundred distinct strings. `ChunkTable`
  keeps the npz's own arrays (text packed to bytes, integers narrowed) and
  hands out a row view on demand: 112 B/chunk measured, with no conversion
  transient, and `dataset.chunks` still reads as a sequence of mappings.
- **`load_chunks`'s docstring no longer claims the data is memory-mapped.**
  `np.load` never maps a zip member, compressed or not; it is always a full
  read, which is what made this path look lazy when it was not.

### Changed

- **Merging chunk files with different member sets is now an error.** It used
  to produce a corpus that was silently wrong (above). Corpora prepared by
  different leech versions must be re-prepared, or merged within their vintage.

- **`seq_to_sig_maps` is stored as `seq_to_sig_values` + `seq_to_sig_offsets`**
  (CSR: row `i` is `values[offsets[i]:offsets[i+1]]`) instead of a pickled
  object array. The old member cost one Python ndarray per chunk to unpickle
  and could not be read in row blocks. `load_chunks`, `data merge` and the
  dataset still read the legacy member, so existing corpora stay valid — but a
  file written by this version and read by leech <= 0.6.7 has no
  `seq_to_sig_maps`, so a `signal_kmer` run on that older version falls back to
  `base_onehot` (with the warning it already emits).

### Performance

- **`prepare` writes the corpus as it is extracted instead of accumulating it.**
  Both backends used to extend one list until every batch was done and only
  then call `save_chunks`, so peak held the per-chunk dicts, their arrays, and
  the stacked copy at once. Batches now spool to disk through `ChunkSpool` and
  the `.npz` is assembled at the end. Measured on 100k chunks / 231 MB of
  arrays: peak **2.46x -> 0.27x** of the payload without a split, **2.17x ->
  0.25x** with one, at unchanged wall time. The corpus is written twice (spill,
  then `.npz`), so the output directory needs room for it twice over; both
  paths log this at the start of a run.
- **`save_chunks` no longer duplicates every field it stacks.**
  `np.stack(...).astype(np.float32)` copied the array it had just built —
  `astype` copies by default, and the chunks were already float32 — and every
  stacked member was held until `np.savez` returned. Members are now stacked
  and written one at a time with `copy=False`: peak **1.99x -> 0.97x** of the
  payload (100k chunks), and `np.stack(200k x 540).astype(...)` alone drops
  824 MB -> 443 MB.
- **The merge holds one output at a time, not the whole corpus.**
  `_merge_arrays_by_split` accumulated every sliced array for every split
  across every input, then concatenated with all of it still alive. It now
  counts kept rows in a header-only first pass, preallocates one array per
  output member, and fills from `iter_npz_row_blocks`. 240k chunks / 661 MB,
  4 inputs to 3 splits: peak **1.80x -> 1.10x** of the payload, wall 9.04 s ->
  6.71 s. The k-fold multiclass path no longer caches every input file in RAM
  either: 120k chunks, `k_fold=3`, peak **3.95x -> 2.07x**.
- **`LeechDataset` builds its tensors a row block at a time.** The tensorize
  loop ran per chunk — one `torch.tensor` per label, one `np.stack` per
  signal/residual pair, one row view per chunk — over arrays that arrive in
  blocks of ~1,500 rows. Metadata now comes off the `ChunkTable` columns in one
  slice per block and only signal and features are handled per block. Measured
  on 200k chunks with production shapes (540-sample signal + residual, 12x21
  features): construction **57.7 -> 26.3 us/chunk** with `signal_kmer`,
  **66.9 -> 23.7 us/chunk** with `base_onehot`, peak RSS unchanged (1.99 ->
  1.95 GB). 2,216 output tensors across 28 option combinations are
  bit-identical.
- **The loader fetches a batch at a time.** `LeechDataset.__getitems__` returns
  an already-collated batch and `collate_fn` passes it through, replacing 256
  per-sample `__getitem__` calls and a `torch.stack`. Batch 256,
  `num_workers=0`: **100,959 -> 925,425 chunks/s**. Per-sample randomness in
  augmentation is preserved; cross-layer shift/time-mask and the list-fallback
  path still go per sample. `signal_kmer` gets the construction win but not the
  loader win — its per-sample `encode_signal_kmer` still dominates.
- **Splitting reads are mapped to splits in one pass.** The masks were built
  with a `str()` comprehension over the whole read-id column plus one
  membership comprehension per split. 500k rows over 3 splits: **756 -> 176 ms**.
- **Inference stages its host-to-device copies through pinned memory.**
  `np.stack(...)` then a synchronous `.to(device)` from pageable memory blocked
  the GPU thread for the whole copy. Batch 512 on an A30: the copy itself is
  **1.31x** faster for `base_onehot` and **1.85x** for `signal_kmer` (42.5 MB
  per batch). End-to-end `predict` moves 1.0-1.03x — it is extraction-bound —
  so this shows up only when the GPU thread is the bottleneck.
- **`ReadInfo` rebuilds the reference sequence on demand.**
  `get_reference_sequence()` ran in the constructor for every read whether or
  not the run was reference-anchored. Construction drops **6.45 -> 4.80 us** on
  139 nt reads and **43.8 -> 10.5 us** (4.2x) on 6.8 kb reads. The value is
  still materialised before pickling, so the multiprocessing prepare path is
  unaffected.

### Internal

- **One batch accumulator instead of three.** `single.py`'s two extraction
  paths and `bundle.py` each carried their own four parallel buffers, size
  check, flush and mega-batch write. `BatchAccumulator` and
  `prepare_signal_channels` are now shared; `single.py` drops 1400 -> 1259
  lines. Output BAMs are byte-identical across {multiclass, binary, bundle} x
  {rust, python} x {0, 2 workers}.
- **The four merge functions share their common shape.** `_collect_read_index`,
  `_assign_splits`, `_assign_kfold_splits` and friends replace four copies of
  scan-ids / assign / merge / build-result. Public signatures and returned
  dicts are unchanged; outputs verified member-for-member identical across 17
  scenarios.
- **Feature channel order is resolved once per read**, not rebuilt per chunk
  from a dict merge inside `get_chunk`. The order is unchanged and now pinned
  by name, by row, and by value against the Rust pipeline's own order.
- **The tally passes over chunk metadata read columns.** `max(label_int)`,
  the source-group and label counts, the sampler weights and `_crop_starts`
  each built a row view per chunk. 200k chunks: `max(label_int)` 97.9 -> 0.03 ms,
  the focus-position loop 124.2 -> 0.08 ms.

## [0.6.7] - 2026-08-24

Promotes `0.6.7-rc.1` unchanged — no commits landed between the two tags. The
release candidate exercised the new PyPI path end to end, so this is the first
version installable with `uv add "leech[rust]"` / `pip install "leech[rust]"`
rather than from a checkout.

### Added

- **`leech` and `leech-core` publish to PyPI automatically on a `v*` tag**
  (#210), via Trusted Publishing (OIDC) — no API token, no repository secret.
  Publishing was previously a manual `uv publish`, and `leech-core` was never
  published at all, so the `rust` extra could not resolve for anyone outside
  the workspace.
- **Two release gates.** `check-version` fails the tag before anything builds
  if it disagrees with either declared version — a PyPI upload cannot be
  replaced, so a wrong version reaching the index is permanent. `test` runs the
  suite at the tagged revision, which nothing did before: CI triggers on pushes
  to `main` and on PRs, never on a tag.

### Changed

- **`leech-core` ships one stable-ABI wheel per platform** (pyo3 `abi3-py312`)
  rather than one per interpreter, so a new CPython release no longer needs a
  new `leech` release to get a wheel. Wheels cover manylinux x86_64 and
  aarch64; other platforms build from the sdist, which needs a Rust toolchain
  and network access to github.com.
- **The `rust` extra pins `leech-core` exactly.** `check_rust()` only *warns*
  on a mismatch, so for a PyPI install the pin is the only thing preventing a
  current `leech` from pairing with a stale extension — the hazard that let
  `leech_core` sit at `0.3.0` across ten releases.

### Fixed

- **A correctly paired pre-release reported a version mismatch.** The two
  halves report versions in different dialects: `leech`'s through
  `importlib.metadata` in PEP 440 normal form, `leech_core`'s from
  `env!("CARGO_PKG_VERSION")` as literal Cargo semver. A final release spells
  the same in both, so the raw `==` looked correct until the first
  pre-release — where it warned on every install and failed the new `test`
  gate, making pre-releases unpublishable. Found by the `0.6.7-rc.1`
  rehearsal.

## [0.6.7-rc.1] - 2026-08-24

First release candidate. `leech` is public, and both distributions now publish
to PyPI automatically from a `v*` tag — this rc exists to exercise that path
end to end before a final release depends on it. It is a pre-release, so
`pip install leech` will not resolve to it.

### Added

- **`leech` and `leech-core` publish to PyPI on tag** (#210), via Trusted
  Publishing (OIDC) — no API token, no repository secret. Install with
  `uv add "leech[rust]"` or `pip install "leech[rust]"`. Publishing was
  previously a manual `uv publish`, and `leech-core` was never published at
  all, so `leech[rust]` could not resolve for anyone outside the workspace.
- **Two release gates that did not exist.** `check-version` fails the tag
  before anything builds if it disagrees with either declared version — a PyPI
  upload cannot be replaced, so a wrong version reaching the index is
  permanent. `test` runs the suite at the tagged revision, which nothing did:
  CI triggers on pushes to `main` and on PRs, never on a tag.

### Changed

- **`leech-core` ships one stable-ABI wheel per platform** (pyo3 `abi3-py312`)
  instead of one per interpreter. It loads on CPython 3.12 and every later 3.x,
  so a new CPython release no longer needs a new `leech` release to get a wheel.
  Wheels cover manylinux x86_64 and aarch64.
- **The `rust` extra pins `leech-core` exactly.** `check_rust()` only *warns* on
  a mismatch, so for a PyPI install the pin is the only thing preventing a
  current `leech` from pairing with a stale extension — the hazard that let
  `leech_core` sit at `0.3.0` across ten releases. The version now lives in
  three files and the test suite enforces all three agree with each other and
  with the tag.

### Fixed

- **A correctly paired pre-release reported a version mismatch.** The two halves
  report versions in different dialects: `leech`'s arrives via
  `importlib.metadata` in PEP 440 normal form (`0.6.7rc1`), `leech_core`'s from
  `env!("CARGO_PKG_VERSION")` as the literal Cargo semver (`0.6.7-rc.1`). A
  final release spells the same in both, so the raw `==` comparison looked
  correct right up to the first rc — where it warned on every install and failed
  the version-pairing test, and so would have failed the new `test` gate and
  made pre-releases unpublishable. `rust_version_mismatch()` now compares
  normalized forms, without taking a dependency on `packaging` (which is not a
  runtime dependency, and whose presence in dev environments is exactly how this
  would have come back).

## [0.6.6] - 2026-08-24

Patch release completing the DataLoader-worker fix started in 0.6.5. `eval test`
was fixed there; the in-training validation loader and both `calibration.py`
loaders were not, so a GPU still went near-idle once per epoch.

### Fixed

- **Validation loader starved the GPU once per epoch** (#207). `train` resolved
  workers for the training loader and hardcoded `num_workers=0` for validation
  three lines below. On a 1,176,763-chunk validation set that was ~5 minutes of
  near-idle GPU at every epoch boundary — roughly 75 minutes across a 15-epoch
  run, scaling with validation size.
- **`calibration.py` passed a literal 0 through on CUDA.** Both loaders took
  `num_workers: int = 0` and forwarded it unresolved, so `0` meant "no workers"
  rather than AUTO.

### Added

- `resolve_val_dataloader_workers`, beside `resolve_dataloader_workers`. Same
  rule, with one scoped exception: a dataset that fell back to per-chunk lists
  keeps 0 workers. `LeechDataset` stacks into contiguous buffers precisely so a
  fork COW-shares them; only the `_try_stack` fallback multiplies peak RSS. That
  exception wins even over an explicit `--num-workers N`, because OOM is not a
  throughput tradeoff — which is what the previous blanket 0 was protecting, at
  the cost of every other run.
- A guard test: `num_workers` may not be a bare literal anywhere in the package.
  It must come from a resolver, from a local named for what it carries, or
  carry a call-site marker `dataloader-workers: unresolved` with a reason. Two
  markers exist — `commands/benchmark.py` (worker count is the variable under
  test) and the legacy `SignalCNN` path (`SignalDataset` has no
  `_signals_tensor`, so the validation guard would force 0 and change
  behaviour).

  The guard is checked against the value wherever it is bound, not against
  `DataLoader(...)` call sites. Two earlier versions failed their own mutation
  test: a file-scoped allow-list exempted a whole file so the #207 bug passed,
  and a call-site check also passed it because that bug lives in a kwargs dict
  reaching the loader via `**`, in a function that resolves a different loader.

## [0.6.5] - 2026-08-24

Performance and build-correctness release. `leech eval test` was feeding the GPU
from a single process and now uses DataLoader workers, and `leech_core`'s
version tracks `leech`'s so `uv` can no longer restore a stale compiled
extension over a current build.

### Fixed

- **`leech eval test` fed the GPU from a single core.** The eval DataLoader was
  built with `num_workers` pinned to 0 and no flag to change it, so collate, the
  host-to-device copy and the forward pass all ran serially in one process: 8%
  GPU utilisation on an A5000 over a 7,835,334-chunk test set, against 98% for
  `model train` on the same corpus and the same card — same dataset class, same
  collate function, the only difference being that training had workers.

  The rule for sizing a loader now lives in exactly one place,
  `dataset.resolve_dataloader_workers`, which training carried inline and
  evaluation did not have at all. Its semantics are training's: `0` means
  *auto*, auto is 0 on CPU (workers there would compete with the compute) and
  >0 on CUDA, and a daemonic process — a grid-search `mp.Pool` worker — always
  gets 0, because it cannot spawn children.

  Auto is now also capped by the CPUs the process may actually run on
  (`sched_getaffinity`, which respects the Slurm cpuset). Without that, the
  pipeline's GPU eval rules, which request `cpus_per_task=2`, would have forked
  8 workers onto 2 cores. An explicit `--num-workers N` is honoured as given.

- **`leech_core`'s version now tracks `leech`'s.** It sat at `0.3.0` from v0.3.1
  to v0.6.4 — ten releases, spanning #176, #185, #187, #188, #192, #195, #200
  and #202 — while the Rust changed underneath it. That is not cosmetic: `uv`
  keys its archive cache on the version string, so `uv sync` could restore a
  compiled extension built from *any* earlier revision that shared it, over a
  current build. Observed doing exactly that: 43 tests failing with pre-#188
  behaviour (`chunk_signal_kmer_inputs` no longer snapping `map[0] = 0`) against
  an up-to-date working tree.

  `rust/Cargo.toml` is the single source; `rust/pyproject.toml` takes it via
  `dynamic = ["version"]` rather than carrying a third copy to keep in sync.

- **`leech_core` exports `__version__`, and `check_rust()` reports a mismatch.**
  The two are separate distributions built from one repository, so an extension
  compiled at one revision can sit alongside a `leech` from another. That
  pairing does not raise — it produces different numbers, which is how #176
  stayed hidden (new Rust, old serial driver). `check_rust()` printed a bare
  `leech_core` with no version at all; it now names it and says which half to
  rebuild.

### Added

- `--num-workers` on `leech eval test`, so the auto default can be overridden
  where it is wrong (default `0` = auto, as on `model train`).

- `tests/test_rust_version_pairing.py`: asserts the two declared versions agree
  in the source tree, that `rust/pyproject.toml` defers rather than pinning a
  third copy, and that the *installed* extension matches the tree — the last of
  which is the stale-build hazard itself.

### Changed

- The release process (`.claude/commands/release.md`) bumps both versions and
  re-verifies `check_rust()` afterwards, so this cannot drift again by omission.

### Documentation

- Four `leech model` subcommands were missing from the CLI reference entirely --
  `benchmark`, `release`, `list` and `fetch`. All four are now documented with
  their options and defaults taken from the click definitions.

- `CLAUDE.md`'s module tree named `util.py` and `inference.py`, neither of which
  has existed since they were split into `bundling.py` / `model_loading.py` /
  `model_export.py` / `metrics.py` and the `inference/` package. Thirteen
  modules were unlisted; the tree is now checked against the source.

- The docs workflow watched `mkdocs.yml` for changes. The site has built with
  zensical since the migration, so edits to `zensical.toml` never triggered a
  deploy.

## [0.6.4] - 2026-08-24

Dependency and internal-consolidation release. No user-facing behaviour change;
the only numeric movement is float32 rounding in level features, described
below. **Requires `escapepod >= 0.15.0`.**

### Changed

- **escapepod bumped to v0.15.0, and four locally-held primitives handed back to
  it.** All four are things leech was carrying only because escapepod had no
  home for them; each was filed upstream during the Rust/Python audit and each
  is now adopted. Net: 391 lines of Rust deleted against 102 added, with no
  behaviour change beyond float32 rounding.

  - **The refinement settings are escapepod's preset** (escapepod-rs#257).
    `refinement.rs::build_settings` was a 28-line `RefineSettings` literal
    duplicating the one inside escapepod's Python binding; the two drifted on
    `dwell_target` and that is what caused #193. It is now
    `RefineSettings::move_table_refinement(half_bandwidth, n_iters, seed)`,
    which is field-for-field identical to what leech was building — verified
    before switching — so the drift is now structurally impossible rather than
    test-guarded.

  - **The POD5 reader cache is escapepod's** (escapepod-rs#258). leech's
    process-global `OnceLock<Mutex<HashMap<String, Arc<Reader>>>>` is replaced
    by `escapepod_signal::cached_reader`, which warms the read-id index before
    publishing the entry and opens outside the lock — the two properties that
    made leech's version worth having. The batch-signal helper stays here and
    builds on it.

  - **Per-base statistics are `features::span_stats`** (escapepod-rs#260), with
    `SpanFill::Zero`, `SpanBounds::Clamp` and `MedianConvention::SortPartialCmp`
    to preserve leech's semantics exactly. escapepod computes in `f64` prefix
    sums where leech accumulated in `f32`, so level features move by at most
    7e-07 (`level_mean`) and 1.2e-07 (`level_std`); `level_median` and
    `level_range` are bit-identical. Both leech paths moved together, and
    Python-vs-Rust agreement is still exactly zero. leech's `median_f32` — kept
    only to match `numpy.median`'s even-length tie-break — is deleted, since
    that rule is now `MedianConvention`.

  - **Move-table and CIGAR mapping are `escapepod_signal::mapping`**
    (escapepod-rs#259). `build_seq_to_sig_map` and `compute_ref_to_signal` now
    delegate to `seq_to_signal_from_moves` and `ref_to_signal`. Verified
    byte-identical on every alignment in the tRNA fixtures before switching, and
    the Rust-vs-numpy parity test still passes. leech retains only the BAM
    op-code to `CigarKind` table, since escapepod takes the typed enum.

  - **The Python half takes the preset too.** With `escapepod` 0.15.0 now on
    PyPI, the floor moves to `>=0.15.0` and `SigMapRefiner.refine` stops passing
    `dwell_target` at all — on 0.15.0 the default means "take the preset", which
    is what leech_core takes. Pinning one field on the Python side while the
    Rust side took the whole preset would have left the two halves free to drift
    apart again the moment the preset changed, which is the exact shape of #193.
    The floor is load-bearing rather than cosmetic: on 0.14.0 omitting the
    argument silently reinstates the fixed `4.0` this override existed to
    correct, and the backend parity suite fails loudly if that happens.

## [0.6.3] - 2026-08-23

Backend parity. An audit of the Rust/Python boundary found eight divergences,
one of them on a code path that is **on by default**. Read the first entry
below before reusing any prepared corpus.

### Fixed

- The Python and Rust `data prepare` backends refined signal maps differently
  whenever `--refine-signal-map` was on, which is the **default**. Both halves
  of #168 had been applied to `leech_core` only:

  - `SigMapRefiner.refine` called escapepod's `refine_signal_map` without
    `dwell_target`, taking its fixed `4.0` default. RNA004 at 130 bps and 4 kHz
    sits near 31 samples/base, so the asymmetric dwell penalty treated every
    base as ~8x too long and moved the boundaries accordingly. leech_core has
    passed `0.0` (resolve the target from the read's own median dwell) since
    #168.
  - `SigMapRefiner.refine` then rewrote the signal with the fitted
    `(scale, shift, drift)`. That replaces one shared median-MAD transform with
    a per-read fit estimated on a chunk that sits largely in a constant 3'
    adapter, where the fit is weakly identified — observed scales ran from 15 to
    1084 and were frequently negative. leech_core stopped applying it in #168.

  Measured on the tRNA fixtures, the two backends disagreed on every chunk:
  max |signal delta| 3.44 in normalized units, every dwell different, max
  |feature delta| 3.57. After the fix: signal delta 0, dwells identical,
  features within float32 rounding.

  Which backend ran was decided by whether `leech_core` was installed and by
  `rust_prepare_unsupported_reason`, so a corpus's features depended on the
  install; `predict` splits the same way via `check_rust_extraction_available`,
  so a model could be trained and served on different transforms.
  **Re-prepare any corpus built with the Python backend and refinement on**
  (that is: without `leech_core` installed, or with `--workers 1`, a non
  median-MAD `--signal-norm`, `--recover-softclip-signal`, or a focus TSV).

- `--scale-iters -1` meant two different things. Python skipped the banded DP
  and rough-rescaled the signal instead; Rust clamped to `0`, which escapepod
  reads as "one DP pass without rescaling", so it refined the map. With the
  fitted rescale no longer applied, the Python behaviour is a no-op on both
  outputs, so `-1` now means "no refinement" on both backends.

- Refiner settings reached the Rust `data prepare` backend incompletely.
  `_prepare_batch_rust` asked the `SigMapRefiner` for `kmer_center_idx`, an
  attribute it does not have, so `getattr(..., -1)` pinned the Rust path to
  escapepod's `kmer_len / 2` default however the k-mer centre was configured —
  while the Python backend used the configured value. Half-bandwidth and
  scale-iters are now read off the same object too, rather than off
  `SignalConfig`, whose `refine_*` fields could only agree with the refiner by
  convention.

- `compute_kmer_residual_features` and the signal-residual channel extracted
  expected levels at `kmer_len // 2` while refinement used the refiner's
  `center_idx`, so a non-default centre offset every residual feature against
  the boundaries that produced it. Both now take the refiner's value, as the
  Rust pipeline already did.

- `prepare_config.json` recorded `refine_half_bandwidth`,
  `refine_do_rough_rescale` and `refine_kmer_center_idx` as dataclass defaults
  rather than what ran, because `data prepare` built the refiner without them.
  `model train` copies these into the model config and `predict` rebuilds a
  refiner from them, so the provenance chain carried defaults end to end.

- Reads whose signal map is shorter than their sequence were dropped by the
  Python `data prepare` backend and kept by the Rust one. Under
  `anchor="reference"` the sequence is the aligned reference slice while the map
  comes from `compute_ref_to_signal`, which strips trailing non-match CIGAR ops,
  so an alignment ending in a deletion has `num_mapped_bases < num_bases`. Both
  `compute_kmer_residual_features` and `compute_signal_residual` then handed
  numpy a length mismatch; the `ValueError` propagated out of `build_leech_read`
  and the workers' `except` turned it into losing the whole read. This is #185's
  failure mode with the backends swapped, and it selects the same population:
  indel-heavy and supplementary alignments. Levels are now fitted to the
  mapped-base grid on both sides (`levels_for_mapped_bases`), matching what the
  Rust pipeline did by zipping.

- The Rust pipeline emitted `kmer_expected` at full sequence length while
  deriving `kmer_residual` / `kmer_residual_abs` at the shorter mapped-base
  length, so one read could produce feature rows of two different widths and
  chunk extraction's `safe_end <= feat_row.len()` guard would zero some rows and
  not others. All three are now mapped-base width. `compute_signal_residual`
  also indexes levels with `.get` instead of `[i]`, since an out-of-range index
  inside a rayon worker is a panic that takes the whole batch down.

- `--no-rough-rescale` now warns that it is not honored. Refinement is
  delegated to escapepod, whose `refine_signal_map` always applies its
  least-squares rough rescale and exposes no switch, so neither backend could
  act on the flag.

- `predict` dropped `base_justify` on the Rust extraction path.
  `build_rust_extraction_kwargs` carried no such key, so the Rust signature's
  `"center"` default silently overrode a model trained with
  `--base-justify start`/`end` — which moves the focus sample within the base
  and so shifts every signal window. `data prepare` passed it correctly; only
  `predict` lost it, and nothing validates it, so the symptom was degraded
  accuracy with no error.

- `dwell_offset` was inert on the Rust `predict` path, and a wide feature
  window was passed to the model at full width. The Rust extractor returns
  features over the whole requested window, exactly as a Python chunk does, but
  the Rust consumers appended them to the batch without the narrowing the
  Python path applies. `validate_inference_shapes` checks feature *count*, not
  *width*, so this did not raise.

- The bundle's Python path appended dwell template channels *after* narrowing
  to the k-mer window, while training (`dataset.py`) appends before. The
  templates were keyed to the stored window's column 0 but applied to an array
  that had already been shifted out from under them.

  All four copies of this transform are now one function,
  `prepare_inference_features`, which mirrors `ChunkDataset._prepare_features`
  and raises when the requested window does not fit the stored one — training
  already raised for the same condition rather than sliding the window.

- Two of `predict`'s three extraction paths searched for the motif in the
  basecall while cutting chunks in reference coordinates. Motif positions index
  whatever sequence chunks come from, which under `anchor="reference"` is the
  aligned reference slice. `ReferenceMotifSearcher` ignores its `sequence`
  argument, which is why this was invisible — but `predict` picks the searcher
  with `mode="fasta" if reference_sequences else "bam"`, so a run without a
  reference FASTA gets the *basecalled* searcher, where the argument decides
  the answer. The rule now lives in one place, `chunking.extraction_sequence`,
  which `data prepare` also goes through.

- `require_query_mapping` did not reach `predict`. It is recorded in
  `prepare_config.json` but was neither copied into the model config by `model
  train` nor read by either inference entry point, so a corpus prepared with
  `--no-require-query-mapping` was scored with the gate back on — a different
  read population than the model was trained on, and on aminoacyl-tRNA a
  label-correlated one (the adduct mis-calls the CCA junction, dropping 28% of
  charged reads against 6% of uncharged).

- `encode_kmer` mapped only ACGT, so a `U` encoded as an all-zero column while
  every other base encoder in the tree — `features.sequence_to_int`,
  `encoding.seq_to_int`, and both Rust encoders — folds U onto T. The same base
  produced two different model inputs depending on which encoder the path
  reached.

### Added

- `tests/test_backend_parity.py`: a field-by-field comparison of the two
  `data prepare` backends over the fixtures, across a matrix of anchors,
  refinement settings, `base_justify` values, feature windows, `scale_iters`
  values and signal contexts — including the exact flag set from #193.

  It serializes both backends through `save_chunks` and compares **every array
  in the npz**, failing on any field it has not been told how to compare. Every
  divergence so far was invisible to the check that caught the previous one
  (#185 counts, #186 signal_kmer fields, #189 window width, #193 values),
  because each check was written one field at a time. This one extends itself:
  adding a field to the chunk format without classifying it is a test failure.

### Changed

- One per-base statistics implementation in Rust instead of two.
  `signal_stats::compute_signal_stats` (the Python fast path) and
  `inference_pipeline::features::compute_per_base_stats` (the Rust extraction
  path) were near-identical copies that disagreed on negative map entries: the
  first cast `i64` to `usize` raw and skipped the base, the second clamps to 0
  and computes over the truncated span. The pyfunction is now a wrapper.

- One POD5 batch-read helper instead of four copies. Parsing read ids as UUIDs,
  `reads_by_ids`, `get_signal_bulk` was written out in `pod5_io` twice and in
  both pipeline entry points — four places to forget `cached_reader`, which is
  the one thing that must not be got wrong there (#176).

- `SigMapRefiner` warns when `algo` or `sd_params` are set. Neither reaches the
  DP any more: `refine` delegates to escapepod, which builds its own settings
  and uses an asymmetric dwell penalty rather than leech's short-dwell table.

- The backend parity test (`tests/test_parallel_prep.py`) now parametrizes
  `refine_signal_map` and `base_justify` instead of pinning them to `False` and
  `"center"`. Pinning them is why the divergence above survived four releases:
  the only test comparing the backends opted out of the default configuration.

## [0.6.2] - 2026-08-23

Two silent correctness bugs, both of the same shape: a value that looked like
an absent default but wasn't. **Re-prepare any Rust-backend corpus built with
an explicit `--feature-start 0`**, and note that read-level splits no longer
reproduce from pre-0.6.2 seeds.

### Fixed

- The Rust `data prepare` backend stamped the wrong feature window onto every
  chunk when `--feature-start 0` was requested (#189). `_prepare_batch_rust`
  resolved the value it stored with `config.chunk.feature_start or -5`, and `0`
  — features beginning *at* the focus base, the right-only window used for tRNA
  3' ends — is falsy, so the chunk recorded `feature_start=-5`.

  The extraction itself was correct: Rust receives the window and cuts the
  requested bases, so the arrays have the right shape and the right contents.
  What was wrong is the number the corpus reports about them, and that number is
  load-bearing — `dataset.py` slices the k-mer window out of the feature array
  at `(-kmer_context) - feature_start`, and `model train` copies it into the
  model config that `predict` later reads. A corpus prepared this way trains and
  infers on a window shifted by `kmer_context` bases, silently, with no shape
  error anywhere. **If you prepared with the Rust backend and an explicit
  `--feature-start 0`, re-prepare** (or rewrite `feature_starts` in the `.npz`).

  Only a falsy start triggered it; `--feature-start -15` was always stored
  correctly, which is why it went unnoticed. Both backends now resolve the
  window through one `resolve_feature_window`, and `TestFeatureWindowParity`
  holds them to the same stored metadata and the same array widths across four
  windows.

- Read-level splits depended on the order chunks happened to arrive in, not
  just on the seed. `split_chunks_by_read` shuffled `list(read_to_chunks)` —
  chunk arrival order — and the merge and k-fold splitters shuffled a list
  built from a `set`, whose iteration order is PYTHONHASHSEED-dependent. The
  Python `data prepare` backend returns batches through `imap_unordered`, so a
  seeded split was already not reproducible run to run on that path. All five
  sites now sort before shuffling, which is what `_split_by_group` already did.

  **Splits change for existing seeds.** A split regenerated after this fix will
  not match one generated before it, so do not re-split a corpus whose models
  are already trained without re-training — the previous train/test boundary is
  not recoverable.

### Changed

- `data prepare` logs the resolved feature window (`[+0, +20] relative to the
  focus base, 21 bases wide`) and records `feature_start_resolved`,
  `feature_end_resolved`, and `feature_width` in `prepare_config.json`. The
  requested values are optional and default to the k-mer window, so "asked for
  21 bases, got 11" was previously visible only by diffing two corpora field by
  field (#189). `data merge` now warns when inputs disagree on the resolved
  window.

## [0.6.1] - 2026-08-23

Two silent parity bugs between the `data prepare` backends. **If you built a
corpus with the Rust backend on 0.6.0 or earlier, re-prepare it** — it is
missing ~1% of reads, non-randomly, and if you trained with
`--seq-encoding signal_kmer` the sequence context differed from what the Python
backend would have produced.

### Fixed

- The Rust `data prepare` backend silently dropped ~1% of reads that the Python
  backend kept — non-randomly, biased toward supplementary-aligned and
  indel-heavy reads (#185). On a 1,052,751-read production corpus the two
  backends differed by 9,772 reads, Rust's output a strict subset of Python's,
  with nothing logged and exit 0.

  `extract_training_chunks_from_read` skipped any focus base whose k-mer window
  ran off either end of the sequence, where `LeechRead.get_chunk` pads it with
  `N`. Under `--anchor reference` the sequence is the *aligned reference slice*,
  so a read whose alignment stops within `--kmer-context` (default 5) of the
  motif lost its only chunk — exactly the population produced by supplementary
  alignments and by the elevated indels that `--no-require-query-mapping`
  exists to keep. Rust now pads instead of skipping, and drops a focus base only
  when it has no signal boundaries, which is the Python rule.

  The same guard sat in `inference.rs`, so the same reads got no prediction on
  the Rust predict backend. Fixed alongside.

- `seq_to_sig_map` and `sequence_with_kmer_context` — the two chunk fields that
  drive `--seq-encoding signal_kmer` — never agreed between the prepare
  backends (#186). Not at edges: on every chunk, at every focus position.
  `LeechRead.get_chunk` derives them from the **signal** window, locating bases
  with two `searchsorted` calls over the read's map, and snaps the partially
  overlapping first and last bases to the window edges; Rust derived them from
  the **k-mer** window, which spans a different number of bases, and truncated
  rather than `N`-padding. Rust now uses the Python definition — the one every
  trained `signal_kmer` model has seen — via a shared
  `chunk_signal_kmer_inputs`, in both `training.rs` and `inference.rs`. The
  `(4 * kmer_len, signal_len)` encodings the model consumes are now identical
  between backends.

- `LeechRead.get_chunk` bounded the focus base on the sequence length while
  indexing `seq_to_sig_map`, which is shorter whenever `compute_ref_to_signal`
  strips trailing non-match CIGAR ops. The resulting `IndexError` made the
  prepare workers drop the whole read rather than the one chunk. It now bounds
  on `num_mapped_bases`, the same quantity Rust uses.

### Changed

- Both prepare backends now go through one `find_focus_bases`, instead of the
  Rust path carrying a second copy of the rule in `parallel.py`. The copies had
  drifted: the Rust one searched the *basecall* under `--anchor reference`,
  where positions are reference-relative, and its all-bases fallback ranged over
  the basecall's length rather than the reference slice's.

- `data prepare` logs a read yield — reads that produced chunks over reads seen
  — on both backends, and `stats["reads_with_motif"]` counts reads rather than
  chunks, which is what it counts in the sequential path. A backend that yields
  less than the other now says so in the log.

### Documentation

- Document the read yield line in the data preparation guide, and add a
  troubleshooting entry for a run that produces fewer chunks than a previous one
  or than the other backend.

## [0.6.0] - 2026-08-23

### Fixed

- `data prepare` on the Rust path was 10-80x slower than the Python
  multiprocessing fallback on a large POD5 (#176), so installing `leech_core`
  made the step slower with nothing in the log to say so. Three compounding
  causes, all fixed:
  - **The POD5 reader was opened once per batch.** `escapepod_signal::Reader`
    caches its read-id index in a `OnceLock` on itself, so a fresh reader threw
    the index away every time, and `reads_by_ids` fell back to a
    single-threaded scan of the whole reads table — all 22 columns, stopping
    only once every target was found. Reads arrive in BAM order, which is
    unrelated to POD5 storage order, so that scan ran to end-of-file on each
    batch. On a 145 GB POD5 on BeeGFS a single 1000-read batch had not finished
    after 13.5 minutes, spending it in uninterruptible sleep in
    `folio_wait_bit_common` at 0.006 of a core and ~119 major faults/s. The new
    `rust/src/pod5_cache.rs` opens each POD5 once per process and warms its
    index once, in memory, from a read_id-only projected scan; it writes no
    `.p5s` sidecar and needs none. All four `Reader::open` sites now use it.
  - **Phase 1 held the GIL.** `py.detach` wrapped only per-read processing, so
    POD5 I/O serialized every caller thread and no caller could overlap
    batches. Phase 1 now runs GIL-free in both `training.rs` and `inference.rs`.
  - **Batches were dispatched from a serial `for` loop.** `--workers` selected
    a rayon pool size but nothing dispatched batches concurrently, leaving one
    POD5 read outstanding at a time while the Python fallback had `--workers` of
    them. Both backends now expose the same `(n_reads, chunks)` iterator, with
    `num_workers` batches in flight — threads for Rust, processes for Python —
    and a bounded window so the BAM is not pulled into memory up front.
    `tests/test_prepare_dispatch.py` fails if the loop comes back.

- `--signal-norm` is no longer silently ignored when the Rust extraction path
  is active. `rust/src/inference_pipeline/processing.rs` always applies
  median-MAD — its `PipelineConfig` carries no normalization field — but
  neither the training gate (`preparation/parallel.py`) nor the inference gate
  (`inference/helpers.py`) checked the method, so `--signal-norm zscore` with
  `leech_core` installed produced median-MAD chunks instead. Measured on the
  tRNA fixtures, every chunk differed, by up to 1.77 in normalized-signal
  units. Because `predict` reads `signal_norm` back out of the model config,
  this also meant a model trained with a non-default norm was served under a
  different one. Both gates now consult `rust_supports_norm_method()`:
  `--backend auto` falls back to Python with a warning, and `--backend rust`
  raises rather than mis-normalizing. `median_mad` runs are unaffected.
- `recover_softclip_signal` is likewise no longer silently dropped on the Rust
  path. Recovery fills chunk-window samples outside the aligned region from the
  full pre-crop signal, which the Rust `ProcessedRead` discards when it crops —
  so enabling the flag with `leech_core` active produced the zero-padding the
  flag exists to avoid. `prepare` warned about this for `--workers > 1` but
  never gated on it, and the inference path did not warn at all. Both now route
  to Python automatically (`--backend rust` raises). The prepare warning is
  downgraded to info and no longer tells users to pass `--workers 1`, since
  the fallback is now automatic; enabling the flag costs throughput, not
  correctness.

### Changed

- escapepod bumped to **v0.14.0** — `rust/Cargo.toml` returns to a tag pin
  (from the `1c55668f` rev that took the unreleased kmer-level primitives) and
  the `escapepod` floor moves to `>=0.14.0`. v0.14.0 fixes the upstream half of
  #176 (escapepod-rs#251): `reads_by_ids`, `find_signal_rows_by_ids` and
  `find_signal_rows_with_calibration_by_ids` used to take the indexed path only
  when a `.p5s` sidecar existed on disk, and otherwise ran a full 22-column
  scan of the reads table that never built the index it declined — so even a
  cached reader re-scanned on every call. The scan variants are gone and all
  three route through `read_index()`. `escapepod-pod5` also gained `tracing`,
  so an index build now reports that it is happening and what it cost.
  `rust/src/pod5_cache.rs` keeps its reader cache, which is what makes the
  index survive across batches, but its index warm-up is now belt-and-braces
  rather than load-bearing; its docs no longer describe the removed scan
  fallback as current behaviour.
- Rust prepare-backend selection moved into
  `preparation.parallel.rust_prepare_unsupported_reason()`, a pure function
  returning the reason Rust cannot serve a given `PrepareConfig` (or `None`).
  It collects the pre-existing `focus_map` bypass alongside the two new
  capability checks, so the rules can be unit-tested without running a
  preparation pass — the previous inline gate could only be exercised by
  spawning the multiprocessing pool.

### Added

- `--no-require-query-mapping` on `data prepare`, for modifications that
  mis-call the motif they are measured at (#175). By default a motif found in
  the reference is accepted only if it also maps cleanly to query coordinates
  through the CIGAR. Under `--anchor reference` that mapping is used *only* to
  accept or reject — the returned coordinate is reference-relative and the query
  coordinates are discarded — so the check is a quality gate, not a requirement
  of window placement, and reads failing it can be kept without moving any
  chunk. This matters because the gate selects on the label: on aminoacyl-tRNA
  the adduct mis-calls the CCA junction, dropping 28% of charged reads against
  6% of uncharged, before any model sees the data. Only valid with
  `--anchor reference`; combining it with `--anchor basecall` raises, since
  there the returned coordinate *is* the query start.
- `--emit-scores PATH` on `leech eval test` writes the per-chunk `read_ids`,
  `labels` and `probs` behind the metrics to an `.npz` (#181). `evaluate_model`
  already computed a probability for every chunk and then dropped it, leaving
  the confusion matrix — a summary at ONE threshold — as the only artifact.
  That made AUPRC for the minority class, per-group error breakdowns, paired
  model comparison, calibration, and any other operating point unanswerable
  without re-running inference. Off by default. The join to read ids is
  positional and is checked, not trusted: a length mismatch raises rather than
  writing a well-formed file full of misattributed scores.
- `compute_metrics` now attaches a `threshold_sweep` reporting the best
  operating point rather than only the caller's implied 0.5 (#180). Three
  points — `at_youden`, `at_mcc`, `at_f1` — each with threshold, TPR, FPR, MCC,
  F1, Youden's J and called-positive fraction, plus `prevalence` beside them.
  The default threshold is the wrong choice whenever training and evaluation
  see different class ratios, which `--oversample-minority` guarantees: on a
  tRNA charging corpus at 13.0% positive, the same predictions scored 0.6066
  precision at observed prevalence against 0.9114 at 50/50, so the model was
  being blamed for the class ratio. `at_youden` is prevalence-invariant and is
  the right default when the deployment ratio is unknown or is itself what is
  being measured.
- `data prepare`'s startup line now names the dispatch, not just the backend:
  `[Rust (rayon), 32 batches in flight via threads]`. `leech_core` is a separate
  package from `leech`, so `maturin develop` can leave a freshly built extension
  beside a stale `leech` — new Rust, old serial driver — and the only symptom is
  being slow. `[Rust (rayon)]` alone predates #178 and does not distinguish the
  two; a build without "batches in flight" is the stale pairing.
- `data prepare` logs achieved reads/s on every progress line and in the final
  summary, on both backends, and names the backend in each. The #176 regression
  was invisible in the logs until the allocation ran out; a rate to compare
  against would have surfaced it in the first minute.
- Rust/Python chunk parity is now tested for `anchor="reference"`, not just
  `anchor="basecall"`. The test helper already accepted the parameter but no
  call site ever passed it, leaving the reference-anchored path — the default,
  and the one that crops the signal to the aligned region and runs
  `compute_ref_to_signal` — with no parity coverage. The two backends agree
  exactly on signal, sequence and dwells there, and to float32 rounding on
  features; the assertions now also cover features, which are what the model
  actually consumes.

## [0.5.0] - 2026-08-17

### Added

- Config-driven model layer (bonito-style). `leech/models/nn.py` provides a
  layer registry with `register` / `to_dict` / `from_dict` and the composition
  primitives `Serial`, `Stack`, `Parallel` (nestable fan-out + concat) and
  `Graph` (flat named dataflow for leech's multi-input, multi-branch models).
  Architectures are declared in TOML under `leech/models/configs/`.
- `Graph` accepts an optional `build_order`: node declaration order still
  drives execution, but layers are constructed and installed in `build_order`.
  This is what lets a config reproduce a class whose module-construction order
  was not its dataflow order (a subclass appending layers after its parent's
  head), keeping both `state_dict()` key order and seeded initialization.
- Layer registry entries for the TCN family: `tcn`, `temporalblock`,
  `normmlphead`, `normproj`, `slice`, `signalchannel` and `rangemeanpool`.
- `TCNDwellResidualMotor`, `TCNDwellResidualLNMotor`,
  `TCNDwellResidualDwellAttn` and `TCNDwellResidualLNDwellAttn` are now
  registered models (29 total).
- `SignalCNN`, a signal-only classifier for tasks where only the raw signal
  carries the label (e.g. barcode demultiplexing from adapter signal). It
  ignores the sequence and feature inputs in `forward()` while still honoring
  the standard batch contract, so it reuses the existing
  Trainer / `collate_fn` / `ModelInferenceWrapper` stack rather than
  duplicating it. Adds `SignalDataset` and
  `compute_class_weights_from_labels`.
- Model release workflow: `leech model release`, `leech model list` and
  `leech model fetch` publish trained bundles to GitHub Releases, browse
  what is available, and download them. Release metadata comes from a YAML
  spec that merges editorial fields (description, organism, metrics) with
  technical bundle metadata (architecture, pairs) into generated release
  notes. Tag convention: `model-{name}-v{version}`. Implemented in the new
  `leech/release/` subpackage over the `gh` CLI, so no new Python
  dependency.
- Training-loop features ported from bonito, all off by default:
  `--grad-accum-split N` splits a batch into N sub-batches and steps the
  optimizer once (larger effective batch without the memory);
  `--quantile-grad-clip` clips at 2x the median of the last 100 gradient norms
  instead of a fixed threshold; `--save-optim-every N` writes optimizer state
  only every N epochs while still writing weights on every save.
- `--confound` now accepts an inline `source:mapping[:table]` spec (e.g.
  `source_group:lookup:groups.json`) in addition to the built-in aliases, and
  a new `--confound-config` reads a JSON/YAML confound definition. Both
  resolve to one canonical token at the CLI boundary.

### Changed

- The k-mer level mechanics moved down to escapepod-signal
  (rnabioco/escapepod-rs#204/#205), which is now their canonical home:
  `leech_core`'s `extract_levels` delegates there (same f64 numerics), the
  dead `rough_rescale` binding (per-base-mean variant, no callers) is
  removed, and a new `rough_rescale_quantile` binding delegates the quantile
  rough rescale — `leech.signal_refine.rough_rescale_quantile` now dispatches
  to it for float32 inputs when `leech_core` is available. escapepod pins the
  parity with leech's NumPy implementations bit-for-bit in golden-vector
  tests, so leech and `escpod` can no longer drift on the k-mer residual's
  definition. Pure-Python fallbacks are unchanged. escapepod-signal is
  pinned by rev until the next escapepod release.
- The ConvLSTM family (10 registry names) is now declared in
  `models/configs/conv_lstm.toml` and `conv_lstm_attn.toml` instead of the
  hand-written `models/conv_lstm.py` / `conv_lstm_attn.py`, which were removed.
- The TCN family (12 registry names) is now declared in
  `models/configs/tcn_dwell.toml`, `tcn_dwell_residual.toml`,
  `tcn_dwell_split_residual.toml`, `tcn_dwell_residual_motor.toml` and
  `tcn_dwell_residual_dwell_attn.toml`. The five hand-written modules
  (`models/tcn_dwell*.py`) were removed; their reusable `TemporalBlock` and
  `TCN` blocks moved to `models/components.py`. `state_dict()` keys and their
  order, seeded initialization, and forward outputs are unchanged — existing
  checkpoints and bundles load as before. (The two `*Motor` names are the one
  exception to seeded-init parity: their old class built a classifier head and
  immediately discarded it, consuming random numbers the graph does not. Keys,
  key order and outputs still match, and those names were never in the registry
  before this release, so no checkpoint depends on it.)
- `kind = "class"` configs are gone; `kind = "graph"` is now the only config
  kind, so there is a single config semantics rather than two.
- Renamed `leech.features.normalize_signal` to `normalize_read_signal`. The old
  name collided with `escapepod.normalize_signal`, which is a *different*
  transform (int16 input, no 1.4826 scale factor) that would silently rescale
  every signal in the pipeline if swapped in by name.
- `median_mad` normalization now returns `float32` rather than `float64`,
  matching the Rust path. Values agree with the previous output to f32 precision
  (~7e-8 relative).
- The `ac` BAM tag now always carries the winning class probability. It
  previously carried `1.0 - conf` for reads filtered by `--min-confidence` /
  `--min-margin`, so a filtered read at `max_prob=0.4` reported `ac=0.6` and
  read as *more* confident than a read that passed at 0.5. The
  below-threshold sentinel in the `aa` tag is now the only signal that a call
  was filtered, and it moved to `constants.BELOW_THRESHOLD_LABEL`.
- Bundles now record `pair_labels` (pair → `[negative, positive]`), derived
  from each model's own `label_map`. `resolve_pair_labels()` prefers that map
  and falls back — warning once — to the old `pair.split("_", 1)` for bundles
  built before the field existed.
- The adversarial (gradient-reversal) training path is now config-driven. A
  new `confounds.py` describes a confound as `source` (which chunk field) ×
  `mapping` (`identity` or `lookup`), replacing the hardcoded `disc_base` /
  `trna_id` branch in `training.py` and the two parallel maps in `dataset.py`.
  `--confound disc_base` and `--confound trna_id` behave exactly as before.
- The model registry is now a torch-free `_MODEL_SPECS` table
  (name → submodule, class). Model classes — and therefore torch — load only
  on actual access, so `leech model train -h` no longer pays a ~10s torch
  import just to render its `--model` choices.
- Training now uses fused SDPA attention (`need_weights=False` at every
  `nn.MultiheadAttention` call site, which is what lets PyTorch 2.x dispatch
  to the flash / memory-efficient kernel), fused AdamW on CUDA, and TF32
  matmuls (`torch.set_float32_matmul_precision("high")`, matching the eval
  and inference paths). Behavior-preserving; existing checkpoints load and
  run identically. The training `DataLoader` generator is also seeded from
  the run seed, so shuffle order and per-worker augmentation RNG are
  reproducible regardless of how much global RNG model init consumed.
- `--scheduler cosine` is now a single `LambdaLR` warmup-plus-cosine schedule
  that owns its own warmup, replacing a manual linear warmup bolted onto
  `CosineAnnealingLR`. The LR now holds at the `1e-6` floor past the epoch
  budget instead of cycling back up. `reduce_on_plateau` is unchanged.
- Resuming from a checkpoint with no optimizer state now warns and continues
  with a fresh optimizer instead of raising `KeyError`.
- `escapepod` moved from the optional `pod5` extra into required dependencies —
  `leech.io.pod5_reader` and `leech.features` both import it unconditionally, so
  a base install previously failed on `import leech.io`. The `pod5` extra is
  retained as a no-op alias.
- Dropped the `escapepod-rs` git submodule. Now that the repository is public,
  `escapepod-signal` is a tag-pinned git dependency in `rust/Cargo.toml` and the
  `escapepod` Python package installs from PyPI as a prebuilt wheel, so a plain
  `git clone` + `uv sync` is enough to build leech.
- Bumped `escapepod` to v0.6.3, which fixes a `mad_normalize` abort on constant
  (dead-pore or flat) signal that could kill a long run on a single bad read.
- CI no longer needs the `ESCAPEPOD_PAT` secret, so dependabot now tracks GitHub
  Actions and the `rust/` cargo manifest too.
- The pipeline's `motif` config key is now required rather than defaulting to
  `"CCA"`. A wrong motif does not fail — it silently produces a whole run of
  chunks centered on the wrong base — and the shipped config, `prepare.smk`
  and `diagnose.smk` disagreed on the default. The motif offset default drops
  to 0.

### Removed

- The `diagnose` Snakemake rule and its `all_diagnose` target. Both referenced
  files removed in a60eb09 (`../envs/leech.yaml`,
  `scripts/diagnose_signal_orientation.py`) and could not run. This also
  retires the `label != "uncharged"` filter, the one place the DAG branched on
  a hardcoded class name.

### Fixed

- Signal-map refinement corrupted every level-derived feature, in two ways.
  `DWELL_TARGET` was hardcoded to 4.0 samples/base while RNA004 at 130 bps and
  4 kHz sits near 31, so the asymmetric penalty treated every base as ~8x too
  long; the target now resolves from the read's own move-table median. And
  rough rescale rewrote the signal with escapepod's affine fit, discarding the
  shared median-MAD normalization the per-base stats, k-mer residuals and
  trained models are calibrated against — the fit is estimated on a chunk
  sitting largely in a constant 3' adapter, where it is weakly identified
  (observed scales from 15 to 1084, frequently negative, i.e. sign-flipping
  the read). Refinement now takes only the refined boundaries. Measured on
  tRNA-Met chunks, per-base level vs the expected 9-mer level went from
  r = -0.03 to r = +0.82, and Met/HPG discrimination recovered from AUC 0.681
  to 0.822.
- Four architectures listed in `ModelInferenceWrapper.FEATURE_MODELS` were
  never added to the model registry, so `get_model()` rejected them while the
  inference path assumed they existed. They are registered now, with explicit
  constructor signatures — previously their `**kwargs` constructors made
  `model_loading._instantiate_model` silently drop the `motor_*` /
  `num_dwell_*` parameters when rebuilding a model from a saved config.
- POD5 read lookups now use escapepod's read-id index. `DatasetReader` was
  constructed but never entered, and entering it is what warms the index — so
  every `reads(selection=...)` call re-scanned the whole reads table, making a
  per-read lookup O(reads-in-file). Affects both the cached module-level reader
  and `POD5Reader`.
- `median_mad` normalization no longer returns an all-`NaN` signal for a
  constant (dead-pore or flat) read. It now delegates to
  `escapepod.mad_normalize`, the same routine `leech_core` already used, so the
  Python and Rust normalization paths agree by construction rather than by two
  parallel implementations.
- Class names containing `_` no longer produce garbage aggregation keys.
  The aggregators recovered class names with `pair.split("_", 1)`, but class
  names are free-form (they come from directory names and `label_map`), so
  `aggregate_one_vs_all` silently inverted the prediction for e.g.
  `notzeta_zeta`.
- The `grid_search` pipeline rule passed `--param-grid` and `--max-epochs`,
  neither of which `leech model optimize` accepts, so it failed at argument
  parsing every time it was scheduled. The rule, its config block and
  `docs/pipeline.md` now match what `optimize` actually searches (signal
  context windows and dwell offset), and a `grid_search_parallel` rule makes
  the existing `--parallel` option reachable.

## [0.4.1] - 2026-07-20

### Documentation

- Mark leech as alpha-quality in the README and docs front page

## [0.4.0] - 2026-07-12

### Added

- `--focus-tsv` for per-read labels and externally-anchored chunk extraction
- POD5 directory (not just a single file) accepted as a preparation source
- `leech model benchmark` for training-step profiling
- Soft-clipped signal recovery at reference-anchored chunk edges
- Kmer table fingerprint captured in model config for provenance

### Changed

- Bumped `escapepod-rs` to v0.6.0
- Delegated Python signal-map refinement to escapepod with a reproducible Theil-Sen seed
- Access POD5 signal via escapepod's `DatasetReader`
- Delegated banded DP and MAD normalization to `escapepod-signal`
- Improved multiclass training stability (memory, optimizer, selection metric, `disc_base` confound)
- Faster preparation: bypass the Rust pipeline and early-skip reads when a focus map is set

### Fixed

- Compute multiclass AUROC per-class to avoid the sum-to-1 trap

### Documentation

- Migrated the docs site to `zensical.toml`

## [0.3.2] - 2026-04-20

### Added

- `trna_id` adversarial confound for full isoacceptor identity debiasing
- Rust-accelerated training chunk extraction with rayon parallelism
- Dwell template features, motor/dwell-attn models, and rough-rescale option
- `--no-compress` flag and streaming BAM for data preparation
- `--split-by` for group-level train/test splits
- `signal_mode`, TCNDwellSplitResidual, and per-channel augmentation
- `--copy-tags` option to copy BAM tags into TSV predict output
- leech version and git commit captured in model config and bundles
- Rust monolithic extraction for bundle inference
- `leech_core` parallelization via `mp.Pool` workers for bundle inference

### Changed

- Bumped `escapepod-rs` to v0.1.3 (SSSE3 SIMD SVB16, audit-driven hot-path optimizations, dynamic versioning)
- Replaced `pod5` Python package with `escapepod` bindings for POD5 I/O
- `escapepod` moved to optional `pod5` extra for pixi compatibility
- Config.json is now the source of truth for model construction
- Replaced hardcoded model allowlists with signature introspection
- Consolidated `models/` from 27 to 13 files
- Split `util.py` into `model_loading`, `model_export`, `bundling`, `metrics`
- Split `inference.py` into `inference/` package
- Split Rust `inference_pipeline.rs` into 8 submodules
- Queue-based extraction pipeline for improved GPU inference throughput

### Fixed

- Module-level `np` shadowing from local numpy imports
- `_parse_and_validate_inputs` return type annotation
- Plumb `dwell_template_table` through calibrate/eval/predict
- Byte-identical Rust↔Python parity for CIGAR ref-to-signal mapping
- Pass `signal_in_channels` to model during calibration
- Resolve remaining clippy warnings in Rust code
- Excluded `vulture_whitelist.py` from ruff linting
- CI submodule checkout with `ESCAPEPOD_PAT`; ruff format compliance
- Benchmark script ruff lint errors

## [0.3.1] - 2026-03-20

### Added

- TSV prediction output (`TsvPredictionWriter`) as alternative to BAM tag output for multiclass models
- escapepod-rs integration for ~10x faster Rust-accelerated inference via POD5 batch reads
- Multiclass temperature scaling calibration with ECE improvement gating
- Adversarial training with gradient reversal layer and confound maps for discriminator base debiasing
- CL regression head for multi-task charging level prediction
- Cross-layer augmentation: time masking, cross-layer shift, per-channel feature noise
- Mega-batch streaming inference with double-buffered GPU pipeline
- `--signal-context` CLI option for `leech data prepare` to set asymmetric signal windows
- `--min-confidence` and `--min-margin` thresholds for `leech predict`
- `--oversample-minority` flag for class imbalance handling
- Auto-read `anchor` and `reference_fasta` from model config at predict time
- `am` (margin) BAM tag in predict output
- `enable_repr_capture()` for `ModelInferenceWrapper` internal activations
- Centralized Rich console with wide fallback for SLURM batch jobs
- TCNDwellResidualGN and TCNDwellResidualLN model variants (22 total architectures)
- Label smoothing and cosine annealing scheduler options
- `py.typed` PEP 561 marker for type checker support
- vulture dead code detection in dev tooling

### Changed

- K-fold merge now caches input files in RAM for faster processing
- Array-level merge without zlib compression for merge step
- Disable DataLoader workers for validation to reduce memory usage
- Checkpoint multiclass models on `val_f1` instead of `val_acc`
- Development status upgraded from Alpha to Beta
- Version string now uses `importlib.metadata` with git hash fallback
- Removed seaborn from notebook extras (plotnine-only policy)
- Bumped leech_core to v0.3.0 and Rust edition 2024

### Fixed

- Store `focus_signal_pos` in chunks for asymmetric `signal_context`
- Enable TF32 matmul precision in inference path
- Training summary reports actual best `val_acc`/F1 instead of last epoch
- Use `tolist()` for multiclass `pos_weight` serialization in config
- Handle k-fold directories in multiclass bundle discovery
- `label_map.json` lookup for k-fold adversarial training
- Use `reads_by_ids()` for O(1) indexed POD5 lookup instead of full scan
- Gate multiclass temperature scaling on ECE improvement
- Route multiclass through parallel inference path
- FASTA index race condition under parallel SLURM jobs
- Label smoothing no longer alters labels used for metrics
- Propagate `pa_mean`, `pa_stdev`, `skip_motif_indels`, and refiner params through config chain
- Align signal map refinement `scale_iters` between prepare and inference
- Auto-read `base_justify` from model config in single-model inference
- Use reference-based motif search in inference
- Signal kmer coordinate adjustment and `reference_fasta` plumbing
- Default `skip_motif_indels` to `False` everywhere

### Performance

- Prefetch pipeline with rayon contention fix in inference
- Sub-batch extraction with async BAM writes for GPU pipelining
- Multi-threaded extraction in sequential inference path
- Optimized inference pipeline for fast prediction

### Removed

- Dead code: `config.py` (replaced by `configs.py`), `calibrate_model_temperature()`, `_is_leech_export()`, `load_predictions_from_bam()`, `prepare_chunks_with_context()`, `extract_disc_bases_from_fasta()`, `handle_branch_contribution()`, `display_logo()`
- Unused constants: `DEFAULT_DWELL_MARGIN_LEFT/RIGHT`, `DEFAULT_NUM_WORKERS`, `DEFAULT_SEQ_ENCODING`, `DEFAULT_MIN_MAPQ`, `DEFAULT_MOTIF`, `DEFAULT_MOTIF_OFFSET`, `DEFAULT_REMORA_NUM_OUT`
- Unused Rust accel imports: `_rs_test_process_read`, `_rs_extract_levels`, `_rs_rough_rescale`
- Unused IO methods: `BAMReader.get_header()`, `BAMReader.count_alignments()`, `POD5Reader.get_signals_batch()`, `POD5Reader.iter_all_reads()`, `ReferenceManager.get_all_sequences()`

## [0.3.0] - 2026-03-14

### Added

- 12 new model architectures (20 total): BatchNorm (BN), Attention, GroupNorm (GN), LayerNorm (LN) variants for ConvLSTM; TCNDwellGN, TCNDwellLN, TCNDwellResidual; TransformerDwellResidual
- Multi-channel signal input (`signal_in_channels`) across all architectures for 2-channel (raw + kmer residual) models
- Kmer residual features: `kmer_expected`, `kmer_residual`, `kmer_residual_abs` from kmer level table lookup
- Signal map refinement rewritten to match Remora's banded Viterbi algorithm with iterative Theil-Sen rescaling
- Signal-level kmer encoding (`signal_kmer`) as default sequence encoding
- Reference-anchored mode (`--anchor reference`) and `pa_scaling` normalization
- Composable config dataclasses (`configs.py`) replacing 6-layer parameter threading
- `feature_start`/`feature_end` parameters replacing confusing `dwell_margin` params
- Dwell cross-attention in TransformerDwell, TCNDwell, ResNetDwell, ConvOnly
- Multi-class classification with confidence-weighted and tournament pairwise aggregation
- K-fold cross-validation with stratified read-level splits (`--k-fold`)
- Balance-groups sampling for equal source group contribution per epoch
- Platt scaling calibration (`leech model calibrate`) with guardrails and best-fold selection
- TorchScript export (`leech model export`) for standalone model deployment
- Rust-accelerated signal statistics via PyO3 (`leech-core` crate)
- `check-rust` CLI command to verify Rust extension availability
- Auto-load bundled kmer table when `--refine-signal-map` has no `--kmer-table`
- `--reference-fasta` support in `leech predict` for reference-anchored bundle inference
- Remora-compatible model variants (ConvLSTMRemora, ConvLSTMRemoraBase)
- Parallel inference with batch POD5 reads in workers
- GitHub Actions release workflow with platform wheel builds (linux x86_64/aarch64, macOS x86_64/arm64)

### Changed

- Default sequence encoding from `base_onehot` to `signal_kmer`
- Default `scale_iters` from 0 to 2 for signal map refinement
- Migrate model export from `torch.jit` to `torch.export` (PyTorch 2+)
- Unify `--anchor` flag across `prepare` and `predict` commands
- Lazy-load `MODEL_REGISTRY` to speed up CLI help (5.3s to 0.6s)
- Lazy imports in `__init__.py` to cut CLI startup from ~9s to ~0.5s
- Rust signal stats 217x faster than NumPy; pre-tensorize dataset; flatten serialization
- Enable `torch.compile` on CPU/GPU, TF32 matmul precision, `inference_mode` in eval
- Optimize test suite runtime from 287s to ~20s
- Speed up `leech eval test` with GPU optimizations and larger batch size
- Refactor CLI handlers into `commands/` subpackage
- Upgrade PyO3 and rust-numpy from 0.23 to 0.28

### Fixed

- Ensure `model_best.pt` always exists after training resume
- Load all checkpoints/bundles to CPU first to avoid device mismatch
- Batch bundle inference for GPU utilization
- Normalize `signal_in_channels` in architecture config comparison
- Return reference-relative coords from ReferenceMotifSearcher when `anchor=reference`
- Prevent `num_out` from leaking into model constructors that don't accept it
- Resolve constructor params for `**kwargs` subclasses in `_instantiate_model`
- Set `num_workers=0` in evaluation DataLoader to reduce memory usage
- Fix `torch.compile` `_orig_mod` prefix in checkpoint loading
- Fix missing `model_best.pt` when resuming completed training
- Fix bundle discovery for k-fold CV and batch size for small datasets
- Fix evaluation to use softmax for cross-entropy (multi-output) models
- Fix stale FASTA index by regenerating .fai before opening
- Fix DataLoader workers in parallel grid search
- Rename ResNetDwell `bn1/bn2` to `norm1/norm2` to match checkpoint migration
- Strip explicit kwargs from model config to prevent duplicates

## [0.2.0] - 2026-03-06

### Added

- Tunable `dwell_offset` hyperparameter for motor-sensor offset correction
- `base_justify` parameter to control signal chunk centering ("start", "center", "end")
- Range syntax (`start:stop:step`) for grid search context parameters
- `best_params.json` output from grid search for Snakemake integration
- Self-documenting run summary for pipeline runs
- Motor-pore offset analysis notebook

### Changed

- Reorganize CLI into workflow-based command groups: `data`, `model`, `eval`, `predict`
- Speed up grid search with CPU optimizations and parallel execution
- Migrate docs from MkDocs + Material to Zensical
- Switch LSF profile to use snakemake-executor-plugin-lsf
- Consolidate guides into 3 professional documentation pages
- Replace mypy with ty for type checking
- Deduplicate `_TRAINING_PARAMS` set and extract `_instantiate_model()` helper in util.py
- Consolidate `FEATURE_MODELS` set (dataset.py now references ModelInferenceWrapper)
- Standardize project acronym across docs, pyproject.toml, and CLAUDE.md

### Fixed

- O(n²) BAM scan in inference.py: build alignment dict in one pass instead of rescanning per read
- Off-by-one error in `to_seq_to_sig_map` to match Remora convention
- Default `min_mapq` filtering that drops most tRNA reads
- TypeError from grid search context params passed to model constructor
- Python badge in docs/index.md now shows 3.12+ (matches requires-python)

### Removed

- Stale `data_prep.py.bak` backup file

## [0.1.0-alpha] - 2025-11-13

Initial alpha release of leech for aa-tRNA-seq nanopore signal classification.

### Features

- Complete CLI with 6 commands: `prepare`, `merge-and-split`, `train`, `test`, `infer`, `grid-search`
- Feature extraction from POD5 and BAM files with move table parsing for dwell time computation
- Six model architectures: ConvLSTMDwell, ConvLSTMBase, TransformerDwell, ConvOnly, TCNDwell, ResNetDwell
- Parallel data preparation with multiprocessing support (8 workers default)
- Reference-based motif search to prevent training bias from basecalling errors
- Read-level data splitting to prevent leakage in multi-sample datasets
- Class weighting for imbalanced datasets
- CPU/GPU training support with automatic device detection
- Rich CLI with progress bars and modern interface
- Grid search for chunk context optimization
- Automated GitHub release workflow

### Data Preparation

- Multi-sample merge-and-split with label=file syntax
- TSV-based comparison specifications for batch processing
- Parallel POD5/BAM processing with configurable workers and chunk size
- Reference-based and basecalled motif search strategies
- Optional indel filtering at motif sites

### Training & Evaluation

- Training with early stopping, checkpointing, and validation
- Comprehensive metrics: accuracy, precision, recall, F1, ROC AUC, confusion matrix
- Grid search over signal context parameters
- Model checkpoint management with best model tracking

### Documentation

- Complete MkDocs documentation site with API reference
- CLI usage guide with all commands documented
- Architecture documentation and ADRs (Architecture Decision Records)
- Guides for cluster setup (Alpine/SLURM, Bodhi/LSF)
- Troubleshooting and implementation guides

### Development

- Complete test suite with pytest
- Modern tooling: uv for dependencies, ruff for linting, ty for type checking
- GitHub Actions CI/CD with linting, testing, and documentation deployment
- Snakemake pipeline for production workflows
