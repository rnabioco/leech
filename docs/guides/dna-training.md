# Training on DNA

leech's driving example is direct RNA, but nothing in the model is
RNA-specific. What differs for DNA is how the signal is read, and every
difference is something leech can verify or record. This guide walks one
experiment end to end: calling CpG 5mC from a matched pair of R10.4.1 runs,
one methylated and one not (for example M.SssI-treated against PCR-amplified
DNA).

Supported: R10.4.1 E8.2 400 bps simplex, basecalled by dorado v5 (5 kHz) with
`--emit-moves`. Not supported: R9.4.1, 260 bps, duplex, and unaligned DNA.

## What leech needs from the data

| | Why |
|---|---|
| `mv` and `ns` tags (`dorado basecaller --emit-moves`) | Dwell times come from the move table |
| Alignments with `MD` (`minimap2 -ax map-ont -y --MD`, or `samtools calmd` afterwards) | Each read's reference slice is rebuilt from `MD`, so no genome is loaded into memory. Without `MD` or an indexed `--reference-fasta`, a reference-anchored read cannot be resolved; it is skipped and counted |
| `-y` on minimap2 | Carries `mv`/`ns` from the unaligned BAM to the alignment |
| At least two runs per class | `data merge` holds a whole run out as test by default |

minimap2 writes a reverse-strand hit with SEQ, CIGAR and MD in
reference-forward order, while `mv`/`ns` stay in read order. leech orients
the two back together (see below), so do not reverse anything yourself.

## 1. Prepare

```bash
leech data prepare \
  --pod5 methylated/pod5_pass --bam methylated.bam \
  --chemistry dna-r10 \
  --motif CG --motif-offset 0 --motif-reference bam \
  --min-samples-per-base 8 \
  --label 5mC --no-split --output-dir chunks/methylated

leech data prepare \
  --pod5 unmodified/pod5_pass --bam unmodified.bam \
  --chemistry dna-r10 \
  --motif CG --motif-offset 0 --motif-reference bam \
  --min-samples-per-base 8 \
  --label unmodified --no-split --output-dir chunks/unmodified
```

`--chemistry dna-r10` sets the signal handling as one unit:

- **Forward signal.** DNA POD5 signal is already in basecall order; RNA's is
  reversed.
- **Refinement against the R10.4.1 level table.** The table ships with leech,
  under Oxford Nanopore's MPL-2.0 licence. Refinement runs at the table's
  dominant base (6), the position Remora uses. A table at the wrong center
  gives levels uncorrelated with the signal, so do not override
  `--kmer-center-idx` unless your own table needs it.
- **Both strands (`--strand both`).** A minus-strand read is oriented into
  read order. One function turns SEQ, CIGAR and the reference slice together;
  the move table is never turned. Each chunk records `strand` and `ref_pos`,
  the forward-strand genomic coordinate of its focus base. `both` searches
  the motif on each read's own strand, so it needs `--motif-reference bam`.
- **Verification.** The declaration is checked against the POD5 run info and
  the BAM header's basecaller model. A contradiction raises; metadata that is
  missing is recorded as `unverified`. Leaving `--chemistry` off on data that
  says it is DNA raises too.

Pass `--min-samples-per-base` explicitly. DNA translocates at ~10-12 samples
per base, and RNA's default floor of 24 would let the label-divergence guard
clear a window that actually reaches further. There is no measured DNA
default yet, so leech asks rather than guesses.

For genome-scale runs, two options keep a corpus manageable:

- `--focus-positions sites.bed.gz` restricts focus bases to listed sites, on
  each read's own strand.
- `--max-chunks-per-read N` caps one read's contribution. The default is 15
  under `dna-r10`, chosen by `--seed` and the read id so either backend gives
  the same subset.

`prepare_config.json` records all of the above: the chemistry name, the
resolved values (orientation, table sha256, center, refinement settings,
strand policy) and the measured samples per base. Merge and predict compare
the resolved values. The name is provenance only.

## 2. Merge

```bash
leech data merge \
  -i 5mC=chunks/methylated/all.npz \
  -i unmodified=chunks/unmodified/all.npz \
  --split-by run_id --output-dir merged/
```

`data merge` refuses inputs whose contracts disagree, for example a corpus
prepared without refinement merged with one prepared with it.

## 3. Train

```bash
leech model train \
  --train-data merged/train.npz --val-data merged/val.npz \
  --model ConvLSTMDwell \
  --mod-code m --mod-base C \
  --output-dir models/5mc
```

`ConvLSTMDwell` is the DNA baseline. Architectures transfer between
chemistries; pretrained RNA weights do not. The motor-region pooling of
`TCNDwellResidualMotor` is RNA004 geometry and is not offered for DNA.

`--mod-code` and `--mod-base` declare what the positive class means as a SAM
modification. The code is a single letter such as `m` (5mC) or `h` (5hmC), or
a ChEBI number. The base is the canonical base it modifies. Both go into
`config.json`. The declaration is optional, but it is refused for a
multiclass model, and refused when the motif's focus base cannot be that
base. Leave it off and predict writes only leech's own tags.

## 4. Predict

```bash
leech predict --model models/5mc \
  --pod5 sample/pod5_pass --bam sample.bam --output sample.mods.bam
```

Predict takes nothing about the signal from its own flags. Orientation, the
level table (found by its sha256), the center, the strand policy and the
anchor all come from the model. A flag that contradicts them raises.

Each scored read gets:

| Tag | Meaning |
|---|---|
| `MP:B:i` | Focus-base positions, in leech's oriented frame |
| `lm:B:C` | Probability of the positive class per site, `round(p * 255)` |
| `MM:Z` / `ML:B:C` / `MN:i` | Standard SAM modified-base calls, only when the model declares a mod code |

`MM`/`ML` follow the SAM tags specification:

- Positions are in the read's original orientation, the reverse complement
  of SEQ for a minus-strand alignment.
- Skip counts count occurrences of the canonical base.
- `?` mode: canonical bases leech did not score are not claimed to be
  unmodified.
- `ML` is `floor(p * 256)`, capped at 255.
- `MN` is the SEQ length the positions refer to.

A record that already carries `MM`/`ML` (dorado's own modified-base calls)
keeps them; leech's entry is appended. An existing entry for the same base and
code is replaced, so a record never holds two conflicting calls for one
modification.

Some sites cannot be represented and are left out rather than guessed:

- a focus base the read deletes;
- a site where the read's base is not the canonical base;
- a record with hard clips, whose stored SEQ is not the whole read.

The log reports each count at the end of the run. The output reads with
anything that understands `MM`/`ML`, for example
`modkit pileup sample.mods.bam out.bed`.

A bundle (`leech predict --bundle --all`) writes the same tags, next to its
`aa`/`ac`/`pp` vote, when its members declare one modification and are one
binary task: a single-model bundle, or replicate members of the same class
pair, whose positive-class probabilities are averaged per site.
`leech model bundle` refuses members that declare different modifications, or
some a modification and some none. A bundle of different class pairs that
declares a modification is refused at predict, because its vote is a class,
not a modification probability.

## 5. Ship

`leech model export --format onnx` and `leech model bundle` both record what a
runtime needs to score the model correctly, from the checkpoint's own config:

| Key | DNA model | Legacy model (no record) |
|---|---|---|
| `strand_policy` | `both` (the `dna-r10` default) | `forward` |
| `molecule` | `dna` | `rna` |
| `sample_rate` | the POD5's rate, e.g. `5000` | not recorded, not checked |
| `refine_revision` | `current` | `legacy` |

The ONNX contract's `preprocessing` block is exactly what escapepod (>= 0.37.0)
accepts in a bundle's `waveform_model.preprocessing`, so a builder copies it
verbatim. The contract's `geometry`, `channels` and `escpod_blockers` blocks are
described in the [CLI reference](../reference/cli.md#leech-model-export);
a model with a non-empty `escpod_blockers` must not be bundled for `escpod`.
`escpod classify` then refuses a POD5 sampled at another rate or
sequenced with the other molecule's kit, orients minus-strand records under
`both`, and warns on a `legacy` frame.

`leech predict` applies the same two data checks to a checkpoint or bundle:

- A declared sample rate that differs from the POD5 run info raises.
- A declared molecule that the run's kit or experiment type contradicts raises.

Metadata the POD5 lacks is logged as unverified. A model that records no
molecule is treated as direct RNA, and a contradiction is a warning, not an
error. `sample_rate` is left out when a corpus spans several rates; merge keeps
every input's rate rather than the first's. Merging an RNA corpus with a DNA
corpus raises.

## The pipeline

The Snakemake workflow forwards `chemistry` to every prepare rule. See
[Pipeline](../pipeline.md) for the DNA-specific keys and checks.

## Not yet supported

- **Standard tags from a multi-class bundle.** A bundle whose members are
  different class pairs (a vote over three or more classes) has no single
  modification probability per site, so a declared mod code is refused there;
  score one member with `--pair`.
- **pA scaling in Rust.** DNA uses median-MAD normalisation; pA scaling is
  Python-only.
- **Validation on real data.** Registration and backend parity were measured
  on a 14-read 4 kHz fixture. Accuracy on matched 5 kHz runs, plus-against-
  minus agreement and genome-scale throughput are open items in
  rnabioco/leech#514.
