//! Batch signal reads against escapepod's process-global dataset cache.
//!
//! This module used to carry its own `static OnceLock<Mutex<HashMap<String,
//! Arc<Reader>>>>`, because `Reader` caches its read-id index in a `OnceLock`
//! on the *instance*: a reader opened per batch throws the index away and
//! rebuilds it every time. On a 145 GB POD5 on a network filesystem that was
//! minutes of uninterruptible sleep per batch — the ~10-80x regression in
//! issue #176.
//!
//! escapepod 0.15.0 owns the per-file half of that cache (escapepod-rs#258):
//! `ReaderCache`/`cached_reader`, keyed one `Arc<Reader>` per file, opened
//! outside the lock with its index warmed before publication.
//! escapepod-rs#384 added `Dataset`/`cached_dataset` one level up — a single
//! file, a directory (a MinKNOW run), or a mix of both, presented as one
//! random-access-by-read-id source. Every file a `Dataset` touches is opened
//! through that *same* `ReaderCache`, never a second, dataset-private one, so
//! a single-file `--pod5` still shares its `Arc<Reader>` with any other path
//! that names the same file directly.
//!
//! **Always go through [`read_signals_by_ids`] or [`escapepod_signal::pod5::cached_dataset`];
//! never call `Reader::open` or `Dataset::open` directly.** One code path
//! serves a file and a directory — a single-file `Dataset` costs nothing over
//! a bare `Reader` — and only the thread pool it runs on differs.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use escapepod_signal::pod5::{Reader, Uuid, cached_dataset};
use rayon::prelude::*;

/// Threads in [`io_pool`].
const IO_THREADS: usize = 24;

/// The pool a multi-file source is read on, shared by every caller thread.
///
/// The files are memory-mapped, so a thread waiting on storage is a thread not
/// running, and the number of outstanding reads is the number of threads
/// touching pages. On rayon's global pool that is the CPU count, which on a
/// network filesystem leaves the job near zero CPU and the storage under-asked.
///
/// The count is measured (issue #562, 8 CPUs, 72 files on BeeGFS): 24 threads
/// fetch 1.3x as fast as 8, and 64 no faster than 24.
fn io_pool() -> Result<&'static rayon::ThreadPool, String> {
    static POOL: OnceLock<Result<rayon::ThreadPool, String>> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(IO_THREADS)
            .thread_name(|i| format!("leech-pod5-io-{i}"))
            .build()
            .map_err(|e| format!("Failed to start the POD5 I/O threads: {e}"))
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// One read's signal plus the calibration needed to convert it to pA.
pub(crate) struct BulkSignal {
    pub(crate) read_id: String,
    pub(crate) signal: Vec<i16>,
    pub(crate) calibration_offset: f32,
    pub(crate) calibration_scale: f32,
    /// The read's acquisition id (`RunInfoData::acquisition_id`) -- leech's
    /// `run_id`. Empty when the read's run-info index points nowhere.
    pub(crate) run_id: String,
    /// The read's flow cell id (`RunInfoData::flow_cell_id`); empty if absent.
    pub(crate) flow_cell_id: String,
}

/// Resolve `read_ids` against the shared indexed dataset and bulk-extract
/// their signals.
///
/// `pod5_path` is a single POD5 file, a directory of them, or (via
/// [`escapepod_signal::pod5::cached_dataset`]'s single-root convenience form) a
/// mix — the same call handles all three, since every file a [`Dataset`]
/// touches is opened through the *same* per-file [`escapepod_signal::pod5::cached_reader`]
/// this module used before #384, which is the thing that must not be gotten
/// wrong here: reopening a file per call throws away its read-id index and
/// re-pays for it, the ~10-80x regression in issue #176.
///
/// **Callers must invoke this with the GIL released** (`py.detach`). It is pure
/// Rust I/O over no Python objects, and holding the GIL across it serializes
/// every caller thread against the slowest network read in the batch, making
/// batch-level concurrency impossible.
///
/// Reads that are not present in the dataset are simply absent from the
/// result; an unparseable read id is skipped rather than failing the batch,
/// since a BAM can carry query names that are not POD5 UUIDs at all.
///
/// [`Dataset`]: escapepod_signal::pod5::Dataset
pub(crate) fn read_signals_by_ids(
    pod5_path: &str,
    read_ids: &[String],
) -> Result<Vec<BulkSignal>, String> {
    let targets: HashSet<Uuid> = read_ids
        .iter()
        .filter_map(|s| Uuid::parse_str(s).ok())
        .collect();

    let dataset = cached_dataset(pod5_path)
        .map_err(|e| format!("Failed to open POD5 source {pod5_path}: {e}"))?;

    // One file stays on the caller's thread and pool: the I/O pool's gain is
    // measured on directories only.
    if let (1, Some(only)) = (dataset.file_count(), dataset.reader_at(0)) {
        return read_file_signals(only, &targets);
    }

    let per_file: Vec<Result<Vec<BulkSignal>, String>> = io_pool()?.install(|| {
        (0..dataset.file_count())
            .into_par_iter()
            .filter_map(|i| dataset.reader_at(i))
            .map(|reader| read_file_signals(reader, &targets))
            .collect()
    });

    // File order, so an id carried by two files resolves to the last of them
    // whatever order the files finished in.
    let mut out = Vec::with_capacity(targets.len());
    for signals in per_file {
        out.append(&mut signals?);
    }
    Ok(out)
}

/// The `targets` one file owns, decoded. Ids it does not carry are skipped.
///
/// `run_info_index` indexes the run-info table of the FILE that owns the read,
/// not `Dataset::run_infos()` (which is deduplicated across files), so run
/// identity is resolved here, against that file's own reader. A directory
/// spanning two runs would otherwise label reads with the wrong run.
fn read_file_signals(reader: &Reader, targets: &HashSet<Uuid>) -> Result<Vec<BulkSignal>, String> {
    let index = reader
        .read_index()
        .map_err(|e| format!("Failed to look up reads: {e}"))?;
    let owned: HashSet<Uuid> = targets
        .iter()
        .filter(|id| index.get(id).is_some())
        .copied()
        .collect();

    let mut reads = reader
        .reads_by_ids(&owned)
        .map_err(|e| format!("Failed to look up reads: {e}"))?;
    let inputs: Vec<(usize, Vec<u64>)> = reads
        .iter_mut()
        .enumerate()
        .map(|(i, read)| (i, std::mem::take(&mut read.signal_rows)))
        .collect();
    let signals = reader
        .get_signal_bulk(&inputs)
        .map_err(|e| format!("Signal extraction failed: {e}"))?;

    Ok(signals
        .into_iter()
        .map(|(i, signal)| {
            let read = &reads[i];
            let (run_id, flow_cell_id) = reader
                .run_infos()
                .get(read.run_info_index as usize)
                .map(|ri| (ri.acquisition_id.clone(), ri.flow_cell_id.clone()))
                .unwrap_or_default();
            BulkSignal {
                read_id: read.read_id.to_string(),
                signal,
                calibration_offset: read.calibration_offset,
                calibration_scale: read.calibration_scale,
                run_id,
                flow_cell_id,
            }
        })
        .collect())
}

/// [`read_signals_by_ids`] as a `read_id -> signal` map, for the callers that
/// do not need calibration.
pub(crate) fn read_signal_map_by_ids(
    pod5_path: &str,
    read_ids: &[String],
) -> Result<HashMap<String, Vec<i16>>, String> {
    Ok(read_signals_by_ids(pod5_path, read_ids)?
        .into_iter()
        .map(|b| (b.read_id, b.signal))
        .collect())
}

/// Per-read run identity: `read_id -> (run_id, flow_cell_id)`.
pub(crate) type RunIdMap = HashMap<String, (String, String)>;

/// [`read_signal_map_by_ids`] plus each read's run identity, from the same
/// single dataset lookup (the training path records it on every chunk).
pub(crate) fn read_signal_map_and_runs_by_ids(
    pod5_path: &str,
    read_ids: &[String],
) -> Result<(HashMap<String, Vec<i16>>, RunIdMap), String> {
    let mut signals = HashMap::new();
    let mut runs = HashMap::new();
    for b in read_signals_by_ids(pod5_path, read_ids)? {
        runs.insert(b.read_id.clone(), (b.run_id, b.flow_cell_id));
        signals.insert(b.read_id, b.signal);
    }
    Ok((signals, runs))
}

#[cfg(test)]
mod tests {
    //! `Dataset::open`'s directory scan is escapepod-rs#384's contract, covered
    //! there (`crates/escapepod-pod5/tests/test_dataset_cache.rs`). What
    //! belongs here is proof that *this crate's* one entry point,
    //! `read_signals_by_ids`, returns the same reads whether `pod5_path` names
    //! a file or a directory (issue #339).
    use std::collections::HashMap;
    use std::path::Path;

    use escapepod_signal::pod5::{EndReason, ReadData, RunInfoData, Uuid, Writer, WriterOptions};
    use tempfile::TempDir;

    use super::{read_signal_map_and_runs_by_ids, read_signal_map_by_ids, read_signals_by_ids};

    fn make_run_info(acq_id: &str) -> RunInfoData {
        RunInfoData {
            acquisition_id: acq_id.to_string(),
            acquisition_start_time: 1_609_459_200_000,
            adc_max: 2047,
            adc_min: -2048,
            context_tags: HashMap::new(),
            experiment_name: "leech_test".to_string(),
            flow_cell_id: "FAK_LEECH".to_string(),
            flow_cell_product_code: "FLO-MIN106".to_string(),
            protocol_name: "leech_test_protocol".to_string(),
            protocol_run_id: "protocol_leech_test".to_string(),
            protocol_start_time: 1_609_459_200_000,
            sample_id: "leech_test_sample".to_string(),
            sample_rate: 4_000,
            sequencing_kit: "SQK-LSK109".to_string(),
            sequencer_position: "MN00000".to_string(),
            sequencer_position_type: "minion".to_string(),
            software: "leech-pod5-cache-test".to_string(),
            system_name: "leech_test_system".to_string(),
            system_type: "minion".to_string(),
            tracking_id: HashMap::new(),
        }
    }

    fn make_read(run_info_idx: u32, read_number: u32, num_samples: u64) -> ReadData {
        ReadData {
            read_id: Uuid::new_v4(),
            read_number,
            start_sample: (read_number as u64 - 1) * num_samples,
            channel: 1,
            well: 1,
            pore_type: "not_set".into(),
            calibration_offset: 0.5,
            calibration_scale: 0.95,
            median_before: 200.0,
            end_reason: EndReason::SignalPositive,
            end_reason_forced: false,
            run_info_index: run_info_idx,
            num_minknow_events: 100,
            tracked_scaling_scale: 1.0,
            tracked_scaling_shift: 0.0,
            predicted_scaling_scale: 1.0,
            predicted_scaling_shift: 0.0,
            num_reads_since_mux_change: 0,
            time_since_mux_change: 0.0,
            num_samples,
            open_pore_level: 220.0,
            expected_open_pore_level: 0.0,
            selected_read_level: 0.0,
            signal_rows: Vec::new(),
        }
    }

    /// A small deterministic (not random) signal so the test doesn't need an
    /// RNG dependency: a xorshift-style mix, seeded per read so distinct reads
    /// don't collide.
    fn synth_signal(n: usize, seed: u64) -> Vec<i16> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state as i32) % 2000 - 1000) as i16
            })
            .collect()
    }

    /// Write `n_reads` synthetic reads to a single POD5 file, returning their
    /// ids as the `String`s [`read_signals_by_ids`] expects.
    fn write_fixture(
        path: &Path,
        acq_id: &str,
        n_reads: usize,
        samples_per_read: usize,
    ) -> Vec<String> {
        let mut writer = Writer::create(path, WriterOptions::default()).expect("Writer::create");
        let run_idx = writer
            .add_run_info(make_run_info(acq_id))
            .expect("add_run_info");
        let mut ids = Vec::with_capacity(n_reads);
        for i in 0..n_reads {
            let read = make_read(run_idx, i as u32 + 1, samples_per_read as u64);
            ids.push(read.read_id.to_string());
            let signal = synth_signal(samples_per_read, 0xA110 + i as u64);
            writer.add_read(read, &signal).expect("add_read");
        }
        writer.finish().expect("writer.finish");
        ids
    }

    #[test]
    fn directory_input_labels_each_read_with_its_own_files_run() {
        // Two files, two acquisitions: `run_info_index` is 0 in both, so
        // indexing the dataset's deduplicated list would give every read the
        // first file's run.
        let tmp = TempDir::new().unwrap();
        let ids_a = write_fixture(&tmp.path().join("a.pod5"), "acq_a", 2, 400);
        let ids_b = write_fixture(&tmp.path().join("b.pod5"), "acq_b", 2, 400);
        let all_ids: Vec<String> = ids_a.iter().chain(ids_b.iter()).cloned().collect();

        let (signals, runs) =
            read_signal_map_and_runs_by_ids(tmp.path().to_str().unwrap(), &all_ids)
                .expect("directory read");
        assert_eq!(signals.len(), all_ids.len());
        for id in &ids_a {
            assert_eq!(runs[id], ("acq_a".to_string(), "FAK_LEECH".to_string()));
        }
        for id in &ids_b {
            assert_eq!(runs[id], ("acq_b".to_string(), "FAK_LEECH".to_string()));
        }
    }

    #[test]
    fn directory_input_matches_calling_once_per_file() {
        let tmp = TempDir::new().unwrap();
        let path_a = tmp.path().join("a.pod5");
        let path_b = tmp.path().join("b.pod5");
        let ids_a = write_fixture(&path_a, "acq_a", 3, 400);
        let ids_b = write_fixture(&path_b, "acq_b", 3, 400);

        let all_ids: Vec<String> = ids_a.iter().chain(ids_b.iter()).cloned().collect();
        let dir = tmp.path().to_str().unwrap();
        let via_dir = read_signals_by_ids(dir, &all_ids).expect("directory read");
        assert_eq!(
            via_dir.len(),
            all_ids.len(),
            "every read across both files must come back from one directory call"
        );

        let mut expected: HashMap<String, (Vec<i16>, f32, f32)> = HashMap::new();
        for (path, ids) in [(&path_a, &ids_a), (&path_b, &ids_b)] {
            for b in read_signals_by_ids(path.to_str().unwrap(), ids).expect("per-file read") {
                expected.insert(
                    b.read_id,
                    (b.signal, b.calibration_offset, b.calibration_scale),
                );
            }
        }

        for b in via_dir {
            let (signal, offset, scale) = expected
                .get(&b.read_id)
                .expect("directory result must be one of the per-file reads");
            assert_eq!(
                &b.signal, signal,
                "signal must match a direct per-file read"
            );
            assert_eq!(b.calibration_offset, *offset);
            assert_eq!(b.calibration_scale, *scale);
        }
    }

    #[test]
    fn ids_no_file_holds_are_absent_not_an_error() {
        let tmp = TempDir::new().unwrap();
        let ids_a = write_fixture(&tmp.path().join("a.pod5"), "acq_a", 2, 400);
        let ids_b = write_fixture(&tmp.path().join("b.pod5"), "acq_b", 2, 400);

        let mut asked = vec![ids_b[1].clone(), Uuid::new_v4().to_string()];
        asked.push("not-a-uuid".to_string());
        asked.push(ids_a[0].clone());
        let mut got: Vec<String> = read_signals_by_ids(tmp.path().to_str().unwrap(), &asked)
            .expect("directory read")
            .into_iter()
            .map(|b| b.read_id)
            .collect();
        got.sort();
        let mut expected = vec![ids_a[0].clone(), ids_b[1].clone()];
        expected.sort();
        assert_eq!(got, expected);
    }

    #[test]
    fn single_file_input_is_unaffected_by_the_dataset_switch() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("only.pod5");
        let ids = write_fixture(&path, "acq_only", 4, 250);

        let map = read_signal_map_by_ids(path.to_str().unwrap(), &ids).expect("single-file read");
        assert_eq!(map.len(), ids.len());
        for id in &ids {
            assert!(map.contains_key(id));
        }
    }
}
