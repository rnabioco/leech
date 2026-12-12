"""
Tests for data preparation module.

Tests LeechRead, chunk extraction, and serialization.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from legacy_encoding import int_to_seq, one_hot_encode_sequence, seq_to_int

from leech.chunking import LeechRead, extract_training_chunks, load_chunks, save_chunks
from leech.configs import ChunkConfig, LabelConfig, MotifConfig
from leech.io.motif_search import find_motif_in_sequence, map_reference_to_query_coords
from leech.preparation import encode_kmer
from leech.splitting import split_chunks_by_read


class TestLeechRead:
    """Test LeechRead dataclass."""

    def test_initialization(self, sample_leech_read):
        """Test LeechRead initialization."""
        assert sample_leech_read.read_id == "test_read_001"
        assert isinstance(sample_leech_read.sequence, str)
        assert isinstance(sample_leech_read.signal, np.ndarray)
        assert isinstance(sample_leech_read.dwells, np.ndarray)

    def test_num_bases_property(self, sample_leech_read):
        """Test num_bases property."""
        assert sample_leech_read.num_bases == len(sample_leech_read.sequence)

    def test_num_samples_property(self, sample_leech_read):
        """Test num_samples property."""
        assert sample_leech_read.num_samples == len(sample_leech_read.signal)

    def test_get_chunk_valid(self, sample_leech_read):
        """Test getting a valid chunk."""
        chunk = sample_leech_read.get_chunk(base_idx=10, signal_context=(200, 200), kmer_context=5)

        assert chunk is not None
        assert "signal" in chunk
        assert "sequence" in chunk
        assert "dwell" in chunk
        assert "features" in chunk
        assert "base_idx" in chunk

    def test_get_chunk_invalid_base_idx(self, sample_leech_read):
        """Test that get_chunk returns None for truly invalid indices."""
        # Negative index
        chunk = sample_leech_read.get_chunk(base_idx=-1, kmer_context=5)
        assert chunk is None

        # Index beyond sequence length
        chunk = sample_leech_read.get_chunk(base_idx=sample_leech_read.num_bases, kmer_context=5)
        assert chunk is None

    def test_get_chunk_edge_base_idx(self, sample_leech_read):
        """Test that get_chunk handles edge positions with padding."""
        # Near start - should return chunk with N-padded kmer
        chunk = sample_leech_read.get_chunk(base_idx=2, kmer_context=5)
        assert chunk is not None
        assert "N" in chunk["sequence"]

        # Near end - should return chunk with N-padded kmer
        chunk = sample_leech_read.get_chunk(
            base_idx=sample_leech_read.num_bases - 2, kmer_context=5
        )
        assert chunk is not None
        assert "N" in chunk["sequence"]

    def test_get_chunk_signal_length(self, sample_leech_read):
        """Test that signal chunk has correct length."""
        left_context = 100
        right_context = 150

        chunk = sample_leech_read.get_chunk(
            base_idx=10, signal_context=(left_context, right_context), kmer_context=5
        )

        if chunk is not None:
            assert len(chunk["signal"]) == left_context + right_context

    def test_get_chunk_sequence_length(self, sample_leech_read):
        """Test that sequence chunk has correct length."""
        kmer_context = 5

        chunk = sample_leech_read.get_chunk(base_idx=10, kmer_context=kmer_context)

        if chunk is not None:
            assert len(chunk["sequence"]) == 2 * kmer_context + 1

    def test_get_chunk_dwell_length(self, sample_leech_read):
        """Test that dwell chunk has correct length."""
        kmer_context = 5

        chunk = sample_leech_read.get_chunk(base_idx=10, kmer_context=kmer_context)

        if chunk is not None:
            assert len(chunk["dwell"]) == 2 * kmer_context + 1

    def test_get_chunk_features_shape(self, sample_leech_read):
        """Test that features have correct shape."""
        kmer_context = 5

        chunk = sample_leech_read.get_chunk(base_idx=10, kmer_context=kmer_context)

        if chunk is not None and chunk["features"].size > 0:
            num_features = chunk["features"].shape[0]
            feature_len = chunk["features"].shape[1]
            assert feature_len == 2 * kmer_context + 1
            assert num_features > 0


class TestExtractTrainingChunks:
    """Test extract_training_chunks function."""

    def test_extract_without_motif(self, sample_leech_read):
        """Test extracting chunks without motif filtering."""
        chunks = extract_training_chunks(
            sample_leech_read,
            motif_config=MotifConfig(),
            chunk_config=ChunkConfig(),
            labeling=LabelConfig(label="charged", label_int=1),
        )

        assert len(chunks) > 0
        assert all(chunk["label"] == "charged" for chunk in chunks)
        assert all(chunk["label_int"] == 1 for chunk in chunks)
        assert all(chunk["read_id"] == sample_leech_read.read_id for chunk in chunks)

    def test_extract_with_motif(self, sample_leech_read):
        """Test extracting chunks with motif filtering."""
        from leech.io.motif_search import get_motif_searcher

        # Use a motif that exists in the sequence
        motif = sample_leech_read.sequence[7:10]  # 3-base motif

        # Create motif searcher
        motif_searcher = get_motif_searcher(mode="bam")

        chunks = extract_training_chunks(
            sample_leech_read,
            motif_config=MotifConfig(motif=motif, motif_offset=1),
            chunk_config=ChunkConfig(),
            labeling=LabelConfig(label="uncharged", label_int=0),
            motif_searcher=motif_searcher,
        )

        # Should find at least one occurrence
        assert len(chunks) >= 1
        assert all(chunk["label"] == "uncharged" for chunk in chunks)
        assert all(chunk["label_int"] == 0 for chunk in chunks)

    def test_extract_with_nonexistent_motif(self, sample_leech_read):
        """Test extracting with a motif that doesn't exist."""
        from leech.io.motif_search import get_motif_searcher

        motif = "ZZZZZ"  # Invalid motif

        # Create motif searcher
        motif_searcher = get_motif_searcher(mode="bam")

        chunks = extract_training_chunks(
            sample_leech_read,
            motif_config=MotifConfig(motif=motif),
            chunk_config=ChunkConfig(),
            labeling=LabelConfig(label="uncharged", label_int=0),
            motif_searcher=motif_searcher,
        )

        # Should find no chunks
        assert len(chunks) == 0

    def test_chunk_structure(self, sample_leech_read):
        """Test that extracted chunks have correct structure."""
        chunks = extract_training_chunks(
            sample_leech_read,
            motif_config=MotifConfig(),
            chunk_config=ChunkConfig(),
            labeling=LabelConfig(label="charged", label_int=1),
        )

        for chunk in chunks:
            assert "signal" in chunk
            assert "sequence" in chunk
            assert "dwell" in chunk
            assert "features" in chunk
            assert "base_idx" in chunk
            assert "label" in chunk
            assert "read_id" in chunk


class TestChunkSerialization:
    """Test save_chunks and load_chunks functions."""

    def test_save_and_load_chunks(self, sample_chunks, tmp_path):
        """Test saving and loading chunks."""
        output_file = tmp_path / "test_chunks.npz"

        # Save
        save_chunks(sample_chunks, output_file)
        assert output_file.exists()

        # Load
        loaded_chunks = load_chunks(output_file)
        assert len(loaded_chunks) == len(sample_chunks)

    def test_loaded_chunk_structure(self, sample_chunks, tmp_path):
        """Test that loaded chunks have correct structure."""
        output_file = tmp_path / "test_chunks.npz"

        save_chunks(sample_chunks, output_file)
        loaded_chunks = load_chunks(output_file)

        for chunk in loaded_chunks:
            assert "signal" in chunk
            assert "sequence" in chunk
            assert "dwell" in chunk
            assert "features" in chunk
            assert "label" in chunk
            assert "read_id" in chunk
            assert "base_idx" in chunk

    def test_loaded_chunk_values(self, sample_chunks, tmp_path):
        """Test that loaded chunk values match original."""
        output_file = tmp_path / "test_chunks.npz"

        save_chunks(sample_chunks, output_file)
        loaded_chunks = load_chunks(output_file)

        # Compare first chunk
        orig = sample_chunks[0]
        loaded = loaded_chunks[0]

        np.testing.assert_array_almost_equal(orig["signal"], loaded["signal"])
        assert orig["sequence"] == loaded["sequence"]
        np.testing.assert_array_almost_equal(orig["dwell"], loaded["dwell"])
        assert orig["label"] == loaded["label"]  # String label
        assert orig["label_int"] == loaded["label_int"]  # Numeric label
        assert orig["read_id"] == loaded["read_id"]

    def test_save_empty_chunks_raises(self, tmp_path):
        """Test that saving empty chunks raises ValueError."""
        output_file = tmp_path / "empty.npz"

        with pytest.raises(ValueError, match="No chunks to save"):
            save_chunks([], output_file)

    def test_save_creates_directory(self, sample_chunks, tmp_path):
        """Test that save_chunks creates parent directories."""
        output_file = tmp_path / "subdir" / "test_chunks.npz"

        save_chunks(sample_chunks, output_file)
        assert output_file.exists()


class TestSequenceEncoding:
    """Test sequence encoding functions."""

    def test_seq_to_int_basic(self):
        """Test basic DNA sequence to integer encoding."""
        seq = "ACGT"
        encoded = seq_to_int(seq)

        expected = np.array([0, 1, 2, 3])
        np.testing.assert_array_equal(encoded, expected)

    def test_seq_to_int_with_n(self):
        """Test encoding with N (unknown base)."""
        seq = "ACGTN"
        encoded = seq_to_int(seq)

        expected = np.array([0, 1, 2, 3, 4])
        np.testing.assert_array_equal(encoded, expected)

    def test_seq_to_int_with_uracil(self):
        """Test that U (RNA) is treated as T."""
        seq = "ACGU"
        encoded = seq_to_int(seq)

        expected = np.array([0, 1, 2, 3])  # U -> 3 (same as T)
        np.testing.assert_array_equal(encoded, expected)

    def test_seq_to_int_lowercase(self):
        """Test that lowercase sequences work."""
        seq = "acgt"
        encoded = seq_to_int(seq)

        expected = np.array([0, 1, 2, 3])
        np.testing.assert_array_equal(encoded, expected)

    def test_int_to_seq_basic(self):
        """Test integer to sequence conversion."""
        int_seq = np.array([0, 1, 2, 3])
        seq = int_to_seq(int_seq)

        assert seq == "ACGT"

    def test_int_to_seq_with_n(self):
        """Test integer to sequence with N."""
        int_seq = np.array([0, 1, 2, 3, 4])
        seq = int_to_seq(int_seq)

        assert seq == "ACGTN"

    def test_seq_to_int_to_seq_roundtrip(self):
        """Test that encoding then decoding recovers original."""
        original = "ACGTACGT"
        encoded = seq_to_int(original)
        decoded = int_to_seq(encoded)

        assert decoded == original

    def test_one_hot_encode_sequence_basic(self):
        """Test one-hot encoding of sequence."""
        seq = "ACG"
        kmer_len = 1

        encoded = one_hot_encode_sequence(seq, kmer_len)

        # Should be shape (kmer_len * 4, seq_len) = (4, 3)
        assert encoded.shape == (4, 3)

        # Check specific positions
        assert encoded[0, 0] == 1.0  # A at position 0
        assert encoded[1, 1] == 1.0  # C at position 1
        assert encoded[2, 2] == 1.0  # G at position 2

    def test_encode_kmer_basic(self):
        """Test encode_kmer function."""
        seq = "ACGT"
        encoded = encode_kmer(seq)

        assert isinstance(encoded, torch.Tensor)
        assert encoded.shape == (4, 4)  # 4 bases x 4 positions

        # Check one-hot property: each column should sum to 1
        assert torch.all(encoded.sum(dim=0) == 1.0)

    def test_encode_kmer_with_n(self):
        """Test encode_kmer with N (unknown base)."""
        seq = "ACGTN"
        encoded = encode_kmer(seq)

        # N should be encoded as all zeros
        assert torch.all(encoded[:, 4] == 0.0)

    def test_encode_kmer_dtype(self):
        """Test that encode_kmer returns float32."""
        seq = "ACGT"
        encoded = encode_kmer(seq)

        assert encoded.dtype == torch.float32


class TestDataPrepEdgeCases:
    """Test edge cases in data preparation."""

    def test_leech_read_with_no_labels(self, sample_leech_read):
        """Test LeechRead without labels."""
        assert sample_leech_read.labels is None

        # Getting chunk without labels should work
        chunk = sample_leech_read.get_chunk(base_idx=10)
        assert chunk is not None
        assert chunk["label"] is None

    def test_leech_read_with_labels(self, sample_leech_read):
        """Test LeechRead with labels."""
        labels = np.ones(sample_leech_read.num_bases, dtype=np.int64)
        sample_leech_read.labels = labels

        chunk = sample_leech_read.get_chunk(base_idx=10)
        assert chunk is not None
        assert chunk["label"] == 1

    def test_get_chunk_at_signal_boundary(self, sample_leech_read):
        """Test get_chunk when signal context extends beyond boundaries."""
        # Try to get chunk near the end with large context
        base_idx = sample_leech_read.num_bases - 10
        chunk = sample_leech_read.get_chunk(
            base_idx=base_idx, signal_context=(5000, 5000), kmer_context=5
        )

        # Should return zero-padded chunk (remora convention)
        assert chunk is not None
        assert len(chunk["signal"]) == 10000
        # Signal should be mostly zeros (padded beyond boundaries)
        assert np.sum(chunk["signal"] == 0.0) > 0

    def test_chunks_with_empty_features(self, sample_signal, sample_sequence, sample_move_table):
        """Test chunks with empty feature dict."""
        seq_to_sig_map = sample_move_table.to_seq_to_sig_map()
        dwells = np.diff(seq_to_sig_map)

        # Create LeechRead with no features
        leech_read = LeechRead(
            read_id="test_read_no_features",
            sequence=sample_sequence,
            signal=sample_signal,
            seq_to_sig_map=seq_to_sig_map,
            dwells=dwells,
            dwell_features={},  # Empty
            signal_features={},  # Empty
        )

        chunk = leech_read.get_chunk(base_idx=10)
        if chunk is not None:
            assert chunk["features"].size == 0  # Empty array


class TestReferenceBasedMotifSearch:
    """Test reference-based motif search functions."""

    def test_find_motif_in_sequence_basic(self):
        """Test finding a motif in a reference sequence."""
        ref_seq = "ACGTACGTCCAACGT"
        motif = "CCA"

        positions = find_motif_in_sequence(ref_seq, motif)

        # Should find "CCA" at position 8
        assert 8 in positions
        assert len(positions) >= 1

    def test_find_motif_in_sequence_multiple(self):
        """Test finding multiple occurrences of motif."""
        ref_seq = "CCAACGTCCAACGTCCA"
        motif = "CCA"

        positions = find_motif_in_sequence(ref_seq, motif)

        # Should find at positions 0, 7, 14
        assert len(positions) == 3
        assert 0 in positions
        assert 7 in positions
        assert 14 in positions

    def test_find_motif_in_sequence_region(self):
        """Test finding motif only within specified region."""
        ref_seq = "ACGTCCAACGTCCA"
        motif = "CCA"
        ref_start = 5  # Start after first CCA
        ref_end = len(ref_seq)

        positions = find_motif_in_sequence(ref_seq, motif, ref_start, ref_end)

        # Should only find the second CCA at position 11
        assert 11 in positions
        assert 4 not in positions  # First CCA is before ref_start

    def test_find_motif_in_sequence_not_found(self):
        """Test when motif is not found."""
        ref_seq = "ACGTACGTACGT"
        motif = "TTT"

        positions = find_motif_in_sequence(ref_seq, motif)

        assert len(positions) == 0


class TestSplitChunksByRead:
    """Test split_chunks_by_read function for preventing data leakage."""

    def test_split_chunks_by_read_no_overlap(self):
        """Test that no read ID appears in multiple splits."""
        # Create chunks from multiple reads
        chunks = []
        for read_num in range(100):
            read_id = f"read_{read_num:03d}"
            # Each read has 5 chunks
            for chunk_num in range(5):
                chunks.append(
                    {
                        "read_id": read_id,
                        "signal": np.random.randn(400),
                        "sequence": "ACGT" * 3,
                        "dwell": np.random.randn(11),
                        "features": np.random.randn(3, 11),
                        "label": chunk_num % 2,
                        "base_idx": chunk_num,
                    }
                )

        train, val, test = split_chunks_by_read(chunks, train_frac=0.7, val_frac=0.15, seed=42)

        # Extract read IDs from each split
        train_reads = {c["read_id"] for c in train}
        val_reads = {c["read_id"] for c in val}
        test_reads = {c["read_id"] for c in test}

        # Verify no overlap
        assert len(train_reads & val_reads) == 0, "Train and val share read IDs"
        assert len(train_reads & test_reads) == 0, "Train and test share read IDs"
        assert len(val_reads & test_reads) == 0, "Val and test share read IDs"

    def test_split_chunks_by_read_all_chunks_assigned(self):
        """Test that all chunks are assigned to exactly one split."""
        chunks = []
        for read_num in range(50):
            read_id = f"read_{read_num:03d}"
            for chunk_num in range(3):
                chunks.append(
                    {
                        "read_id": read_id,
                        "signal": np.random.randn(400),
                        "sequence": "ACGT" * 3,
                        "dwell": np.random.randn(11),
                        "features": np.random.randn(3, 11),
                        "label": 0,
                        "base_idx": chunk_num,
                    }
                )

        train, val, test = split_chunks_by_read(chunks, train_frac=0.6, val_frac=0.2, seed=42)

        # Verify all chunks are assigned
        assert len(train) + len(val) + len(test) == len(chunks)

    def test_split_chunks_by_read_fractions(self):
        """Test that splits have approximately correct proportions."""
        chunks = []
        for read_num in range(100):
            read_id = f"read_{read_num:03d}"
            # Single chunk per read for easier proportion checking
            chunks.append(
                {
                    "read_id": read_id,
                    "signal": np.random.randn(400),
                    "sequence": "ACGT" * 3,
                    "dwell": np.random.randn(11),
                    "features": np.random.randn(3, 11),
                    "label": 0,
                    "base_idx": 0,
                }
            )

        train, val, test = split_chunks_by_read(chunks, train_frac=0.7, val_frac=0.15, seed=42)

        # With 100 reads: expect ~70 train, ~15 val, ~15 test
        assert 65 <= len(train) <= 75, f"Train has {len(train)}, expected ~70"
        assert 10 <= len(val) <= 20, f"Val has {len(val)}, expected ~15"
        assert 10 <= len(test) <= 20, f"Test has {len(test)}, expected ~15"

    def test_split_chunks_by_read_keeps_read_chunks_together(self):
        """Test that all chunks from same read go to same split."""
        chunks = []
        for read_num in range(30):
            read_id = f"read_{read_num:03d}"
            # Each read has 10 chunks
            for chunk_num in range(10):
                chunks.append(
                    {
                        "read_id": read_id,
                        "signal": np.random.randn(400),
                        "sequence": "ACGT" * 3,
                        "dwell": np.random.randn(11),
                        "features": np.random.randn(3, 11),
                        "label": 0,
                        "base_idx": chunk_num,
                    }
                )

        train, val, test = split_chunks_by_read(chunks, train_frac=0.6, val_frac=0.2, seed=42)

        # Count chunks per read in each split
        from collections import Counter

        train_read_counts = Counter(c["read_id"] for c in train)
        val_read_counts = Counter(c["read_id"] for c in val)
        test_read_counts = Counter(c["read_id"] for c in test)

        # Every read should have all 10 chunks in one split only
        for read_id, count in train_read_counts.items():
            assert count == 10, f"Read {read_id} has {count} chunks in train, expected 10"
            assert read_id not in val_read_counts
            assert read_id not in test_read_counts

        for read_id, count in val_read_counts.items():
            assert count == 10
            assert read_id not in train_read_counts
            assert read_id not in test_read_counts

        for read_id, count in test_read_counts.items():
            assert count == 10
            assert read_id not in train_read_counts
            assert read_id not in val_read_counts

    def test_split_chunks_by_read_reproducibility(self):
        """Test that same seed produces same split."""
        chunks = []
        for read_num in range(50):
            read_id = f"read_{read_num:03d}"
            chunks.append(
                {
                    "read_id": read_id,
                    "signal": np.random.randn(400),
                    "sequence": "ACGT" * 3,
                    "dwell": np.random.randn(11),
                    "features": np.random.randn(3, 11),
                    "label": 0,
                    "base_idx": 0,
                }
            )

        # Split twice with same seed
        train1, val1, test1 = split_chunks_by_read(chunks, train_frac=0.7, val_frac=0.15, seed=123)
        train2, val2, test2 = split_chunks_by_read(chunks, train_frac=0.7, val_frac=0.15, seed=123)

        # Should be identical
        train_ids1 = {c["read_id"] for c in train1}
        train_ids2 = {c["read_id"] for c in train2}
        assert train_ids1 == train_ids2

    def test_split_is_independent_of_chunk_order(self):
        """Same seed, same reads, shuffled arrival order -> same split.

        `split_chunks_by_read` used to shuffle `list(read_to_chunks.keys())`,
        i.e. chunk arrival order, so the assignment depended on how the corpus
        happened to be prepared. The Python prepare backend already returns
        batches through `imap_unordered`, which means a seeded split was not
        actually reproducible on that path -- and any future reordering of
        reads (e.g. POD5 storage order) would silently move reads between
        train and test.
        """
        import random as _random

        chunks = []
        for read_num in range(60):
            read_id = f"read_{read_num:03d}"
            for chunk_num in range(2):
                chunks.append(
                    {
                        "read_id": read_id,
                        "signal": np.random.randn(400),
                        "sequence": "ACGT" * 3,
                        "dwell": np.random.randn(11),
                        "features": np.random.randn(3, 11),
                        "label": 0,
                        "base_idx": chunk_num,
                    }
                )

        shuffled = list(chunks)
        _random.Random(7).shuffle(shuffled)
        assert [c["read_id"] for c in shuffled] != [c["read_id"] for c in chunks]

        def split_ids(cs):
            return [
                {c["read_id"] for c in part}
                for part in split_chunks_by_read(cs, train_frac=0.7, val_frac=0.15, seed=123)
            ]

        assert split_ids(chunks) == split_ids(shuffled)

    def test_split_chunks_by_read_invalid_fractions(self):
        """Test that invalid fractions raise ValueError."""
        chunks = [{"read_id": "read_1", "signal": np.random.randn(400)}]

        with pytest.raises(ValueError, match="must be <= 1.0"):
            split_chunks_by_read(chunks, train_frac=0.8, val_frac=0.3, seed=42)


class TestCIGARMapping:
    """Test CIGAR string coordinate mapping."""

    def test_map_reference_to_query_all_matches(self):
        """Test mapping with simple match CIGAR (all M operations)."""
        # Create mock alignment with CIGAR: 20M
        import pysam

        # Create a properly constructed alignment
        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 20  # 20 bases
        aln.reference_start = 100
        aln.cigartuples = [(0, 20)]  # 20M (BAM_CMATCH)
        # reference_end is automatically calculated from CIGAR: 100 + 20 = 120
        # query_alignment_start is automatically 0 (no soft clips)

        # Map reference positions 105-110 to query
        result = map_reference_to_query_coords(aln, 105, 110, skip_indels=False)

        assert result is not None
        query_start, query_end = result
        # With all matches, query positions = ref positions - ref_start
        assert query_start == 5  # 105 - 100
        assert query_end == 10  # 110 - 100

    def test_map_reference_to_query_with_insertion(self):
        """Test mapping when there's an insertion in the motif region."""
        import pysam

        # CIGAR: 10M 3I 10M (insertion in the middle)
        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 23  # 10 + 3 + 10 = 23 bases
        aln.reference_start = 100
        aln.cigartuples = [(0, 10), (1, 3), (0, 10)]  # 10M 3I 10M
        # reference_end = 100 + 10 + 10 = 120 (insertion doesn't consume ref)

        # Map across the insertion (ref 108-112 includes the insertion point)
        result = map_reference_to_query_coords(aln, 108, 112, skip_indels=True)

        # Should return None when skip_indels=True
        assert result is None

    def test_map_reference_to_query_with_deletion(self):
        """Test mapping when there's a deletion in the motif region."""
        import pysam

        # CIGAR: 10M 3D 10M (deletion in the middle)
        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 20  # 10 + 10 = 20 bases (deletion doesn't consume query)
        aln.reference_start = 100
        aln.cigartuples = [(0, 10), (2, 3), (0, 10)]  # 10M 3D 10M
        # reference_end = 100 + 10 + 3 + 10 = 123 (deletion consumes ref)

        # Map across the deletion (ref 108-115 includes the deletion)
        result = map_reference_to_query_coords(aln, 108, 115, skip_indels=True)

        # Should return None when skip_indels=True
        assert result is None

    def test_map_reference_to_query_skip_indels_false(self):
        """Test that mapping works with skip_indels=False even with indels."""
        import pysam

        # CIGAR: 10M 3I 10M
        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 23  # 10 + 3 + 10 = 23 bases
        aln.reference_start = 100
        aln.cigartuples = [(0, 10), (1, 3), (0, 10)]  # 10M 3I 10M
        # reference_end = 120

        # Map a region before the insertion
        result = map_reference_to_query_coords(aln, 102, 105, skip_indels=False)

        assert result is not None
        query_start, query_end = result
        assert query_start == 2  # 102 - 100
        assert query_end == 5  # 105 - 100

    def test_map_reference_to_query_out_of_bounds(self):
        """Test mapping when requested region is outside aligned region."""
        import pysam

        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 20  # 20 bases
        aln.reference_start = 100
        aln.cigartuples = [(0, 20)]  # 20M
        # reference_end = 120

        # Try to map region before alignment starts
        result = map_reference_to_query_coords(aln, 50, 55, skip_indels=False)
        assert result is None

        # Try to map region after alignment ends
        result = map_reference_to_query_coords(aln, 150, 155, skip_indels=False)
        assert result is None

    def test_map_reference_to_query_with_soft_clip(self):
        """Test mapping with soft-clipped bases."""
        import pysam

        # CIGAR: 5S 15M 5S (soft clips at both ends)
        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 25  # 5 + 15 + 5 = 25 bases
        aln.reference_start = 100
        aln.cigartuples = [(4, 5), (0, 15), (4, 5)]  # 5S 15M 5S
        # reference_end = 100 + 15 = 115 (only 15M consumes reference)
        # query_alignment_start = 5 (automatically computed from 5S)

        # Map within the matched region
        result = map_reference_to_query_coords(aln, 105, 110, skip_indels=False)

        assert result is not None
        query_start, query_end = result
        # Query positions account for soft clip offset
        # CIGAR processes: 5S (query 0->5), then 15M (ref 100-114 maps to query 5-19)
        # At ref 105 (5 bases into match): query = 5 + 5 = 10
        # At ref 110 (10 bases into match): query = 5 + 10 = 15
        assert query_start == 10
        assert query_end == 15

    def test_map_reference_to_query_insertion_at_boundary(self):
        """Test insertion exactly at the start boundary of region."""
        import pysam

        # CIGAR: 10M 3I 10M - insertion at position 110
        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 23
        aln.reference_start = 100
        aln.cigartuples = [(0, 10), (1, 3), (0, 10)]  # 10M 3I 10M

        # Map region that starts right at the insertion point
        result = map_reference_to_query_coords(aln, 110, 115, skip_indels=True)
        # Should return None because insertion is at the boundary
        assert result is None

        # With skip_indels=False, should work
        result = map_reference_to_query_coords(aln, 110, 115, skip_indels=False)
        assert result is not None

    def test_map_reference_to_query_deletion_at_boundary(self):
        """Test deletion exactly at the start boundary of region."""
        import pysam

        # CIGAR: 10M 3D 10M - deletion at position 110-112
        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 20
        aln.reference_start = 100
        aln.cigartuples = [(0, 10), (2, 3), (0, 10)]  # 10M 3D 10M

        # Map region starting right after deletion
        result = map_reference_to_query_coords(aln, 113, 118, skip_indels=False)
        assert result is not None

        # Map region that includes the deletion
        result = map_reference_to_query_coords(aln, 110, 115, skip_indels=True)
        assert result is None

    def test_map_reference_to_query_multiple_indels(self):
        """Test multiple insertions and deletions in the region."""
        import pysam

        # CIGAR: 5M 2I 5M 2D 5M - complex pattern
        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 12  # 5 + 2 + 5 = 12 (no deletion in query)
        aln.reference_start = 100
        aln.cigartuples = [(0, 5), (1, 2), (0, 5), (2, 2), (0, 5)]

        # Map region that includes both insertion and deletion
        result = map_reference_to_query_coords(aln, 102, 115, skip_indels=True)
        # Should return None due to indels
        assert result is None

    def test_map_reference_to_query_with_hard_clip(self):
        """Test that hard clips are handled correctly (ignored)."""
        import pysam

        # CIGAR: 5H 20M 5H - hard clips at both ends
        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 20  # Hard clips not in sequence
        aln.reference_start = 100
        aln.cigartuples = [(5, 5), (0, 20), (5, 5)]  # 5H 20M 5H

        # Map normally - hard clips should be ignored
        result = map_reference_to_query_coords(aln, 105, 110, skip_indels=False)
        assert result is not None
        query_start, query_end = result
        # Hard clips don't affect query positions
        assert query_start == 5
        assert query_end == 10

    def test_map_reference_to_query_complex_with_soft_and_hard(self):
        """Test complex CIGAR with both soft and hard clips."""
        import pysam

        # CIGAR: 5H 3S 15M 3S 5H
        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 21  # 3 + 15 + 3 (no hard clips in seq)
        aln.reference_start = 100
        aln.cigartuples = [(5, 5), (4, 3), (0, 15), (4, 3), (5, 5)]

        result = map_reference_to_query_coords(aln, 105, 110, skip_indels=False)
        assert result is not None
        query_start, query_end = result
        # 5H (ignored) + 3S (query 0->3) + 5M (query 3->8)
        assert query_start == 8  # 3 (soft) + 5 (offset)
        assert query_end == 13  # 3 (soft) + 10 (offset)

    def test_map_reference_to_query_exact_alignment_boundaries(self):
        """Test mapping at exact start and end of alignment."""
        import pysam

        # CIGAR: 20M
        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 20
        aln.reference_start = 100
        aln.cigartuples = [(0, 20)]  # 20M

        # Map from exact start
        result = map_reference_to_query_coords(aln, 100, 105, skip_indels=False)
        assert result is not None
        assert result == (0, 5)

        # Map to exact end
        result = map_reference_to_query_coords(aln, 115, 120, skip_indels=False)
        assert result is not None
        assert result == (15, 20)

        # Map entire alignment
        result = map_reference_to_query_coords(aln, 100, 120, skip_indels=False)
        assert result is not None
        assert result == (0, 20)

    def test_map_reference_to_query_single_base(self):
        """Test mapping a single base."""
        import pysam

        aln = pysam.AlignedSegment()
        aln.query_sequence = "A" * 20
        aln.reference_start = 100
        aln.cigartuples = [(0, 20)]  # 20M

        # Map single base at position 105
        result = map_reference_to_query_coords(aln, 105, 106, skip_indels=False)
        assert result is not None
        assert result == (5, 6)


class TestSaveChunksUncompressed:
    """Test save_chunks with compressed=False."""

    def test_uncompressed_round_trip(self, sample_chunks, tmp_path):
        """Test that uncompressed save/load round-trips correctly."""
        output_file = tmp_path / "uncompressed.npz"

        save_chunks(sample_chunks, output_file, compressed=False)
        assert output_file.exists()

        loaded = load_chunks(output_file)
        assert len(loaded) == len(sample_chunks)

        # Verify values match
        for orig, loaded_chunk in zip(sample_chunks, loaded, strict=True):
            np.testing.assert_array_almost_equal(orig["signal"], loaded_chunk["signal"])
            assert orig["sequence"] == loaded_chunk["sequence"]
            assert orig["read_id"] == loaded_chunk["read_id"]

    def test_uncompressed_larger_file(self, sample_chunks, tmp_path):
        """Test that uncompressed files are >= compressed files."""
        compressed_file = tmp_path / "compressed.npz"
        uncompressed_file = tmp_path / "uncompressed.npz"

        save_chunks(sample_chunks, compressed_file, compressed=True)
        save_chunks(sample_chunks, uncompressed_file, compressed=False)

        assert uncompressed_file.stat().st_size >= compressed_file.stat().st_size


class TestMergeArraysBySplit:
    """Test _merge_arrays_by_split helper."""

    def _make_chunk_file(self, tmp_path, name, chunks):
        """Helper to save chunks to a file."""
        path = tmp_path / f"{name}.npz"
        save_chunks(chunks, path)
        return path

    def _make_chunks(self, read_prefix, label, n_reads=10, chunks_per_read=3):
        """Helper to create test chunks."""
        chunks = []
        for r in range(n_reads):
            for c in range(chunks_per_read):
                chunks.append(
                    {
                        "read_id": f"{read_prefix}_read_{r:03d}",
                        "signal": np.random.randn(400).astype(np.float32),
                        "sequence": "ACGT" * 3,
                        "dwell": np.random.randn(11).astype(np.float32),
                        "features": np.random.randn(3, 11).astype(np.float32),
                        "label": label,
                        "label_int": 0,
                        "base_idx": c,
                        "feature_start": -5,
                        "feature_end": 5,
                        "source_group": "",
                    }
                )
        return chunks

    def test_basic_merge(self, tmp_path):
        """Test basic array-level merge without overrides."""
        from leech.splitting.splitter import _merge_arrays_by_split

        chunks_a = self._make_chunks("a", "Ala", n_reads=10)
        chunks_b = self._make_chunks("b", "Gly", n_reads=10)

        path_a = self._make_chunk_file(tmp_path, "ala", chunks_a)
        path_b = self._make_chunk_file(tmp_path, "gly", chunks_b)

        # Collect all read IDs and split
        all_reads = sorted({c["read_id"] for c in chunks_a + chunks_b})
        n = len(all_reads)
        train_ids = set(all_reads[: int(n * 0.7)])
        val_ids = set(all_reads[int(n * 0.7) : int(n * 0.85)])
        test_ids = set(all_reads[int(n * 0.85) :])

        out_dir = tmp_path / "out"
        out_dir.mkdir()

        counts = _merge_arrays_by_split(
            input_paths=[path_a, path_b],
            split_read_ids={"train": train_ids, "val": val_ids, "test": test_ids},
            output_paths={
                "train": out_dir / "train.npz",
                "val": out_dir / "val.npz",
                "test": out_dir / "test.npz",
            },
        )

        total = counts["train"] + counts["val"] + counts["test"]
        assert total == len(chunks_a) + len(chunks_b)

        # Verify output files are loadable
        loaded_train = load_chunks(out_dir / "train.npz")
        assert len(loaded_train) == counts["train"]

    def test_label_overrides(self, tmp_path):
        """Test that label_overrides correctly relabels arrays."""
        from leech.splitting.splitter import _merge_arrays_by_split

        chunks_a = self._make_chunks("a", "Ala", n_reads=5)
        chunks_b = self._make_chunks("b", "Gly", n_reads=5)

        path_a = self._make_chunk_file(tmp_path, "ala", chunks_a)
        path_b = self._make_chunk_file(tmp_path, "gly", chunks_b)

        all_reads = sorted({c["read_id"] for c in chunks_a + chunks_b})
        train_ids = set(all_reads)  # Put all in train for simplicity

        out_dir = tmp_path / "out"
        out_dir.mkdir()

        _merge_arrays_by_split(
            input_paths=[path_a, path_b],
            split_read_ids={"train": train_ids},
            output_paths={"train": out_dir / "train.npz"},
            label_overrides={
                path_a: (0, "Ala"),
                path_b: (1, "Gly"),
            },
        )

        # Load and check labels
        loaded = load_chunks(out_dir / "train.npz")
        labels_int = {c["label_int"] for c in loaded}
        assert 0 in labels_int
        assert 1 in labels_int

        # Check that Ala chunks got label_int=0 and Gly got label_int=1
        for c in loaded:
            if "a_read" in c["read_id"]:
                assert c["label_int"] == 0
            elif "b_read" in c["read_id"]:
                assert c["label_int"] == 1

    def test_source_group_overrides(self, tmp_path):
        """Test that source_group_overrides correctly sets source groups."""
        from leech.splitting.splitter import _merge_arrays_by_split

        chunks_a = self._make_chunks("a", "Ala", n_reads=5)
        path_a = self._make_chunk_file(tmp_path, "ala", chunks_a)

        all_reads = {c["read_id"] for c in chunks_a}
        out_dir = tmp_path / "out"
        out_dir.mkdir()

        _merge_arrays_by_split(
            input_paths=[path_a],
            split_read_ids={"train": all_reads},
            output_paths={"train": out_dir / "train.npz"},
            source_group_overrides={path_a: "my_source"},
        )

        loaded = load_chunks(out_dir / "train.npz")
        for c in loaded:
            assert c["source_group"] == "my_source"


class TestFeatureChannelOrder:
    """Audit R3: feature rows are ordered once per read, and the order is fixed.

    Row order is the model's input channel order, so it is baked into every
    trained checkpoint. It used to be whatever `{**dwell, **signal}` produced
    inside `get_chunk`, rebuilt per focus base and asserted nowhere.
    """

    EXPECTED = [
        "dwell",
        "dwell_log",
        "dwell_mean",
        "dwell_std",
        "dwell_ratio",
        "level_mean",
        "level_median",
        "level_std",
        "level_range",
        "kmer_expected",
        "kmer_residual",
        "kmer_residual_abs",
    ]

    @staticmethod
    def _build_read(num_bases=40, dwell=8, seed=3):
        """A LeechRead whose feature dicts are built the way `reader.py` builds them."""
        from leech.features import (
            compute_dwell_features,
            compute_kmer_residual_features,
            compute_signal_features,
        )

        rng = np.random.default_rng(seed)
        seq_to_sig = np.arange(num_bases + 1, dtype=np.int64) * dwell
        signal = rng.standard_normal(num_bases * dwell).astype(np.float32)
        sequence = "".join(rng.choice(list("ACGT"), num_bases))
        dwells = np.diff(seq_to_sig)

        dwell_feats = compute_dwell_features(dwells)
        signal_feats = compute_signal_features(signal, seq_to_sig)
        # preparation.reader folds the residual rows into signal_features.
        signal_feats.update(
            compute_kmer_residual_features(signal, seq_to_sig, sequence, {}, kmer_len=1)
        )
        return LeechRead(
            read_id="chan_order",
            sequence=sequence,
            signal=signal,
            seq_to_sig_map=seq_to_sig,
            dwells=dwells,
            dwell_features=dwell_feats,
            signal_features=signal_feats,
        )

    def test_channel_names_and_order(self):
        read = self._build_read()
        assert [name for name, _ in read.feature_channels] == self.EXPECTED

    def test_unset_feature_channels_matches_the_constants_default(self):
        """`LeechRead(feature_channel_names=None)` must reproduce
        `leech.constants.DEFAULT_FEATURE_CHANNELS` exactly -- the "config
        without the key means the historical twelve" fallback issue #358
        introduced.
        """
        from leech.constants import DEFAULT_FEATURE_CHANNELS

        assert self.EXPECTED == DEFAULT_FEATURE_CHANNELS

    def test_custom_feature_channels_select_and_order_by_name(self):
        """A non-default ``--feature-channels`` list (issue #358) selects a
        subset of the computed columns, in the requested order -- including
        ``level_skew``/``level_kurtosis``, which are not in the default list.
        """
        from leech.features import (
            compute_dwell_features,
            compute_kmer_residual_features,
            compute_signal_features,
        )

        num_bases, dwell, seed = 40, 8, 3
        rng = np.random.default_rng(seed)
        seq_to_sig = np.arange(num_bases + 1, dtype=np.int64) * dwell
        signal = rng.standard_normal(num_bases * dwell).astype(np.float32)
        sequence = "".join(rng.choice(list("ACGT"), num_bases))
        dwells = np.diff(seq_to_sig)

        dwell_feats = compute_dwell_features(dwells)
        signal_feats = compute_signal_features(signal, seq_to_sig)
        signal_feats.update(
            compute_kmer_residual_features(signal, seq_to_sig, sequence, {}, kmer_len=1)
        )

        custom = ["level_skew", "dwell", "level_kurtosis", "kmer_residual"]
        read = LeechRead(
            read_id="chan_order_custom",
            sequence=sequence,
            signal=signal,
            seq_to_sig_map=seq_to_sig,
            dwells=dwells,
            dwell_features=dwell_feats,
            signal_features=signal_feats,
            feature_channel_names=custom,
        )
        assert [name for name, _ in read.feature_channels] == custom
        by_name = dict(read.feature_channels)
        np.testing.assert_array_equal(by_name["level_skew"], signal_feats["level_skew"])
        np.testing.assert_array_equal(by_name["level_kurtosis"], signal_feats["level_kurtosis"])
        np.testing.assert_array_equal(by_name["dwell"], dwell_feats["dwell"])
        np.testing.assert_array_equal(by_name["kmer_residual"], signal_feats["kmer_residual"])

    def test_unknown_channel_name_is_refused_by_signal_config(self):
        """Unknown names are refused at prepare time (issue #358), not left
        to silently vanish in `merge_feature_channels`.
        """
        from leech.configs import SignalConfig

        with pytest.raises(ValueError, match="level_min"):
            SignalConfig(feature_channels=["dwell", "level_min"])

    def test_chunk_rows_follow_the_channel_order(self):
        """`get_chunk` must emit rows in `feature_channels` order, one per channel."""
        read = self._build_read()
        chunk = read.get_chunk(base_idx=20, signal_context=(40, 40), kmer_context=5)
        assert chunk is not None
        rows = chunk["features"]
        assert rows.shape == (len(self.EXPECTED), 11)
        for row_idx, (_name, array) in enumerate(read.feature_channels):
            np.testing.assert_array_equal(rows[row_idx], array[15:26])

    def test_row_order_matches_the_rust_pipeline(self):
        """The order chunks are cut in must be the order Rust pushes rows in.

        Compared by value against `_test_process_read`, not against a copied
        name list, so the two cannot drift apart with the test still passing.
        The Rust helper emits the nine dwell+level rows; the three k-mer
        residual rows are appended after them on both sides.
        """
        pytest.importorskip("leech_core")
        from leech._rust_accel import _rs_test_process_read
        from leech.features import compute_dwell_features, compute_signal_features

        num_bases, mean_dwell, stride, trim_offset = 40, 8, 5, 10
        rng = np.random.default_rng(11)
        total_positions = num_bases * mean_dwell
        moves = np.zeros(total_positions, dtype=np.uint8)
        moves[::mean_dwell] = 1
        num_samples = trim_offset + total_positions * stride
        raw_signal = rng.integers(400, 800, num_samples).astype(np.int16)

        rs_norm, rs_map, rs_dwells, rs_feats = _rs_test_process_read(
            raw_signal.tolist(),
            moves.tolist(),
            stride,
            trim_offset,
            num_samples,
            reverse_signal=False,
        )
        rs_norm = np.asarray(rs_norm)
        rs_map = np.asarray(rs_map)

        # Python feature dicts over the same normalized signal and map, so the
        # only thing under test is which row each feature lands in.
        read = LeechRead(
            read_id="rust_order",
            sequence="A" * (len(rs_map) - 1),
            signal=rs_norm,
            seq_to_sig_map=rs_map,
            dwells=np.asarray(rs_dwells),
            dwell_features=compute_dwell_features(np.asarray(rs_dwells)),
            signal_features=compute_signal_features(rs_norm, rs_map),
        )
        assert len(read.feature_channels) == rs_feats.shape[0]
        for row_idx, (name, array) in enumerate(read.feature_channels):
            np.testing.assert_allclose(
                array,
                rs_feats[row_idx],
                rtol=1e-5,
                atol=1e-6,
                err_msg=f"feature '{name}' is not Rust row {row_idx}",
            )


class TestAllFeatureChannelsToken:
    """``--feature-channels all`` (channel ablation): expands to every known
    channel, so a corpus prepared once with everything can have `model train
    --feature-channels` select a subset per run without re-preparing.
    """

    def test_all_feature_channels_is_default_plus_opt_in(self):
        from leech.constants import ALL_FEATURE_CHANNELS, DEFAULT_FEATURE_CHANNELS

        assert ALL_FEATURE_CHANNELS == [
            *DEFAULT_FEATURE_CHANNELS,
            "level_skew",
            "level_kurtosis",
            "dwell_rel",
        ]

    @staticmethod
    def _fake_zero_chunks(**kwargs):
        return [], {
            "total_reads": 5,
            "reads_with_motif": 0,
            "reads_without_motif": 5,
            "total_chunks": 0,
            "failed_reads": 0,
            "failed_batches": 0,
        }

    def test_all_token_expands_and_is_recorded_expanded(self, tmp_path, monkeypatch):
        """The literal word "all" must never reach ``prepare_config.json`` --
        only the expanded list it stands for (issue #358 follow-up).
        """
        import json

        from leech.commands.prepare import handle_prepare
        from leech.constants import ALL_FEATURE_CHANNELS

        monkeypatch.setattr(
            "leech.preparation.prepare_training_data_parallel", self._fake_zero_chunks
        )
        output_dir = tmp_path / "out"
        with pytest.raises(RuntimeError, match="0 chunks"):
            handle_prepare(
                pod5=tmp_path / "fake.pod5",
                bam=tmp_path / "fake.bam",
                output_dir=output_dir,
                motif="CCAGGC",
                motif_reference="bam",
                refine_signal_map=False,
                workers=2,
                feature_channels=["all"],
            )
        written = json.loads((output_dir / "prepare_config.json").read_text())
        assert written["feature_channels"] == list(ALL_FEATURE_CHANNELS)
        assert "all" not in written["feature_channels"]

    def test_all_token_is_case_insensitive(self, tmp_path, monkeypatch):
        import json

        from leech.commands.prepare import handle_prepare
        from leech.constants import ALL_FEATURE_CHANNELS

        monkeypatch.setattr(
            "leech.preparation.prepare_training_data_parallel", self._fake_zero_chunks
        )
        output_dir = tmp_path / "out"
        with pytest.raises(RuntimeError, match="0 chunks"):
            handle_prepare(
                pod5=tmp_path / "fake.pod5",
                bam=tmp_path / "fake.bam",
                output_dir=output_dir,
                motif="CCAGGC",
                motif_reference="bam",
                refine_signal_map=False,
                workers=2,
                feature_channels=["ALL"],
            )
        written = json.loads((output_dir / "prepare_config.json").read_text())
        assert written["feature_channels"] == list(ALL_FEATURE_CHANNELS)

    def test_all_alongside_another_name_is_not_special_and_is_refused(self, tmp_path, monkeypatch):
        """ "all" is only special as the SOLE token -- alongside a real name it
        falls through unchanged and is refused like any other unknown name,
        rather than silently swallowing the real name.
        """
        from leech.commands.prepare import handle_prepare

        monkeypatch.setattr(
            "leech.preparation.prepare_training_data_parallel", self._fake_zero_chunks
        )
        with pytest.raises(ValueError, match="all"):
            handle_prepare(
                pod5=tmp_path / "fake.pod5",
                bam=tmp_path / "fake.bam",
                output_dir=tmp_path / "out",
                motif="CCAGGC",
                motif_reference="bam",
                refine_signal_map=False,
                workers=2,
                feature_channels=["all", "dwell"],
            )


class TestResolveCorpusFeatureSelection:
    """``leech.constants.resolve_corpus_feature_selection`` -- the shared
    rule behind every place that builds a ``LeechDataset`` from a corpus to
    score/benchmark an ALREADY-DECIDED channel list against it (``leech eval
    test``, ``leech model calibrate``, ``leech model benchmark``), not just
    ``model train``'s own corpus. Channel ablation (issue #358 follow-up):
    a checkpoint's declared list can be a strict subset of what a given
    corpus actually carries -- every arm of an ablation sweep is typically
    scored against the SAME all-channel corpus.
    """

    @staticmethod
    def _write_corpus(tmp_path, channel_names, dirname="corpus", n=4, feat_width=5):
        """A minimal npz corpus (only the ``features`` row count matters
        here) plus a matching ``prepare_config.json`` sidecar."""
        import json

        from leech.chunking import save_chunks

        corpus_dir = tmp_path / dirname
        corpus_dir.mkdir()
        chunks = []
        for i in range(n):
            chunks.append(
                {
                    "signal": np.zeros(10, dtype=np.float32),
                    "dwell": np.zeros(feat_width, dtype=np.float32),
                    "features": np.zeros((len(channel_names), feat_width), dtype=np.float32),
                    "sequence": "A" * feat_width,
                    "label": f"c{i % 2}",
                    "label_int": i % 2,
                    "read_id": f"read_{i:05d}",
                    "base_idx": 2,
                    "feature_start": -2,
                    "feature_end": 2,
                }
            )
        path = corpus_dir / "train.npz"
        save_chunks(chunks, path)
        (corpus_dir / "prepare_config.json").write_text(
            json.dumps({"feature_channels": channel_names})
        )
        return path

    def test_none_wanted_is_identity_without_touching_the_corpus(self, tmp_path):
        from leech.constants import resolve_corpus_feature_selection

        # A path that does not even exist -- proves the corpus is never opened.
        assert resolve_corpus_feature_selection(None, tmp_path / "missing.npz") is None

    def test_matching_wanted_is_identity(self, tmp_path):
        """Every pre-existing checkpoint/corpus pair (which never disagree)
        must take the identity path -- byte-identical, no new code engaged.
        """
        from leech.constants import resolve_corpus_feature_selection

        channels = ["dwell", "dwell_log", "level_mean"]
        corpus = self._write_corpus(tmp_path, channels)
        assert resolve_corpus_feature_selection(list(channels), corpus) is None

    def test_subset_wanted_is_returned_for_selection(self, tmp_path):
        from leech.constants import resolve_corpus_feature_selection

        channels = ["dwell", "dwell_log", "level_mean", "level_skew"]
        corpus = self._write_corpus(tmp_path, channels)
        subset = ["level_mean", "dwell"]
        assert resolve_corpus_feature_selection(subset, corpus) == subset

    def test_old_checkpoint_default_selects_from_a_wider_all_channel_corpus(self, tmp_path):
        """An OLD checkpoint (no recorded key, so the historical twelve)
        must select cleanly out of a corpus prepared with
        ``--feature-channels all`` -- it carries more rows than the old
        checkpoint's model has input channels for.
        """
        from leech.constants import (
            ALL_FEATURE_CHANNELS,
            DEFAULT_FEATURE_CHANNELS,
            resolve_corpus_feature_selection,
        )

        corpus = self._write_corpus(tmp_path, list(ALL_FEATURE_CHANNELS))
        result = resolve_corpus_feature_selection(list(DEFAULT_FEATURE_CHANNELS), corpus)
        assert result == list(DEFAULT_FEATURE_CHANNELS)

    def test_absent_sidecar_falls_back_to_the_historical_default(self, tmp_path):
        """A corpus with no ``prepare_config.json`` at all (older than issue
        #358) is treated as the historical twelve -- matching a checkpoint
        that also defaults there is identity, not a spurious selection."""
        import numpy as np

        from leech.chunking import save_chunks
        from leech.constants import DEFAULT_FEATURE_CHANNELS, resolve_corpus_feature_selection

        corpus_dir = tmp_path / "old_corpus"
        corpus_dir.mkdir()
        chunks = [
            {
                "signal": np.zeros(10, dtype=np.float32),
                "dwell": np.zeros(5, dtype=np.float32),
                "features": np.zeros((len(DEFAULT_FEATURE_CHANNELS), 5), dtype=np.float32),
                "sequence": "AAAAA",
                "label": "c0",
                "label_int": 0,
                "read_id": "read_00000",
                "base_idx": 2,
                "feature_start": -2,
                "feature_end": 2,
            }
        ]
        path = corpus_dir / "train.npz"
        save_chunks(chunks, path)
        # No prepare_config.json written at all.
        assert resolve_corpus_feature_selection(list(DEFAULT_FEATURE_CHANNELS), path) is None


class TestFeatureChannelsMergeRefusal:
    """`data merge` refuses corpora whose `feature_channels` lists differ
    (issue #358) -- unlike the softer, warn-only `critical_keys` check
    `_propagate_prepare_config` already does for fields like `mask_seq_side`
    (see `tests/test_mask_seq_side.py`), a `feature_channels` mismatch
    changes the *shape and identity* of every feature row, so it raises
    rather than silently keeping "the first input's" list.
    """

    @staticmethod
    def _write_sidecar(directory, feature_channels) -> None:
        import json

        directory.mkdir(parents=True, exist_ok=True)
        payload = {} if feature_channels is None else {"feature_channels": feature_channels}
        (directory / "prepare_config.json").write_text(json.dumps(payload))

    def test_mismatched_lists_raise(self, tmp_path):
        from leech.commands.merge_split import _propagate_prepare_config

        dir_a, dir_b = tmp_path / "a", tmp_path / "b"
        self._write_sidecar(dir_a, ["dwell", "level_mean"])
        self._write_sidecar(dir_b, ["dwell", "level_skew"])

        with pytest.raises(ValueError, match="feature_channels"):
            _propagate_prepare_config([dir_a / "train.npz", dir_b / "train.npz"], tmp_path / "out")

    def test_matching_lists_do_not_raise(self, tmp_path):
        from leech.commands.merge_split import _propagate_prepare_config

        dir_a, dir_b = tmp_path / "a", tmp_path / "b"
        self._write_sidecar(dir_a, ["dwell", "level_mean"])
        self._write_sidecar(dir_b, ["dwell", "level_mean"])

        out_dir = tmp_path / "out"
        _propagate_prepare_config([dir_a / "train.npz", dir_b / "train.npz"], out_dir)

        import json

        written = json.loads((out_dir / "prepare_config.json").read_text())
        assert written["feature_channels"] == ["dwell", "level_mean"]

    def test_missing_key_falls_back_to_the_historical_default(self, tmp_path):
        """A sidecar predating issue #358 (no `feature_channels` key at all)
        must compare equal to one that explicitly used the default list --
        not spuriously conflict.
        """
        from leech.commands.merge_split import _propagate_prepare_config
        from leech.constants import DEFAULT_FEATURE_CHANNELS

        dir_a, dir_b = tmp_path / "a", tmp_path / "b"
        self._write_sidecar(dir_a, None)  # old sidecar, no key at all
        self._write_sidecar(dir_b, list(DEFAULT_FEATURE_CHANNELS))

        # Must not raise.
        _propagate_prepare_config([dir_a / "train.npz", dir_b / "train.npz"], tmp_path / "out")


class _FakeAlignment:
    """Duck-typed stand-in exposing exactly what `ReadInfo.__init__` reads.

    A `pysam.AlignedSegment` is a cdef class, so its methods cannot be patched;
    counting calls needs an object of our own.
    """

    def __init__(self, ref_seq="ACGTACGTAC"):
        self.query_name = "read_1"
        self.query_sequence = "ACGTACGTAC"
        self.mapping_quality = 60
        self.reference_name = "chr1"
        self.reference_start = 0
        self.reference_end = 10
        self.is_reverse = False
        self.cigartuples = [(0, 10)]
        self._ref_seq = ref_seq
        self.ref_seq_calls = 0

    def get_reference_sequence(self):
        self.ref_seq_calls += 1
        return self._ref_seq

    def has_tag(self, tag):
        return tag in ("mv", "ns")

    def get_tag(self, tag):
        if tag == "mv":
            return [5] + [1] * 10
        if tag == "ns":
            return 50
        raise KeyError(tag)


class TestReadInfoReferenceSequence:
    """Audit S7: the reference sequence is rebuilt lazily, not per construction."""

    BAM = Path(__file__).parent / "fixtures" / "trna_mappings.bam"

    def test_constructor_does_not_reconstruct_it(self):
        from leech.io.bam_reader import ReadInfo

        aln = _FakeAlignment()
        info = ReadInfo(aln)
        assert aln.ref_seq_calls == 0

        assert info.reference_sequence == "ACGTACGTAC"
        assert aln.ref_seq_calls == 1

        # Cached, and the alignment is released once it has been used.
        assert info.reference_sequence == "ACGTACGTAC"
        assert aln.ref_seq_calls == 1
        assert info._aln is None

    def test_failure_to_reconstruct_still_yields_none(self):
        from leech.io.bam_reader import ReadInfo

        class Broken(_FakeAlignment):
            def get_reference_sequence(self):
                self.ref_seq_calls += 1
                raise ValueError("MD tag not present")

        aln = Broken()
        info = ReadInfo(aln)
        assert info.reference_sequence is None
        assert info.reference_sequence is None
        assert aln.ref_seq_calls == 1  # not retried per access

    def test_matches_eager_reconstruction_on_a_real_bam(self):
        from leech.io.bam_reader import ReadInfo, iter_bam_alignments

        alns = list(iter_bam_alignments(self.BAM, min_mapq=0))
        assert alns, "fixture BAM has no usable alignments"
        for aln in alns:
            assert ReadInfo(aln).reference_sequence == aln.get_reference_sequence()

    def test_survives_pickling_without_being_touched_first(self):
        """The trap: ReadInfo is pickled to `mp.Pool` prepare/inference workers.

        A `pysam.AlignedSegment` cannot be pickled, and a worker that got None
        instead would silently cut chunks from the basecall under
        `anchor="reference"` rather than raise.
        """
        import pickle

        from leech.io.bam_reader import ReadInfo, iter_bam_alignments

        alns = list(iter_bam_alignments(self.BAM, min_mapq=0))
        infos = [ReadInfo(aln) for aln in alns]  # deliberately not accessed
        restored = pickle.loads(pickle.dumps(infos, protocol=pickle.HIGHEST_PROTOCOL))

        assert [r.reference_sequence for r in restored] == [
            aln.get_reference_sequence() for aln in alns
        ]
        assert all(r.sequence == aln.query_sequence for r, aln in zip(restored, alns, strict=True))

    def test_collect_read_infos_holds_no_alignments(self):
        """The unbounded collector must stay a lightweight container."""
        from legacy_bam_helpers import collect_read_infos

        infos = collect_read_infos(self.BAM, min_mapq=0)
        assert infos
        assert all(info._aln is None for info in infos)
        assert all(info.reference_sequence for info in infos)


class _FakeAlignmentWithCl(_FakeAlignment):
    """``_FakeAlignment`` plus a controllable CL/cl tag.

    ``get_tag("CL")``/``get_tag("cl")`` raise ``KeyError`` (matching real
    pysam behavior for an absent tag) unless configured otherwise.
    """

    def __init__(self, *, cl_tag_name=None, cl_value=None, as_array=False, both=False):
        super().__init__()
        self._cl_tag_name = cl_tag_name
        self._cl_value = cl_value
        self._as_array = as_array
        self._both = both

    def get_tag(self, tag):
        if self._both and tag == "CL":
            return 5
        if self._both and tag == "cl":
            return 250
        if self._cl_tag_name is not None and tag == self._cl_tag_name:
            return [self._cl_value] if self._as_array else self._cl_value
        return super().get_tag(tag)


class TestReadInfoChargingTag:
    """Issue #254: accept lowercase ``cl``, not only uppercase ``CL``.

    The aa-tRNA-seq pipeline renamed the classifier's charging-level output
    tag to lowercase ``cl`` so it would not collide with dorado's
    modified-base ``MM``/``ML`` tags. Before this fix, ``ReadInfo`` only ever
    looked for uppercase ``CL``, so every chunk from a reprocessed BAM got
    ``cl_value = None`` (-> the ``-1`` sentinel), silently killing the
    gradient on ``--cl-regression`` heads.
    """

    def test_lowercase_cl_scalar_tag(self):
        from leech.io.bam_reader import ReadInfo

        aln = _FakeAlignmentWithCl(cl_tag_name="cl", cl_value=73)
        assert ReadInfo(aln).cl_value == 73

    def test_uppercase_cl_scalar_tag_still_works(self):
        from leech.io.bam_reader import ReadInfo

        aln = _FakeAlignmentWithCl(cl_tag_name="CL", cl_value=200)
        assert ReadInfo(aln).cl_value == 200

    def test_lowercase_cl_one_element_b_array(self):
        from leech.io.bam_reader import ReadInfo

        aln = _FakeAlignmentWithCl(cl_tag_name="cl", cl_value=42, as_array=True)
        assert ReadInfo(aln).cl_value == 42

    def test_uppercase_one_element_b_array(self):
        from leech.io.bam_reader import ReadInfo

        aln = _FakeAlignmentWithCl(cl_tag_name="CL", cl_value=17, as_array=True)
        assert ReadInfo(aln).cl_value == 17

    def test_uppercase_preferred_when_both_present(self):
        from leech.io.bam_reader import ReadInfo

        assert ReadInfo(_FakeAlignmentWithCl(both=True)).cl_value == 5

    def test_neither_tag_present_yields_none(self):
        from leech.io.bam_reader import ReadInfo

        assert ReadInfo(_FakeAlignment()).cl_value is None


class TestClTagMissingWarning:
    """Issue #254: warn once per BAM when no read carries CL or cl.

    ``iter_bam_alignments`` is monkeypatched out entirely so these exercise
    ``iter_read_info_batches``'s own bookkeeping, independent of real BAM
    I/O (already covered by ``TestReadInfoReferenceSequence``).
    """

    def test_no_warning_once_a_read_has_a_cl_value(self, monkeypatch, caplog):
        from leech.io import bam_reader

        alns = [_FakeAlignment() for _ in range(5)]
        alns[-1] = _FakeAlignmentWithCl(cl_tag_name="cl", cl_value=10)
        monkeypatch.setattr(bam_reader, "iter_bam_alignments", lambda *a, **k: iter(alns))

        with caplog.at_level("WARNING", logger="leech.io.bam_reader"):
            batches = list(bam_reader.iter_read_info_batches(Path("unused.bam"), batch_size=10))

        infos = [info for batch in batches for info in batch]
        assert len(infos) == 5
        assert infos[-1].cl_value == 10
        assert not any("cl' tag" in r.message.lower() for r in caplog.records)

    def test_warns_once_when_no_read_has_a_cl_value(self, monkeypatch, caplog):
        from leech.io import bam_reader

        alns = [_FakeAlignment() for _ in range(5)]
        monkeypatch.setattr(bam_reader, "iter_bam_alignments", lambda *a, **k: iter(alns))

        with caplog.at_level("WARNING", logger="leech.io.bam_reader"):
            batches = list(bam_reader.iter_read_info_batches(Path("unused.bam"), batch_size=10))

        infos = [info for batch in batches for info in batch]
        assert len(infos) == 5
        assert all(info.cl_value is None for info in infos)
        cl_warnings = [r for r in caplog.records if "cl' tag" in r.message.lower()]
        assert len(cl_warnings) == 1

    def test_warning_trips_at_the_threshold_and_does_not_repeat(self, monkeypatch, caplog):
        """A mid-stream trip must not re-warn on every read after it."""
        from leech.io import bam_reader

        monkeypatch.setattr(bam_reader, "CL_TAG_CHECK_READS", 3)
        alns = [_FakeAlignment() for _ in range(10)]
        monkeypatch.setattr(bam_reader, "iter_bam_alignments", lambda *a, **k: iter(alns))

        with caplog.at_level("WARNING", logger="leech.io.bam_reader"):
            batches = list(bam_reader.iter_read_info_batches(Path("unused.bam"), batch_size=4))

        infos = [info for batch in batches for info in batch]
        assert len(infos) == 10
        cl_warnings = [r for r in caplog.records if "cl' tag" in r.message.lower()]
        assert len(cl_warnings) == 1
        assert "first 3 reads" in cl_warnings[0].message


class TestHandlePrepareZeroChunks:
    """Issue #265: ``handle_prepare`` must fail the run (non-zero exit) when
    zero chunks were extracted, instead of warning and returning a
    ``{"n_chunks": 0, ...}`` result with exit code 0. The per-batch dispatch
    (``prepare_training_data_parallel``) is stubbed out so this is a test of
    ``handle_prepare``'s own zero-chunk handling, not the dispatcher's --
    that one is covered in ``test_prepare_dispatch.py``.
    """

    @staticmethod
    def _fake_zero_chunks(**kwargs):
        return [], {
            "total_reads": 5,
            "reads_with_motif": 0,
            "reads_without_motif": 5,
            "total_chunks": 0,
            "failed_reads": 0,
            "failed_batches": 0,
        }

    def test_zero_chunks_raises_instead_of_returning(self, tmp_path, monkeypatch):
        from leech.commands.prepare import handle_prepare

        monkeypatch.setattr(
            "leech.preparation.prepare_training_data_parallel", self._fake_zero_chunks
        )

        with pytest.raises(RuntimeError, match="0 chunks"):
            handle_prepare(
                pod5=tmp_path / "fake.pod5",
                bam=tmp_path / "fake.bam",
                output_dir=tmp_path / "out",
                motif="CCAGGC",
                motif_reference="bam",
                refine_signal_map=False,
                workers=2,
            )


class TestSignalContextBasesValidation:
    """``--signal-context-bases`` (issue #278): mutual exclusivity with
    ``--signal-context``, and rejecting a negative ``L``/``R`` before any
    read is touched.

    A negative value indexes past either end of a read's base-to-signal
    map -- an ``IndexError`` in the Python backend, but a hard **panic** in
    the Rust one (``resolve_signal_context_bases``, training.rs), which per
    issue #265's zero-tolerance policy aborts the whole in-flight batch and
    discards every chunk ``ChunkSpool`` already spooled to disk. Both checks
    must fire immediately, before ``handle_prepare`` does anything with
    ``pod5``/``bam`` -- hence the fake, nonexistent paths below.
    """

    def test_mutually_exclusive_with_signal_context(self, tmp_path):
        from leech.commands.prepare import handle_prepare

        with pytest.raises(ValueError, match="mutually exclusive"):
            handle_prepare(
                pod5=tmp_path / "fake.pod5",
                bam=tmp_path / "fake.bam",
                output_dir=tmp_path / "out",
                motif="CCAGGC",
                signal_context=(200, 200),
                signal_context_bases=(8, 24),
            )

    @pytest.mark.parametrize("signal_context_bases", [(-1, 24), (8, -1), (-5, -5)])
    def test_negative_bases_raises(self, tmp_path, signal_context_bases):
        from leech.commands.prepare import handle_prepare

        with pytest.raises(ValueError, match=">= 0"):
            handle_prepare(
                pod5=tmp_path / "fake.pod5",
                bam=tmp_path / "fake.bam",
                output_dir=tmp_path / "out",
                motif="CCAGGC",
                signal_context_bases=signal_context_bases,
            )

    def test_cli_rejects_mutually_exclusive_options(self, tmp_path):
        """The click.UsageError fires at CLI-layer validation time (mirroring
        ``handle_prepare``'s own check), before ``prepare()``'s body does
        anything with the POD5/BAM contents -- but ``--pod5``/``--bam`` are
        ``click.Path(exists=True)``, so the files must exist on disk (empty
        placeholders suffice) or click's own path-existence check fires
        first and this test would be checking that instead. A negative-value
        equivalent of this test is not practical: click's own option parser
        treats a leading ``-1`` as an unrecognized flag before ``prepare()``
        ever runs, independent of this feature -- covered instead by
        ``test_negative_bases_raises`` above, which exercises the same
        validation logic directly."""
        from click.testing import CliRunner

        from leech.cli import cli

        fake_pod5 = tmp_path / "fake.pod5"
        fake_bam = tmp_path / "fake.bam"
        fake_pod5.touch()
        fake_bam.touch()
        result = CliRunner().invoke(
            cli,
            [
                "data",
                "prepare",
                "--pod5",
                str(fake_pod5),
                "--bam",
                str(fake_bam),
                "--output-dir",
                str(tmp_path / "out"),
                "--motif",
                "CCAGGC",
                "--signal-context",
                "200",
                "200",
                "--signal-context-bases",
                "8",
                "24",
            ],
        )
        assert result.exit_code != 0
        assert "mutually exclusive" in str(result.output)


class TestHandlePrepareClCoverage:
    """Issue #254: `data prepare` reports what fraction of chunks got a CL
    value, so a corpus prepared from a BAM whose tag was renamed or dropped
    is caught here rather than downstream as a headless ``--cl-regression``
    head.
    """

    @staticmethod
    def _fake_dispatch(chunks):
        def _fake(**kwargs):
            kwargs["chunk_sink"](chunks)
            return [], {"total_reads": len(chunks), "total_chunks": len(chunks)}

        return _fake

    def test_cl_fraction_reported_in_result_and_summary(
        self, tmp_path, monkeypatch, sample_chunks, caplog
    ):
        from leech.commands.prepare import handle_prepare

        assert len(sample_chunks) >= 4, "fixture must produce enough chunks to split"
        n = len(sample_chunks)
        half = n // 2
        chunks = [dict(c) for c in sample_chunks]
        for i, chunk in enumerate(chunks):
            chunk["cl_value"] = 100 + i if i < half else None

        monkeypatch.setattr(
            "leech.preparation.prepare_training_data_parallel", self._fake_dispatch(chunks)
        )

        with caplog.at_level("INFO", logger="leech.commands.prepare"):
            result = handle_prepare(
                pod5=tmp_path / "fake.pod5",
                bam=tmp_path / "fake.bam",
                output_dir=tmp_path / "out",
                motif="CCAGGC",
                motif_reference="bam",
                refine_signal_map=False,
                workers=2,
                no_split=True,
            )

        expected_fraction = half / n
        assert result["cl_fraction"] == pytest.approx(expected_fraction)
        assert any(
            "charging-level" in r.message.lower() and f"{half}/{n}" in r.message
            for r in caplog.records
        )

    def test_cl_fraction_is_zero_when_no_chunk_has_a_value(
        self, tmp_path, monkeypatch, sample_chunks
    ):
        from leech.commands.prepare import handle_prepare

        chunks = [dict(c) for c in sample_chunks]
        for chunk in chunks:
            chunk.pop("cl_value", None)

        monkeypatch.setattr(
            "leech.preparation.prepare_training_data_parallel", self._fake_dispatch(chunks)
        )

        result = handle_prepare(
            pod5=tmp_path / "fake.pod5",
            bam=tmp_path / "fake.bam",
            output_dir=tmp_path / "out",
            motif="CCAGGC",
            motif_reference="bam",
            refine_signal_map=False,
            workers=2,
            no_split=True,
        )

        assert result["cl_fraction"] == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
