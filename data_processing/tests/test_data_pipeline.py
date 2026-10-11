"""Prove native scan preservation, correct pairing, split integrity, and view coverage."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from data_processing import PointCloudDataset
from data_processing.prepare import Source, _lzf_decode, prepare_dataset, read_pcd
from data_processing.splits import canonical_id


def write_pcd(path, points):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (f"FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
              f"WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA binary\n")
    path.write_bytes(header.encode() + np.asarray(points, dtype="<f4").tobytes())


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.ids = {s: [f"02958343/{s}{i}" for i in range(n)]
                    for s, n in (("train", 2), ("val", 1), ("test", 1))}
        self.sources, self.originals, self.scans = {}, {}, {}
        # Deliberately offset the fixture coordinates so any hidden normalization fails.
        # The partials are different measured coordinates, NOT target subsets.
        for split_index, (split, ids) in enumerate(self.ids.items()):
            complete_dir, partial_dir = self.root / split / "complete", self.root / split / "partial"
            self.sources[split] = Source(complete_dir, partial_dir)
            for object_index, object_id in enumerate(ids):
                model = object_id.split("/")[1]
                target = np.arange(16384 * 3, dtype=np.float32).reshape(-1, 3) / 8192
                target += np.array([5 + split_index, -3 - object_index, 9], dtype=np.float32)
                self.originals[object_id] = target
                write_pcd(complete_dir / "02958343" / f"{model}.pcd", target)
                for view in range(8 if split == "train" else 1):
                    n = 5 + view + object_index
                    scan = np.arange(n * 3, dtype=np.float32).reshape(-1, 3) / 997
                    scan += np.array([1 + view, 4 + split_index, -7 - object_index], dtype=np.float32)
                    self.scans[object_id, view] = scan
                    write_pcd(partial_dir / "02958343" / model / f"{view:02d}.pcd", scan)

    def prepare(self, name="prepared"):
        return prepare_dataset(self.sources, self.ids, self.root / name, require_official_counts=False)

    def dataset(self):
        self.prepare()
        return PointCloudDataset(self.root / "prepared", verify=True)

    def test_exact_source_scans_and_full_targets_in_all_splits(self):
        dataset = self.dataset()
        self.assertIsInstance(dataset.partial["train"], np.memmap)
        for split, pairs in dataset.pairs.items():
            for pair in pairs:
                ex = dataset.example(split, pair["object_id"], view=pair["view"])
                np.testing.assert_array_equal(ex.observation, self.scans[ex.object_id, ex.view])
                np.testing.assert_array_equal(ex.target, self.originals[ex.object_id])
                self.assertEqual(ex.target.shape, (16384, 3))
                self.assertFalse(ex.observation.flags.writeable)
                self.assertFalse(ex.target.flags.writeable)
                self.assertEqual(ex.metadata["point_selection"], "none")
                self.assertEqual(ex.metadata["coordinates"], "as_released")
        self.assertEqual(dataset.manifest["pair_counts"], {"train": 16, "val": 1, "test": 1})

    def test_variable_length_batch_preserves_boundaries_and_targets(self):
        dataset = self.dataset()
        pairs = [(dataset.train_ids[1], 7), (dataset.train_ids[0], 0), (dataset.train_ids[0], 3)]
        batch = dataset.batch("train", pairs)
        self.assertEqual(batch.observations.shape[0], 1)
        self.assertEqual(batch.observations.shape[1], batch.observation_lengths.sum())
        self.assertEqual(batch.targets.shape, (3, 16384, 3))
        chunks = np.split(batch.observations[0], np.cumsum(batch.observation_lengths)[:-1])
        for i, pair in enumerate(pairs):
            np.testing.assert_array_equal(chunks[i], self.scans[pair])
            np.testing.assert_array_equal(batch.targets[i], self.originals[pair[0]])

    def test_epoch_contains_each_supplied_view_once_and_resume_matches(self):
        dataset = self.dataset()
        batches = list(dataset.iter_epoch(2, batch_size=3))
        pairs = [pair for b in batches for pair in zip(b.object_ids, b.views)]
        self.assertCountEqual(pairs, self.scans.keys() & {(x, v) for x in dataset.train_ids for v in range(8)})
        self.assertEqual(len(set(pairs)), 16)
        self.assertEqual(len(batches[-1].object_ids), 1)
        resumed = list(dataset.iter_epoch(2, batch_size=3, start_batch=1))
        for a, b in zip(batches[1:], resumed):
            np.testing.assert_array_equal(a.observations, b.observations)
            self.assertEqual(a.metadata, b.metadata)
        # Shuffling examples may change order, but source scans never change.
        for epoch in (0, 1):
            for batch in dataset.iter_epoch(epoch, batch_size=5):
                chunks = np.split(batch.observations[0], np.cumsum(batch.observation_lengths)[:-1])
                for scan, pair in zip(chunks, zip(batch.object_ids, batch.views)):
                    np.testing.assert_array_equal(scan, self.scans[pair])

    def test_eval_uses_published_view_and_is_unchanged_by_training(self):
        dataset = self.dataset()
        before = dataset.example("val", dataset.val_ids[0]).observation.copy()
        list(dataset.iter_epoch(0))
        after = next(dataset.iter_split("val", batch_size=1))
        np.testing.assert_array_equal(after.observations[0], before)
        self.assertEqual(after.views, (0,))
        with self.assertRaises(KeyError):
            dataset.example("val", dataset.val_ids[0], view=1)
        with self.assertRaises(TypeError):
            dataset.example("train", dataset.train_ids[0], n_observed=2048)

    def test_complete_only_or_missing_view_is_rejected(self):
        path = self.sources["train"].partial_dir / "02958343" / "train0" / "07.pcd"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing.*partial views"):
            self.prepare()
        self.assertFalse((self.root / "prepared").exists())

    def test_split_leakage_unexpected_ids_and_bad_coordinates_fail(self):
        leaked = dict(self.ids, test=[self.ids["train"][0]])
        with self.assertRaisesRegex(ValueError, "leakage"):
            prepare_dataset(self.sources, leaked, self.root / "leaked", require_official_counts=False)
        extra = self.sources["test"].complete_dir / "02958343" / "extra.pcd"
        write_pcd(extra, self.originals[self.ids["test"][0]])
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.prepare()
        extra.unlink()
        bad = self.scans[self.ids["val"][0], 0].copy()
        bad[0, 0] = np.nan
        write_pcd(self.sources["val"].partial_dir / "02958343" / "val0" / "00.pcd", bad)
        with self.assertRaisesRegex(ValueError, "invalid partial"):
            self.prepare()
        self.assertFalse((self.root / "prepared").exists())

    def test_old_protocol_corrupted_scan_and_target_subsampling_are_rejected(self):
        self.prepare()
        path = self.root / "prepared" / "val_partial.npy"
        scan = np.load(path)
        scan[0, 0] += 1
        np.save(path, scan)
        with self.assertRaisesRegex(ValueError, "checksum"):
            PointCloudDataset(self.root / "prepared", verify=True)
        manifest_path = self.root / "prepared" / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["schema_version"] = 1
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "not the released"):
            PointCloudDataset(self.root / "prepared")
        with self.assertRaisesRegex(ValueError, "16,384"):
            prepare_dataset(self.sources, self.ids, self.root / "short", n_gt_points=4096,
                            require_official_counts=False)
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_pcd_encodings_and_extra_fields(self):
        xyz = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        values = np.column_stack((xyz[:, 2], [12, 13], xyz[:, 0], xyz[:, 1])).astype("<f4")
        header = b"FIELDS z intensity x y\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA "
        for mode in ("ascii", "binary", "binary_compressed"):
            path = self.root / f"{mode}.pcd"
            if mode == "ascii":
                payload = "\n".join(" ".join(map(str, row)) for row in values).encode()
            elif mode == "binary":
                payload = values.tobytes()
            else:
                plain = values.T.copy().tobytes()
                packed = b"".join(bytes([len(plain[i:i + 32]) - 1]) + plain[i:i + 32]
                                  for i in range(0, len(plain), 32))
                payload = struct.pack("<II", len(packed), len(plain)) + packed
            path.write_bytes(header + mode.encode() + b"\n" + payload)
            np.testing.assert_array_equal(read_pcd(path), xyz)
        self.assertEqual(canonical_id(b"02958343_model"), "02958343/model")

    def test_lzf_overlapping_references_and_truncation(self):
        self.assertEqual(_lzf_decode(b"\x02abc\x80\x02", 9), b"abcabcabc")
        self.assertEqual(_lzf_decode(b"\x00a\xe0\x00\x00", 10), b"a" * 10)
        with self.assertRaisesRegex(ValueError, "invalid LZF reference"):
            _lzf_decode(b"\x80\x00", 6)
        with self.assertRaisesRegex(ValueError, "truncated"):
            _lzf_decode(b"\x02ab", 3)


if __name__ == "__main__":
    unittest.main()
