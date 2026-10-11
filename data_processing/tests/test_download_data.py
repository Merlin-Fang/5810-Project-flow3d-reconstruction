"""Acquisition checks ensure real partials are included and stale data is rejected."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from data_processing import download_data as setup


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def archive(self, *, include_partials=True):
        path = self.root / "ShapeNetCompletion.zip"
        with zipfile.ZipFile(path, "w") as release:
            for split in ("train", "val", "test"):
                release.writestr(f"ShapeNetCompletion/{split}/complete/02958343/{split}.pcd", b"complete car")
                release.writestr(f"ShapeNetCompletion/{split}/complete/02691156/plane.pcd", b"airplane")
                if include_partials:
                    for view in range(8 if split == "train" else 1):
                        release.writestr(f"ShapeNetCompletion/{split}/partial/02958343/{split}/{view:02d}.pcd",
                                         f"native partial {split} {view}".encode())
        return path

    def test_extracts_all_partial_and_complete_pairs_and_repairs_bad_cached_files(self):
        archive = self.archive()
        raw = self.root / "raw"
        with patch.object(setup, "CAR_COUNTS", {"train": 1, "val": 1, "test": 1}):
            counts = setup.extract_car_clouds(archive, raw)
            self.assertEqual(counts["train"], {"complete": 1, "partial": 8})
            self.assertEqual(len(list(raw.rglob("*.pcd"))), 13)
            partial = raw / "train" / "partial" / "02958343" / "train" / "07.pcd"
            self.assertEqual(partial.read_bytes(), b"native partial train 7")
            # Same byte length, wrong CRC: do not silently reuse a stale cached file.
            partial.write_bytes(b"x" * partial.stat().st_size)
            setup.extract_car_clouds(archive, raw)
            self.assertEqual(partial.read_bytes(), b"native partial train 7")
        self.assertFalse((raw / "train" / "complete" / "02691156").exists())

    def test_complete_only_archive_is_rejected_before_writing(self):
        with patch.object(setup, "CAR_COUNTS", {"train": 1, "val": 1, "test": 1}):
            with self.assertRaisesRegex(ValueError, "full released car pairs"):
                setup.extract_car_clouds(self.archive(include_partials=False), self.root / "raw")
        self.assertFalse((self.root / "raw").exists())

    def test_unsafe_archive_names_symlinks_and_duplicate_destinations_are_rejected(self):
        for name in ("../test/partial/02958343/model/00.pcd", "/test/partial/02958343/model/00.pcd",
                     "test\\partial\\02958343\\model\\00.pcd"):
            with self.assertRaisesRegex(ValueError, "unsafe"):
                setup.car_member(name)
        bad = self.root / "bad.zip"
        with zipfile.ZipFile(bad, "w") as release:
            member = zipfile.ZipInfo("test/partial/02958343/model/00.pcd")
            member.external_attr = 0o120777 << 16
            release.writestr(member, b"/tmp/target")
        with self.assertRaisesRegex(ValueError, "symlink"):
            setup.extract_car_clouds(bad, self.root / "raw")
        duplicate = self.root / "duplicate.zip"
        with zipfile.ZipFile(duplicate, "w") as release:
            release.writestr("A/test/complete/02958343/model.pcd", b"a")
            release.writestr("B/test/complete/02958343/model.pcd", b"b")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            setup.extract_car_clouds(duplicate, self.root / "raw")

    def test_dry_run_never_writes_or_fetches_data(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), patch.object(setup.urllib.request, "urlopen", side_effect=AssertionError("network")):
            result = setup.main(["--data-root", str(self.root / "absent"), "--dry-run"])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(output.getvalue())["new_data_downloads"], [])
        self.assertFalse((self.root / "absent").exists())

    def test_setup_prepares_paired_raw_folders_and_preserves_archive_alias(self):
        archive = self.archive()
        metadata = self.root / "pcn" / "raw" / "PCN.json"
        with patch.object(setup, "CAR_COUNTS", {"train": 1, "val": 1, "test": 1}), \
                patch.object(setup, "ensure_metadata", return_value=metadata), \
                patch.object(setup, "run_script") as run:
            self.assertEqual(setup.main(["--data-root", str(self.root), "--test-archive", str(archive), "--skip-check"]), 0)
            run.assert_called_once_with("prepare_data.py", "--data-root", self.root, "--version", "cars_official_v1",
                                        "--split-metadata", metadata)
        self.assertTrue((self.root / "pcn" / "raw" / "val" / "partial" / "02958343" / "val" / "00.pcd").is_file())

    def test_old_prepared_protocol_is_not_silently_reused(self):
        prepared = self.root / "pcn" / "processed" / "old"
        prepared.mkdir(parents=True)
        (prepared / "manifest.json").write_text(json.dumps({"schema_version": 1}))
        with self.assertRaisesRegex(ValueError, "not the released"):
            setup.main(["--data-root", str(self.root), "--version", "old", "--skip-check"])


if __name__ == "__main__":
    unittest.main()
