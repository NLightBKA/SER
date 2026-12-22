import tempfile
import unittest
from pathlib import Path

from src.common.datasets import (
    create_next_unlabeled_dataset_dir,
    dataset_region_path,
    get_next_dataset_id,
    list_dataset_dirs,
    normalize_dataset_id,
    resolve_latest_dataset_id,
)


class DatasetIdTests(unittest.TestCase):
    def test_normalize_dataset_id(self):
        self.assertEqual(normalize_dataset_id("1"), "dataset_01")
        self.assertEqual(normalize_dataset_id("02"), "dataset_02")
        self.assertEqual(normalize_dataset_id("dataset_05"), "dataset_05")
        self.assertEqual(normalize_dataset_id("exp_a"), "dataset_exp_a")

    def test_next_dataset_id_checks_both_unlabeled_and_labeled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unlabeled = root / "unlabeled"
            labeled = root / "labeled"
            unlabeled.mkdir()
            labeled.mkdir()

            self.assertEqual(get_next_dataset_id(unlabeled, labeled), "dataset_01")
            ds_id, ds_dir = create_next_unlabeled_dataset_dir(unlabeled, labeled)
            self.assertEqual(ds_id, "dataset_01")
            self.assertTrue(ds_dir.is_dir())

            # Even if dataset_02 only exists in labeled, next ID must jump to dataset_03
            (labeled / "dataset_02").mkdir()
            self.assertEqual(get_next_dataset_id(unlabeled, labeled), "dataset_03")
            self.assertEqual(resolve_latest_dataset_id(unlabeled), "dataset_01")
            self.assertEqual(resolve_latest_dataset_id(labeled), "dataset_02")

            self.assertEqual(
                dataset_region_path(labeled, "2", "train"),
                labeled / "dataset_02" / "train.parquet",
            )
            self.assertEqual(
                [p.name for p in list_dataset_dirs(labeled)],
                ["dataset_02"],
            )


if __name__ == "__main__":
    unittest.main()
