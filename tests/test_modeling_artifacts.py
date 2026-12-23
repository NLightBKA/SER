import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.modeling.artifacts import get_attempt_dir


class AttemptDirectoryTests(unittest.TestCase):
    def test_named_attempt_and_auto_numbering(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "output"
            with patch("src.modeling.artifacts.OUTPUT_DIR", output_dir):
                named = get_attempt_dir("attempt_01")
                next_attempt = get_attempt_dir()

            self.assertEqual(named, output_dir / "attempt_01")
            self.assertEqual(next_attempt, output_dir / "attempt_02")

    def test_named_attempt_rejects_existing_directory_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "output"
            output_dir.mkdir()
            (output_dir / "existing").mkdir()
            with patch("src.modeling.artifacts.OUTPUT_DIR", output_dir):
                with self.assertRaises(FileExistsError):
                    get_attempt_dir("existing")
                with self.assertRaises(ValueError):
                    get_attempt_dir("..\\outside")


if __name__ == "__main__":
    unittest.main()
