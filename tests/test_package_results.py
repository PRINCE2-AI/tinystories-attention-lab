import tempfile
import unittest
import zipfile
from pathlib import Path

from src.tinyattn.package_results import package_experiment


class PackageResultsTests(unittest.TestCase):
    def test_packages_only_checkpoints_configs_and_tokenizer_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runs_dir = root / "runs"
            run_dir = runs_dir / "mha"
            run_dir.mkdir(parents=True)
            (run_dir / "checkpoint.pt").write_bytes(b"checkpoint")
            (run_dir / "config.json").write_text("{}", encoding="utf-8")
            data_dir = root / "data" / "tinystories"
            data_dir.mkdir(parents=True)
            tokenizer = data_dir / "tokenizer.json"
            metadata = data_dir / "metadata.json"
            tokenizer.write_text("{}", encoding="utf-8")
            metadata.write_text("{}", encoding="utf-8")
            output = root / "package.zip"

            package_experiment(
                runs_dir, tokenizer, metadata, output, ("mha",)
            )

            with zipfile.ZipFile(output) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {
                        "runs/mha/checkpoint.pt",
                        "runs/mha/config.json",
                        "data/tinystories/tokenizer.json",
                        "data/tinystories/metadata.json",
                    },
                )

    def test_missing_checkpoint_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            data_dir.mkdir()
            tokenizer = data_dir / "tokenizer.json"
            metadata = data_dir / "metadata.json"
            tokenizer.write_text("{}", encoding="utf-8")
            metadata.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "mha"):
                package_experiment(
                    root / "runs", tokenizer, metadata, root / "out.zip", ("mha",)
                )


if __name__ == "__main__":
    unittest.main()
