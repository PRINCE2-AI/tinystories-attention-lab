from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


DEFAULT_RUNS = (
    "mha-baseline",
    "mha-seed2027",
    "mha-seed2028",
    "gqa",
    "gqa-seed2027",
    "gqa-seed2028",
    "swa-pure",
    "swa-seed2027",
    "swa-seed2028",
    "mla",
    "mla-seed2027",
    "mla-seed2028",
    "hybrid-interleaved",
    "hybrid-interleaved-seed2027",
    "hybrid-interleaved-seed2028",
    "hybrid-depth",
    "hybrid-depth-seed2027",
    "hybrid-depth-seed2028",
)


def package_experiment(
    runs_dir: Path,
    tokenizer_path: Path,
    metadata_path: Path,
    output_path: Path,
    run_names: tuple[str, ...],
) -> Path:
    files = []
    for run_name in run_names:
        run_dir = runs_dir / run_name
        files.extend((run_dir / "checkpoint.pt", run_dir / "config.json"))
    files.extend((tokenizer_path, metadata_path))
    missing = [path for path in files if not path.is_file()]
    if missing:
        formatted = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Required experiment files are missing: {formatted}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        output_path, mode="w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for run_name in run_names:
            run_dir = runs_dir / run_name
            archive.write(
                run_dir / "checkpoint.pt",
                Path("runs") / run_name / "checkpoint.pt",
            )
            archive.write(
                run_dir / "config.json",
                Path("runs") / run_name / "config.json",
            )
        archive.write(tokenizer_path, Path("data") / "tinystories" / "tokenizer.json")
        archive.write(metadata_path, Path("data") / "tinystories" / "metadata.json")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package checkpoints and tokenizer for the interactive dashboard."
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("/kaggle/working/runs"))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/kaggle/working/data/tinystories/tokenizer.json"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("/kaggle/working/data/tinystories/metadata.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/kaggle/working/tinystories-experiment-checkpoints.zip"),
    )
    parser.add_argument(
        "--run-names",
        nargs="+",
        default=list(DEFAULT_RUNS),
        help="Checkpoint subdirectories under --runs-dir",
    )
    args = parser.parse_args()
    output = package_experiment(
        args.runs_dir,
        args.tokenizer,
        args.metadata,
        args.output,
        tuple(args.run_names),
    )
    print(f"Created {output} ({output.stat().st_size / (1024 * 1024):.1f} MiB)")


if __name__ == "__main__":
    main()
