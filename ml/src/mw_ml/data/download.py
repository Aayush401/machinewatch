"""Download the AI4I 2020 Predictive Maintenance dataset from UCI."""

from __future__ import annotations

import argparse
import csv
import hashlib
import ssl
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATASET_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
MANUAL_DATASET_URL = (
    "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
)
DEFAULT_RAW_DIR = Path("data/raw")
CSV_FILENAME = "ai4i2020.csv"
ZIP_FILENAME = "ai4i+2020+predictive+maintenance+dataset.zip"


def compute_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_csv_rows(path: Path) -> int:
    """Count data rows in a CSV file (excluding header)."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            return 0
        return sum(1 for _ in reader)


def download_dataset(raw_dir: Path = DEFAULT_RAW_DIR, url: str = DATASET_ZIP_URL) -> Path:
    """Download the dataset zip with strict TLS verification and extract ai4i2020.csv."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / ZIP_FILENAME
    csv_path = raw_dir / CSV_FILENAME

    ssl_context = ssl.create_default_context()
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "machinewatch-downloader/0.1"},
    )
    with urllib.request.urlopen(request, context=ssl_context, timeout=60) as response:
        zip_path.write_bytes(response.read())

    with zipfile.ZipFile(zip_path, "r") as archive:
        csv_members = [name for name in archive.namelist() if Path(name).name == CSV_FILENAME]
        if not csv_members:
            raise FileNotFoundError(
                f"{CSV_FILENAME} was not found inside downloaded archive {zip_path}."
            )
        with archive.open(csv_members[0]) as src, csv_path.open("wb") as dst:
            dst.write(src.read())

    return csv_path


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Download and extract the AI4I 2020 Predictive Maintenance dataset.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Directory to store raw zip and extracted CSV (default: {DEFAULT_RAW_DIR}).",
    )
    parser.add_argument(
        "--url",
        default=DATASET_ZIP_URL,
        help="Dataset zip URL to download from.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for dataset download."""
    args = build_parser().parse_args(argv)
    target_csv = args.raw_dir / CSV_FILENAME
    try:
        csv_path = download_dataset(raw_dir=args.raw_dir, url=args.url)
    except (OSError, urllib.error.URLError, zipfile.BadZipFile, FileNotFoundError) as exc:
        print(
            f"ERROR: Failed to download dataset from {args.url}: {exc}\n"
            f"Please download the CSV manually from:\n"
            f"  {MANUAL_DATASET_URL}\n"
            f"and place it at:\n"
            f"  {target_csv}",
            file=sys.stderr,
        )
        return 1

    sha256 = compute_sha256(csv_path)
    row_count = count_csv_rows(csv_path)
    print(f"Downloaded: {csv_path}")
    print(f"sha256: {sha256}")
    print(f"row_count: {row_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
