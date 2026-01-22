#!/usr/bin/env python3
"""Download Numerai dataset."""

import argparse
from pathlib import Path

from src.data.loader import download_data, DATASET_FILES


def main():
    parser = argparse.ArgumentParser(description="Download Numerai dataset")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory to save data files",
    )
    parser.add_argument(
        "--files",
        type=str,
        nargs="+",
        default=None,
        help="Specific files to download (default: all)",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v5.2",
        help="Dataset version",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available files and exit",
    )

    args = parser.parse_args()

    if args.list:
        print("Available files:")
        for f in DATASET_FILES:
            print(f"  - {f}")
        return

    download_data(
        data_dir=args.data_dir,
        files=args.files,
        version=args.version,
    )

    print(f"\nData downloaded to: {Path(args.data_dir).absolute()}")


if __name__ == "__main__":
    main()
