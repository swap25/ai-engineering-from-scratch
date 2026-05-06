"""
Data management exercises using Hugging Face Datasets.

Tasks:
1) Load GLUE MRPC and inspect first 5 examples.
2) Stream C4 and count examples processed in 10 seconds (allenai/c4; legacy hub id "c4" breaks on datasets 4.x).
3) Convert a dataset to Parquet and compare size to CSV.
4) Create a 70/15/15 train/val/test split with fixed seed.
"""

from __future__ import annotations

import time
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import Dataset, load_dataset


def inspect_glue_mrpc_first_five() -> None:
    """Load GLUE MRPC and print the first five examples."""
    print("\n=== 1) GLUE MRPC: First 5 Examples ===")
    mrpc = load_dataset("glue", "mrpc", split="train")
    first_five = mrpc.select(range(5))

    for idx, example in enumerate(first_five):
        print(f"\nExample {idx + 1}:")
        print(f"  sentence1: {example['sentence1']}")
        print(f"  sentence2: {example['sentence2']}")
        print(f"  label:     {example['label']}")


def stream_c4_for_ten_seconds() -> None:
    """Stream C4 and count how many examples are processed in 10 seconds.

    Hugging Face ``datasets`` 4.x no longer runs legacy dataset scripts; the old
    hub id ``c4`` ships ``c4.py`` and raises
    ``RuntimeError: Dataset scripts are no longer supported``.
    ``allenai/c4`` exposes the same English split without that loader.
    """
    print("\n=== 2) C4 Streaming: Count in 10 Seconds ===")
    c4_stream = load_dataset("allenai/c4", "en", split="train", streaming=True)

    start = time.time()
    deadline = start + 10
    count = 0

    for _ in c4_stream:
        count += 1
        if time.time() >= deadline:
            break

    elapsed = time.time() - start
    rate = count / elapsed if elapsed > 0 else 0.0
    print(f"Processed {count:,} examples in {elapsed:.2f} seconds (~{rate:,.0f}/sec).")


def compare_parquet_vs_csv_size() -> None:
    """Save a dataset subset as CSV and Parquet, then compare file sizes."""
    print("\n=== 3) Parquet vs CSV File Size ===")
    mrpc = load_dataset("glue", "mrpc", split="train")
    subset = mrpc.select(range(min(1000, len(mrpc))))

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        csv_path = tmp_path / "mrpc_subset.csv"
        parquet_path = tmp_path / "mrpc_subset.parquet"

        subset.to_csv(str(csv_path))
        subset.to_parquet(str(parquet_path))

        csv_size = csv_path.stat().st_size
        parquet_size = parquet_path.stat().st_size
        smaller = "Parquet" if parquet_size < csv_size else "CSV"
        ratio = (
            (max(csv_size, parquet_size) / min(csv_size, parquet_size))
            if min(csv_size, parquet_size)
            else 0
        )

        print(f"CSV size:     {csv_size:,} bytes")
        print(f"Parquet size: {parquet_size:,} bytes")
        print(f"Smaller format: {smaller} ({ratio:.2f}x difference)")


def create_and_verify_splits() -> None:
    """Create 70/15/15 train/val/test splits with a fixed seed and verify sizes."""
    print("\n=== 4) 70/15/15 Train/Val/Test Split ===")
    seed = 42
    mrpc = load_dataset("glue", "mrpc", split="train")

    # First split: 70% train, 30% temporary.
    split_70_30 = mrpc.train_test_split(test_size=0.30, seed=seed)
    train_ds = split_70_30["train"]
    temp_ds = split_70_30["test"]

    # Second split on temporary 30%: half/half => 15% validation, 15% test.
    split_15_15 = temp_ds.train_test_split(test_size=0.50, seed=seed)
    val_ds = split_15_15["train"]
    test_ds = split_15_15["test"]

    total = len(mrpc)
    train_n, val_n, test_n = len(train_ds), len(val_ds), len(test_ds)

    print(f"Total: {total}")
    print(f"Train: {train_n} ({train_n / total:.2%})")
    print(f"Val:   {val_n} ({val_n / total:.2%})")
    print(f"Test:  {test_n} ({test_n / total:.2%})")
    print(f"Verified sum matches total: {train_n + val_n + test_n == total}")


def main() -> None:
    inspect_glue_mrpc_first_five()
    stream_c4_for_ten_seconds()
    compare_parquet_vs_csv_size()
    create_and_verify_splits()


if __name__ == "__main__":
    main()
