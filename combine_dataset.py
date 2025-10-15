#!/usr/bin/env python3
import argparse
import pandas as pd
from pathlib import Path
from typing import List

def load_head(path: Path, n: int) -> pd.DataFrame:
    """Load only the first n rows of a CSV."""
    chunks = pd.read_csv(path, chunksize=n)
    try:
        head = next(chunks)
    except StopIteration:
        head = pd.DataFrame()
    return head.head(n)

def build_30(inputs: List[Path], n: int) -> pd.DataFrame:
    """
    Take first n rows from each of the input CSVs and concatenate in order.
    Adds helper column _dataset for grouping (not saved in final CSV).
    """
    num_inputs = len(inputs)
    if len(inputs) != num_inputs:
        raise ValueError(f"Exactly {num_inputs} input CSVs are required.")
    parts = []
    for ds_id, path in enumerate(inputs):
        df = load_head(path, n)
        if df.empty:
            raise ValueError(f"{path} has fewer than 1 row (it appears empty).")
        if len(df) < n:
            print(f"Warning: {path} has only {len(df)} rows; expected at least {n}. Proceeding with available rows.")
        df = df.head(n).copy()
        df["_dataset"] = ds_id
        parts.append(df)
    first30 = pd.concat(parts, ignore_index=True)
    first30["occurrence_number"] = 1
    first30["index_in_dataset"] = first30.groupby("_dataset").cumcount()
    return first30

def build_60_pairwise(first30: pd.DataFrame) -> pd.DataFrame:
    """
    Duplicate each row immediately so two identical rows are adjacent (pairwise).
    """
    base = first30.drop(columns=["occurrence_number"], errors="ignore").copy()
    occ1 = base.copy()
    occ1["occurrence_number"] = 1
    occ2 = base.copy()
    occ2["occurrence_number"] = 2
    occ1["_row_order"] = range(len(occ1))
    occ2["_row_order"] = range(len(occ2))
    pairwise = pd.concat([occ1, occ2], ignore_index=True)
    pairwise["_occ_order"] = pairwise["occurrence_number"]
    pairwise = pairwise.sort_values(by=["_row_order", "_occ_order"], kind="stable").drop(columns=["_row_order", "_occ_order"])
    pairwise = pairwise.reset_index(drop=True)
    return pairwise

def main():
    parser = argparse.ArgumentParser(
        description="Build N-row and 2N-row CSVs from input CSVs."
    )
    parser.add_argument(
        "input_csvs",
        nargs="+",
        type=Path,
        help="Paths to input CSV files."
    )
    parser.add_argument(
        "--out30",
        required=True,
        type=Path,
        help="Output path for the N-row CSV."
    )
    parser.add_argument(
        "--out60",
        required=True,
        type=Path,
        help="Output path for the 2N-row CSV with pairwise duplicates."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=10,
        help="Number of rows to take from each CSV (default: 10)."
    )
    args = parser.parse_args()

    first30 = build_30(args.input_csvs, args.n)
    first30_out = first30.drop(columns=["_dataset"])
    first30_out.to_csv(args.out30, index=False)

    sixty = build_60_pairwise(first30)
    sixty_out = sixty.drop(columns=["_dataset"])
    sixty_out.to_csv(args.out60, index=False)

    print(f"Wrote N-row CSV to: {args.out30}")
    print(f"Wrote 2N-row CSV (pairwise duplicates) to: {args.out60}")

if __name__ == "__main__":
    main()
