#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
from typing import List

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


REQUIRED_SCORES_COLS = [
    "index_in_dataset",
    "dataset",
    "kivi score (truth)",
    "duo score (truth)",
    "no compression score (truth)",
]

# We will filter by occurrence_number == 1 in the lengths CSV
REQUIRED_LENGTHS_COLS = [
    "index_in_dataset",
    "dataset",
    "length",
    "occurrence_number",
]

SCORE_COLS = [
    "kivi score (truth)",
    "duo score (truth)",
    "no compression score (truth)",
]


def read_scores_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_SCORES_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Scores CSV missing required columns: {missing}")
    # Coerce join keys to consistent dtypes
    df["index_in_dataset"] = pd.to_numeric(df["index_in_dataset"], errors="coerce").astype("Int64")
    df["dataset"] = df["dataset"].astype(str)
    return df[REQUIRED_SCORES_COLS].copy()


def read_lengths_csv(path: str, occurrence_filter: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_LENGTHS_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Lengths CSV missing required columns: {missing}")

    # Filter to the requested occurrence_number (default 1 = reference rows)
    before = len(df)
    df = df[df["occurrence_number"] == occurrence_filter].copy()
    after = len(df)

    # Keep only needed columns
    df = df[["index_in_dataset", "dataset", "length"]].copy()

    # Coerce types for join + numeric length
    df["index_in_dataset"] = pd.to_numeric(df["index_in_dataset"], errors="coerce").astype("Int64")
    df["dataset"] = df["dataset"].astype(str)
    df["length"] = pd.to_numeric(df["length"], errors="coerce")

    # Drop invalid rows
    df = df.dropna(subset=["index_in_dataset", "dataset", "length"])

    # De-duplicate just in case (should be unique after filtering)
    dedup_before = len(df)
    df = df.drop_duplicates(subset=["dataset", "index_in_dataset"], keep="first")
    dedup_after = len(df)

    print(f"[lengths] filtered occurrence_number == {occurrence_filter}: {before} -> {after} rows")
    if dedup_after < dedup_before:
        print(f"[lengths] dropped duplicates on (dataset, index_in_dataset): {dedup_before} -> {dedup_after}")

    return df


def merge_scores_lengths(scores: pd.DataFrame, lengths: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(
        scores,
        lengths,
        on=["dataset", "index_in_dataset"],
        how="inner",
        validate="many_to_one",  # scores may be many; lengths must be 1 per key after filtering
    )
    # Drop rows with all three scores missing
    merged = merged.dropna(subset=SCORE_COLS, how="all")
    return merged


def add_length_bins(df: pd.DataFrame, bin_size: int) -> pd.DataFrame:
    """
    Add 'length_bin' categorical column like '0k-5k', '5k-10k', ...
    """
    if bin_size <= 0:
        raise ValueError("--bin-size must be > 0")
    df = df.copy()
    max_len = int(np.nanmax(df["length"]))
    edge_max = ((max_len + bin_size - 1) // bin_size) * bin_size
    edges = np.arange(0, edge_max + bin_size, bin_size, dtype=int)

    labels: List[str] = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        labels.append(f"{lo//1000}k-{hi//1000}k")

    df["length_bin"] = pd.cut(
        df["length"],
        bins=edges,
        labels=labels,
        include_lowest=True,
        right=False,  # [lo, hi)
    )
    # If any value hits the final edge exactly, put it in the last bin
    if len(labels) > 0:
        df.loc[df["length"] >= edges[-1], "length_bin"] = labels[-1]
    return df


def aggregate_by_bin(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a long-form aggregated DF with columns:
    dataset, length_bin, metric, mean
    plus an 'All' dataset group.
    """
    per_ds = (
        df.groupby(["dataset", "length_bin"], dropna=False)[SCORE_COLS]
        .mean(numeric_only=True)
        .reset_index()
    )
    per_ds_long = per_ds.melt(
        id_vars=["dataset", "length_bin"],
        value_vars=SCORE_COLS,
        var_name="metric",
        value_name="mean",
    )

    overall = (
        df.groupby(["length_bin"], dropna=False)[SCORE_COLS]
        .mean(numeric_only=True)
        .reset_index()
    )
    overall["dataset"] = "All"
    overall_long = overall.melt(
        id_vars=["dataset", "length_bin"],
        value_vars=SCORE_COLS,
        var_name="metric",
        value_name="mean",
    )

    combined = pd.concat([per_ds_long, overall_long], ignore_index=True)
    combined = combined[["dataset", "length_bin", "metric", "mean"]]
    return combined


def plot_group_bar(df_long: pd.DataFrame, dataset: str, outdir: str):
    """
    For one dataset, create a grouped bar chart:
      x: length_bin
      bars: metrics (3 scores)
      y: mean
    Saves to PNG.
    """
    subset = df_long[df_long["dataset"] == dataset].copy()
    if subset.empty:
        return

    pivot = subset.pivot(index="length_bin", columns="metric", values="mean").sort_index()
    pivot = pivot.reindex(columns=SCORE_COLS)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(pivot.index))
    width = 0.25

    for i, metric in enumerate(pivot.columns):
        heights = pivot[metric].values
        ax.bar(x + i * width - width, heights, width=width, label=metric)

    ax.set_title(f"Average Scores by Length Bin — {dataset}")
    ax.set_xlabel("Length Bin (tokens)")
    ax.set_ylabel("Average Score")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index.astype(str))
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    fname = os.path.join(outdir, f"scores_by_length_{dataset.replace(' ', '_')}.png")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot average KIVI/DUO/No-Compression scores by length bins per dataset and overall."
    )
    parser.add_argument("--scores-csv", required=True, help="Path to the first CSV (scores).")
    parser.add_argument("--lengths-csv", required=True, help="Path to the second CSV (with 'length' + 'occurrence_number').")
    parser.add_argument("--outdir", default="./plots", help="Output directory for plots and aggregated CSV.")
    parser.add_argument("--bin-size", type=int, default=5000, help="Bin size for length (default: 5000 tokens).")
    parser.add_argument("--occurrence-filter", type=int, default=1, help="Filter on occurrence_number in lengths CSV (default: 1).")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    scores = read_scores_csv(args.scores_csv)
    lengths = read_lengths_csv(args.lengths_csv, occurrence_filter=args.occurrence_filter)

    merged = merge_scores_lengths(scores, lengths)
    print(f"[merge] merged rows: {len(merged)}")

    merged = add_length_bins(merged, args.bin_size)

    # Aggregate
    agg_long = aggregate_by_bin(merged)

    # Save aggregated CSV
    agg_csv = os.path.join(args.outdir, "aggregated_scores_by_length_bin.csv")
    agg_long.to_csv(agg_csv, index=False)

    # Plot per dataset + All
    datasets = sorted(agg_long["dataset"].unique().tolist())
    for ds in datasets:
        plot_group_bar(agg_long, ds, args.outdir)

    print(f"Wrote aggregated CSV: {agg_csv}")
    print("Wrote plots:")
    for ds in datasets:
        print(f"  - {os.path.join(args.outdir, f'scores_by_length_{ds.replace(' ', '_')}.png')}")


if __name__ == "__main__":
    main()
