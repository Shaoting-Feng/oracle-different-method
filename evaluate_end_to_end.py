#!/usr/bin/env python3
import argparse
import sys
from typing import List, Dict, Any
import pandas as pd
from our_metrics import evaluate_answer, f1_score
import rapidfuzz
import ast
import re

"""
Minimal script (no extra features):

Inputs
------
--input-kivi-file : CSV with at least columns:
    - dataset (values include: "hotpotqa", "qmsum", "repobench-p_e")
    - occurrence_number (reference rows have 1, generated rows have 2)
    - answer (text)
--input-duo-file : CSV with at least columns:
    - dataset (same values as above)
    - answer (text)
--output-file    : path to CSV to write

Behavior
--------
For each dataset value (hotpotqa, qmsum, repobench-p_e):
  * Reference answer comes from KIVI rows with occurrence_number == 1
  * KIVI generated answer comes from KIVI rows with occurrence_number == 2
  * DUO generated answer comes from DUO rows “respecting index” (i.e., same
    positional order as the KIVI references within each dataset)

The output CSV columns (in order):
  index_in_dataset, dataset, reference answer, kivi answer, duo answer,
  kivi answer score, duo answer score

Notes
-----
- This script assumes the text column is named 'answer' in BOTH input CSVs.
- Implement your own scoring inside `evaluate(dataset, reference, answer)`.
"""

DATASETS = ["hotpotqa", "qmsum", "repobench-p_e", "lcc", "qasper", "passage_retrieval_en"]

def extract_number(text: str):
    match = re.search(r"\d+", text)
    return int(match.group()) if match else None

def evaluate(dataset: str, reference: str, answer: str) -> float:
    """
    Placeholder for your evaluation function.
    Replace the body with your actual metric per dataset.
    """
    # TODO: implement and return a float score for `answer` given `reference`.
    # You can switch on `dataset` if needed.
    # Example:
    if dataset == "qmsum":
        return evaluate_answer(answer, reference)
    elif dataset == "hotpotqa" or dataset == "qasper":
        return f1_score(answer, reference)
    elif dataset == "repobench-p_e" or dataset == "lcc":
        return 1 - rapidfuzz.distance.Levenshtein.normalized_distance(reference, answer, weights=(1, 1, 2))
    elif dataset == "passage_retrieval_en":
        ref_num = extract_number(reference)
        ans_num = extract_number(answer)
        return 1.0 if ref_num is not None and ref_num == ans_num else 0.0
    return 0.0


def build_rows_for_dataset(
    ds: str, kivi_ref_df: pd.DataFrame, kivi_gen_df: pd.DataFrame, duo_df: pd.DataFrame
) -> List[Dict[str, Any]]:
    # Reset index to preserve original file order within each filtered frame
    refs = kivi_ref_df[kivi_ref_df["dataset"] == ds].reset_index(drop=True)
    kivs = kivi_gen_df[kivi_gen_df["dataset"] == ds].reset_index(drop=True)
    duos = duo_df[duo_df["dataset"] == ds].reset_index(drop=True)

    # Align by positional index within the dataset
    n = min(len(refs), len(kivs), len(duos))
    rows = []
    for i in range(n):
        ref = str(refs.loc[i, "answer"])
        kivi_ans = str(kivs.loc[i, "answer"])
        duo_ans = str(duos.loc[i, "generated_text"])

        kivi_score = evaluate(ds, ref, kivi_ans)
        duo_score = evaluate(ds, ref, duo_ans)

        rows.append(
            {
                "index_in_dataset": i,                # 0-based index within dataset
                "dataset": ds,
                "reference answer": ref,
                "kivi answer": kivi_ans,
                "duo answer": duo_ans,
                "kivi answer score": kivi_score,
                "duo answer score": duo_score,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-kivi-file", required=True)
    parser.add_argument("--input-duo-file", required=True)
    parser.add_argument("--output-file", required=True)
    args = parser.parse_args()

    # Read inputs
    try:
        kivi_df = pd.read_csv(args.input_kivi_file)
        duo_df = pd.read_csv(args.input_duo_file)
    except Exception as e:
        print(f"Failed to read input CSVs: {e}", file=sys.stderr)
        sys.exit(1)

    # Basic column checks (strictly necessary for minimal robustness)
    for name, df in [
        ("--input-kivi-file", kivi_df),
        ("--input-duo-file", duo_df),
    ]:
        if "dataset" not in df.columns:
            print(f"{name} is missing required column 'dataset'", file=sys.stderr)
            sys.exit(1)

    if "occurrence_number" not in kivi_df.columns:
        print("--input-kivi-file is missing required column 'occurrence_number'", file=sys.stderr)
        sys.exit(1)

    # Split KIVI into references and generated answers
    kivi_refs = kivi_df[kivi_df["occurrence_number"] == 1]
    kivi_gens = kivi_df[kivi_df["occurrence_number"] == 2]

    # Build output rows
    output_rows: List[Dict[str, Any]] = []
    for ds in DATASETS:
        output_rows.extend(build_rows_for_dataset(ds, kivi_refs, kivi_gens, duo_df))

    # Write output (initial frame)
    out_df = pd.DataFrame(
        output_rows,
        columns=[
            "index_in_dataset",
            "dataset",
            "reference answer",
            "kivi answer",
            "duo answer",
            "kivi answer score",
            "duo answer score",
        ],
    )

    # === Added: compute truth column, "kivi score (truth)" and "duo score (truth)" ===
    # Build (dataset, index_in_dataset) -> truth_answer map from KIVI references
    truth_map = {}
    try:
        refs_for_truth = kivi_df[kivi_df["occurrence_number"] == 1].copy()
        # Ensure ordering matches how refs were used in build_rows_for_dataset (reset_index within each dataset)
        for ds in DATASETS:
            ds_refs = refs_for_truth[refs_for_truth["dataset"] == ds].reset_index(drop=True)
            if "answers" not in ds_refs.columns:
                continue
            for i, val in ds_refs["answers"].items():
                truth_str = None
                try:
                    # 'answers' is a one-item list; parse it safely
                    parsed = ast.literal_eval(val) if isinstance(val, str) else val
                    if isinstance(parsed, (list, tuple)) and len(parsed) > 0:
                        truth_str = str(parsed[0])
                    else:
                        truth_str = str(parsed)
                except Exception:
                    # Fallback: store raw string
                    truth_str = str(val)
                truth_map[(ds, i)] = truth_str
    except Exception as e:
        print(f"Failed to build truth map from 'answers': {e}", file=sys.stderr)

    def _safe_eval_score(ds, ref, ans):
        try:
            return evaluate(ds, ref, ans) if ref is not None else float("nan")
        except Exception:
            return float("nan")

    # Add truth column
    out_df["truth"] = [
        truth_map.get((ds, int(idx)), None)
        for ds, idx in zip(out_df["dataset"], out_df["index_in_dataset"])
    ]

    # Add scores vs truth
    out_df["kivi score (truth)"] = [
        _safe_eval_score(ds, truth_map.get((ds, int(idx))), kivi_ans)
        for ds, idx, kivi_ans in zip(out_df["dataset"], out_df["index_in_dataset"], out_df["kivi answer"])
    ]
    out_df["duo score (truth)"] = [
        _safe_eval_score(ds, truth_map.get((ds, int(idx))), duo_ans)
        for ds, idx, duo_ans in zip(out_df["dataset"], out_df["index_in_dataset"], out_df["duo answer"])
    ]

    # Add "no compression score (truth)" column
    out_df["no compression score (truth)"] = [
        _safe_eval_score(ds, truth_map.get((ds, int(idx))), ref_ans)
        for ds, idx, ref_ans in zip(out_df["dataset"], out_df["index_in_dataset"], out_df["reference answer"])
    ]

    # === Added: per-row best between kivi/duo truth scores ===
    out_df["best compressed score (truth)"] = out_df[["kivi score (truth)", "duo score (truth)"]].max(axis=1)

    # === Added: print average scores per dataset (answer vs reference answer) ===
    try:
        avg_df = (
            out_df.groupby("dataset")[["kivi answer score", "duo answer score"]]
            .mean()
            .reset_index()
        )
        print("Average scores by dataset (vs reference answer):")
        for _, row in avg_df.iterrows():
            print(
                f"{row['dataset']}: "
                f"KIVI={row['kivi answer score']:.4f}, "
                f"DUO={row['duo answer score']:.4f}"
            )
    except Exception as e:
        print(f"Failed to compute averages: {e}", file=sys.stderr)

    # blank line between the two statistics sections
    print()

    # === Added: print average scores per dataset (vs truth) ===
    try:
        avg_truth_df = (
            out_df.groupby("dataset")[["kivi score (truth)", "duo score (truth)", "no compression score (truth)", "best compressed score (truth)"]]
            .mean()
            .reset_index()
        )
        print("Average scores by dataset (vs truth):")
        for _, row in avg_truth_df.iterrows():
            print(
                f"{row['dataset']}: "
                f"KIVI_truth={row['kivi score (truth)']:.4f}, "
                f"DUO_truth={row['duo score (truth)']:.4f}, "
                f"NO_COMP_truth={row['no compression score (truth)']:.4f}, "
                f"BEST_truth={row['best compressed score (truth)']:.4f}"
            )
    except Exception as e:
        print(f"Failed to compute truth averages: {e}", file=sys.stderr)

    # Now write CSV AFTER adding new columns
    try:
        out_df.to_csv(args.output_file, index=False)
    except Exception as e:
        print(f"Failed to write output CSV: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
