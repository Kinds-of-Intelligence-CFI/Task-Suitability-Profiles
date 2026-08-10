#!/usr/bin/env python
"""
Build the consensus demand-annotation matrix from two raters.

The two automated raters (GPT-4o and Gemini 3) each annotate every benchmark
item's cognitive demands on a 0-5 scale.  After the inter-rater reliability
analysis (scripts/interrater_reliability.py) excludes the capabilities the
raters cannot agree on, this script merges the survivors into a single
consensus matrix that downstream clustering and IRT inference consume.

Method (default --method mean):
    consensus[j, k] = (D_gpt[j, k] + D_gem[j, k]) / 2
A plain per-cell mean is the neutral estimator: the raters carry
capability-specific *directional* offsets (e.g. GPT rates Cognitive Flexibility
higher, Gemini rates Semantic Memory higher), so neither is authoritative and
splitting the difference halves idiosyncratic rater noise without discarding any
items.  The IRT model treats D continuously (delta = exp(lambda * D)), so the
non-integer means need no rounding; pass --method rounded to snap to 0-5 if an
integer scale is wanted for reporting.

Excluded capabilities (--exclude, by acronym) are dropped before combining.
Default: ProsM AaIC (Prospective Memory, Attention & Inhibitory Control).

Output is a drop-in replacement for the raw annotation files (same
"dataset name"/"sample id" header), so it feeds straight into
cluster_capabilities.py --annotations and run_inference.py --annotations.

Usage:
    python -m Suitability.scripts.build_consensus_annotations \
        --gpt4o Suitability/data/processed/annotations_gpt4o.csv \
        --gemini Suitability/data/processed/annotations_gemini.csv \
        --exclude ProsM AaIC \
        --output Suitability/data/processed/annotations_consensus
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["dataset name", "sample id"]


def build_col_to_acronym(abilities_df: pd.DataFrame, cap_cols: list) -> dict:
    """Map annotation column names to acronyms, tolerant of name variants
    (e.g. 'Inhibitory Control' -> 'Attention and Inhibitory Control' -> AaIC)."""
    name_to_acr = dict(zip(abilities_df["Abilities"], abilities_df["Acronym"]))
    result = {}
    for col in cap_cols:
        if col in name_to_acr:
            result[col] = name_to_acr[col]
            continue
        col_lower = col.lower()
        matched = None
        for full, acr in name_to_acr.items():
            if col_lower in full.lower() or full.lower() in col_lower:
                matched = acr
                break
        result[col] = matched if matched else col
    return result


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["dataset name"] = df["dataset name"].str.strip()
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Mean-consensus demand annotations from two raters")
    p.add_argument("--gpt4o", default="Suitability/data/processed/annotations_gpt4o.csv")
    p.add_argument("--gemini", default="Suitability/data/processed/annotations_gemini.csv")
    p.add_argument("--abilities", default=str(Path(__file__).parent.parent / "config" / "abilities.csv"))
    p.add_argument("--exclude", nargs="*", default=["ProsM", "AaIC"],
                   help="Capability acronyms to drop before combining.")
    p.add_argument("--method", choices=["mean", "rounded"], default="mean")
    p.add_argument("--output", default="Suitability/data/processed/annotations_consensus",
                   help="Output path prefix (.csv and _meta.json are appended).")
    p.add_argument("--zscore-output", default=None, metavar="PATH",
                   help="If set, also write a z-scored-mean consensus to PATH.csv "
                        "(each rater standardised per capability before averaging). "
                        "Use as cluster_capabilities.py --group-source to derive the "
                        "grouping free of per-capability scale/offset artefacts, while "
                        "keeping the raw-mean file for the actual demand values.")
    args = p.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    print("Loading raters...")
    gpt = load_raw(args.gpt4o)
    gem = load_raw(args.gemini)
    abilities_df = pd.read_csv(args.abilities)

    all_caps = [c for c in gpt.columns if c not in ID_COLS]
    col_to_acr = build_col_to_acronym(abilities_df, all_caps)
    exclude = set(args.exclude)
    retained = [c for c in all_caps if col_to_acr.get(c) not in exclude]
    excluded = [c for c in all_caps if col_to_acr.get(c) in exclude]

    print(f"  Capabilities: {len(all_caps)} total, "
          f"{len(excluded)} excluded ({', '.join(col_to_acr[c] for c in excluded)}), "
          f"{len(retained)} retained")

    # Merge on item identity, coerce to numeric, drop cells either rater left blank
    merged = gpt.merge(gem, on=ID_COLS, suffixes=("_gpt", "_gem"))
    for c in retained:
        merged[f"{c}_gpt"] = pd.to_numeric(merged[f"{c}_gpt"], errors="coerce")
        merged[f"{c}_gem"] = pd.to_numeric(merged[f"{c}_gem"], errors="coerce")
    keep = [f"{c}_gpt" for c in retained] + [f"{c}_gem" for c in retained]
    before = len(merged)
    merged = merged.dropna(subset=keep).reset_index(drop=True)
    print(f"  GPT-4o items: {len(gpt):,} | Gemini items: {len(gem):,}")
    print(f"  Overlap with complete ratings: {len(merged):,} "
          f"(dropped {before - len(merged):,} incomplete)")

    # Consensus = per-cell mean of the two raters
    out_df = merged[ID_COLS].copy()
    for c in retained:
        mean_col = (merged[f"{c}_gpt"].to_numpy() + merged[f"{c}_gem"].to_numpy()) / 2.0
        out_df[c] = np.round(mean_col).astype(int) if args.method == "rounded" else mean_col

    csv_path = Path(f"{out}.csv")
    out_df.to_csv(csv_path, index=False)
    print(f"\n  Consensus annotations -> {csv_path}")

    # Optional z-scored-mean file for clustering grouping only. Standardising each
    # rater per capability before averaging removes the per-capability scale/offset
    # differences that otherwise let a general "difficulty" factor dominate the
    # demand-profile correlations. These values are NOT valid demand levels (they
    # are centred and can be negative) — use only as --group-source.
    if args.zscore_output:
        def zscore(col: np.ndarray) -> np.ndarray:
            sd = col.std()
            return (col - col.mean()) / sd if sd > 0 else np.zeros_like(col)

        z_df = merged[ID_COLS].copy()
        for c in retained:
            zg = zscore(merged[f"{c}_gpt"].to_numpy(float))
            zm = zscore(merged[f"{c}_gem"].to_numpy(float))
            z_df[c] = (zg + zm) / 2.0
        z_path = Path(f"{args.zscore_output}.csv")
        z_path.parent.mkdir(parents=True, exist_ok=True)
        z_df.to_csv(z_path, index=False)
        print(f"  Z-scored grouping src -> {z_path}  (use as --group-source)")

    meta = {
        "method": args.method,
        "raters": ["gpt4o", "gemini"],
        "gpt4o_source": args.gpt4o,
        "gemini_source": args.gemini,
        "n_items": int(len(out_df)),
        "zscore_grouping_source": f"{args.zscore_output}.csv" if args.zscore_output else None,
        "excluded_capabilities": [{"column": c, "acronym": col_to_acr[c]} for c in excluded],
        "retained_capabilities": [{"column": c, "acronym": col_to_acr[c]} for c in retained],
    }
    meta_path = Path(f"{out}_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  Metadata              -> {meta_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
