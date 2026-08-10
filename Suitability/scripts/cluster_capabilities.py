#!/usr/bin/env python
"""
Cluster capabilities by demand-profile similarity and merge collinear groups
into aggregate dimensions for more stable IRT inference.

Two capabilities are considered confounded when their D columns are highly
correlated — i.e. they assign similar demands to the same items, leaving
the model no basis to separate them.  Merging them into a single aggregate
dimension (mean demand across the cluster) removes the ambiguity while
preserving all items and their information content.

Workflow
--------
1. Compute the Pearson correlation matrix of D columns across all items.
2. Hierarchical agglomerative clustering on 1-r distance (average linkage).
3. Plot dendrogram — inspect and choose a cut (--n-clusters or --threshold).
4. Merge: each cluster becomes one column in a new annotations CSV
   (merged demand = mean of constituent columns on items where ≥1 is active,
   0 otherwise).  The merged CSV drops into run_inference.py as --annotations.

Usage
-----
    # Step 1: inspect dendrogram only (no merge output)
    python -m Suitability.scripts.cluster_capabilities \\
        --annotations Suitability/data/processed/annotations_consensus.csv \\
        --results Suitability/data/raw/o4-mini_results.csv \\
        --capabilities PaPR L SM WM MC FP AaIC CR MS CF ProcM SRaN EM ToM P \\
        --output figures/clustering/subset15 --no-show

    # Step 2: produce merged annotations (choose n-clusters from dendrogram)
    python -m Suitability.scripts.cluster_capabilities \\
        --annotations Suitability/data/processed/annotations_consensus.csv \\
        --results Suitability/data/raw/o4-mini_results.csv \\
        --capabilities PaPR L SM WM MC FP AaIC CR MS CF ProcM SRaN EM ToM P \\
        --n-clusters 8 \\
        --output figures/clustering/subset15 \\
        --merged-output Suitability/data/processed/annotations_clustered8 --no-show

    # With distance threshold instead of fixed n-clusters
    python -m Suitability.scripts.cluster_capabilities \\
        --annotations Suitability/data/processed/annotations_consensus.csv \\
        --n-clusters 10 \\
        --output figures/clustering/full18 \\
        --merged-output Suitability/data/processed/annotations_clustered10 --no-show
"""

import argparse
import json
import sys
from pathlib import Path

from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform

from Suitability.src.utils.io import load_abilities, load_annotations
from Suitability.src.core.capabilities import resolve_capability_filter


# ---------------------------------------------------------------------------
# Data loading (same pattern as diagnose_collinearity.py)
# ---------------------------------------------------------------------------

def load_item_set(
    annotations_path: str,
    results_paths: Optional[List[str]],
    capability_filter: Optional[List[str]],
    abilities_df: pd.DataFrame,
) -> tuple:
    ann, cap_cols, _ = load_annotations(
        annotations_path,
        capability_filter=capability_filter,
        abilities_df=abilities_df,
    )
    if results_paths:
        for path in results_paths:
            res = pd.read_csv(path)
            res = res.sort_values("score", na_position="last").drop_duplicates(
                subset=["dataset_name", "sample_id"], keep="first"
            )
            res = res.dropna(subset=["score"])
            ann = ann.merge(
                res[["dataset_name", "sample_id"]],
                on=["dataset_name", "sample_id"],
                how="inner",
            )
    D = ann[cap_cols].to_numpy(float)
    return D, cap_cols, ann


def load_group_source(
    group_path: str,
    ann: pd.DataFrame,
    cap_cols: List[str],
    capability_filter: Optional[List[str]],
    abilities_df: pd.DataFrame,
) -> np.ndarray:
    """Load an alternative annotations file used *only* to derive the clustering.

    The grouping (linkage) is computed from this file's demand profiles, while the
    merged demand *values* still come from --annotations.  This lets the grouping
    be driven by, e.g., a z-scored consensus (which removes per-capability scale
    artefacts) without contaminating the 0-5 demand values fed to the IRT model.

    Returns a D matrix aligned to ``ann``'s rows and ``cap_cols`` order.
    """
    g_ann, g_cols, _ = load_annotations(
        group_path, capability_filter=capability_filter, abilities_df=abilities_df,
    )
    missing = [c for c in cap_cols if c not in g_cols]
    if missing:
        raise ValueError(
            f"--group-source is missing capabilities present in --annotations: {missing}"
        )
    aligned = ann[["dataset_name", "sample_id"]].merge(
        g_ann[["dataset_name", "sample_id"] + cap_cols],
        on=["dataset_name", "sample_id"], how="left",
    )
    n_missing = aligned[cap_cols].isna().any(axis=1).sum()
    if n_missing:
        raise ValueError(
            f"--group-source does not cover {n_missing} item(s) from --annotations; "
            "the two files must share the same items."
        )
    return aligned[cap_cols].to_numpy(float)


# ---------------------------------------------------------------------------
# Core: demand-profile correlation & clustering
# ---------------------------------------------------------------------------

def demand_correlation_matrix(D: np.ndarray) -> np.ndarray:
    """
    Pearson r between each pair of D columns across all items.

    Using the full D columns (including zeros) captures both:
    - shared zero-structure (same items that don't require either capability)
    - demand-level covariation on active items

    Capabilities with zero variance (never required) are assigned r=0 to
    all others so they end up in singleton clusters.
    """
    K = D.shape[1]
    corr = np.zeros((K, K))
    stds = D.std(axis=0)
    for i in range(K):
        for j in range(i, K):
            if stds[i] == 0 or stds[j] == 0:
                corr[i, j] = corr[j, i] = 0.0
            elif i == j:
                corr[i, j] = 1.0
            else:
                r = float(np.corrcoef(D[:, i], D[:, j])[0, 1])
                corr[i, j] = corr[j, i] = r
    return corr


def cluster_capabilities(
    corr: np.ndarray,
    n_clusters: Optional[int],
    threshold: Optional[float],
) -> tuple:
    """
    Hierarchical agglomerative clustering on distance = 1 - r.

    Average linkage is used because it preserves the full distance structure
    (unlike Ward, which requires Euclidean) and tends to produce compact,
    interpretable clusters rather than chaining.

    Returns (labels, linkage_matrix, cut_distance).
    Labels are 1-indexed cluster IDs of length K.
    """
    dist = 1.0 - corr
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0, None)   # numerical safety

    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")

    if n_clusters is not None:
        labels = fcluster(Z, t=n_clusters, criterion="maxclust")
        # Recover the cut distance from the linkage matrix
        cut_dist = float(Z[-(n_clusters - 1), 2]) if n_clusters > 1 else 0.0
    elif threshold is not None:
        labels = fcluster(Z, t=threshold, criterion="distance")
        cut_dist = threshold
    else:
        labels = np.arange(1, len(corr) + 1, dtype=int)   # each cap its own cluster
        cut_dist = None

    return labels, Z, cut_dist


def merge_demands(
    D: np.ndarray,
    cap_cols: List[str],
    labels: np.ndarray,
    short_names: Optional[dict] = None,
    cluster_names: Optional[dict] = None,
) -> tuple:
    """
    Build a merged D matrix where each cluster becomes one column.

    Merged demand for cluster c on item j:
      - mean of constituent demands on items where ≥1 constituent is active (D>0)
      - 0 if all constituents have D=0 for that item

    This keeps the merged demand on the same 0-5 scale as individual capabilities.

    Column naming: if ``cluster_names`` is given, a cluster is looked up by the
    "+"-joined sorted acronyms of its members (e.g. "CR+FP"); a match supplies the
    display name.  Otherwise the column falls back to the "/"-joined member names.

    Returns (D_merged, cluster_col_names, cluster_members) where cluster_members
    maps merged column name -> list of original capability names.
    """
    n_clusters = labels.max()
    D_merged_cols = []
    cluster_col_names = []
    cluster_members = {}

    for c in range(1, n_clusters + 1):
        member_idx = np.where(labels == c)[0]
        members = [cap_cols[i] for i in member_idx]
        D_sub = D[:, member_idx]            # (J, n_members)

        any_active = (D_sub > 0).any(axis=1)   # items where ≥1 member is active
        col = np.zeros(D.shape[0])
        if any_active.any():
            # Mean over active members only (avoid pulling down by inactive zeros)
            active_mask = D_sub > 0                 # (J, n_members)
            active_sum = D_sub.sum(axis=1)           # sum of demands per item
            active_count = active_mask.sum(axis=1).clip(min=1)
            col[any_active] = (active_sum / active_count)[any_active]

        D_merged_cols.append(col)

        # Name: explicit display name keyed by sorted member acronyms, else join names
        name = None
        if cluster_names and short_names:
            key = "+".join(sorted(short_names.get(m, m) for m in members))
            name = cluster_names.get(key)
        if name is None:
            name = "/".join(members)
        cluster_col_names.append(name)
        cluster_members[name] = members

    D_merged = np.column_stack(D_merged_cols)
    return D_merged, cluster_col_names, cluster_members


def sv_spectrum(mat: np.ndarray) -> np.ndarray:
    sv = np.linalg.svd(mat, compute_uv=False, full_matrices=False)
    return sv / sv[0]


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_dendrogram(
    Z: np.ndarray,
    cap_cols: List[str],
    short_names: dict,
    cut_dist: Optional[float],
    save_path: Path,
    show: bool,
) -> None:
    shorts = [short_names.get(c, c) for c in cap_cols]
    K = len(shorts)

    fig, ax = plt.subplots(figsize=(max(10, K * 0.7), 5))

    ddata = dendrogram(
        Z,
        labels=shorts,
        orientation="top",
        color_threshold=cut_dist if cut_dist is not None else 0,
        ax=ax,
        leaf_rotation=45,
        leaf_font_size=9,
    )

    if cut_dist is not None:
        ax.axhline(cut_dist, color="#E53935", linestyle="--", linewidth=1.2,
                   label=f"Cut at distance {cut_dist:.3f}")
        ax.legend(fontsize=8)

    ax.set_ylabel("Distance (1 − r)")
    ax.set_title(
        "Capability clustering dendrogram\n"
        "(distance = 1 − Pearson r of demand profiles; "
        "short branches = collinear capabilities)"
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_correlation_heatmap(
    corr: np.ndarray,
    cap_cols: List[str],
    short_names: dict,
    labels: Optional[np.ndarray],
    save_path: Path,
    show: bool,
) -> None:
    """D-column Pearson r heatmap, optionally with cluster block borders."""
    shorts = [short_names.get(c, c) for c in cap_cols]
    K = len(shorts)

    # Re-order by cluster for visual grouping
    if labels is not None:
        order = np.argsort(labels)
    else:
        order = np.arange(K)

    corr_ord = corr[np.ix_(order, order)]
    shorts_ord = [shorts[i] for i in order]
    labels_ord = labels[order] if labels is not None else None

    fig, ax = plt.subplots(figsize=(max(8, K * 0.55), max(6, K * 0.5)))
    im = ax.imshow(corr_ord, vmin=-0.2, vmax=1.0, cmap="RdYlGn", aspect="auto")

    for i in range(K):
        for j in range(K):
            v = corr_ord[i, j]
            color = "white" if abs(v) > 0.75 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=5.5, color=color)

    # Draw cluster block borders
    if labels_ord is not None:
        pos = 0
        for c in np.unique(labels_ord):
            size = (labels_ord == c).sum()
            rect = plt.Rectangle(
                (pos - 0.5, pos - 0.5), size, size,
                linewidth=2.0, edgecolor="#1565C0", facecolor="none",
            )
            ax.add_patch(rect)
            pos += size

    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels(shorts_ord, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(shorts_ord, fontsize=8)
    ax.set_title(
        "Demand-profile Pearson r (reordered by cluster)\n"
        "Blue borders = cluster groups"
    )
    fig.colorbar(im, ax=ax, label="Pearson r")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_sv_comparison(
    D_orig: np.ndarray,
    D_merged: np.ndarray,
    cluster_col_names: List[str],
    short_names: dict,
    save_path: Path,
    show: bool,
) -> None:
    """SV spectra before and after merging, plus per-SV gain."""
    sv_orig = sv_spectrum((D_orig > 0).astype(float))
    sv_merg = sv_spectrum((D_merged > 0).astype(float))
    K_orig = len(sv_orig)
    K_merg = len(sv_merg)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Panel 1: original
    ax = axes[0]
    ax.bar(range(1, K_orig + 1), sv_orig, color="#90CAF9", edgecolor="white")
    ax.axhline(0.1, color="#E53935", linestyle="--", linewidth=0.8)
    ax.set_title(f"Original ({K_orig} capabilities)\nSV1/SV2 = {sv_orig[0]/sv_orig[1]:.2f}")
    ax.set_xlabel("SV index")
    ax.set_ylabel("Normalised SV")
    ax.set_xticks(range(1, K_orig + 1))

    # Panel 2: merged
    ax = axes[1]
    ax.bar(range(1, K_merg + 1), sv_merg, color="#A5D6A7", edgecolor="white")
    ax.axhline(0.1, color="#E53935", linestyle="--", linewidth=0.8)
    ratio_merg = sv_merg[0] / sv_merg[1] if K_merg > 1 else float("inf")
    ax.set_title(f"Merged ({K_merg} clusters)\nSV1/SV2 = {ratio_merg:.2f}")
    ax.set_xlabel("SV index")
    ax.set_ylabel("Normalised SV")
    ax.set_xticks(range(1, K_merg + 1))
    # Label bars with cluster short names
    cluster_shorts = []
    for name in cluster_col_names:
        s = short_names.get(name, name)
        if len(s) > 10:
            s = s[:9] + "…"
        cluster_shorts.append(s)
    ax.set_xticklabels(cluster_shorts, rotation=45, ha="right", fontsize=7)

    # Panel 3: min-SV comparison (absolute, not normalised)
    sv_orig_abs = np.linalg.svd(D_orig, compute_uv=False, full_matrices=False)
    sv_merg_abs = np.linalg.svd(D_merged, compute_uv=False, full_matrices=False)
    ax = axes[2]
    ax.bar(["Original\n(D)"], [sv_orig_abs[-1]], color="#90CAF9", label="Original")
    ax.bar(["Merged\n(D)"], [sv_merg_abs[-1]], color="#A5D6A7", label="Merged")
    ax.set_ylabel("Min singular value of D")
    ax.set_title("Min-SV comparison\n(higher = better identifiability)")
    ax.legend(fontsize=8)

    fig.suptitle("Identifiability before and after capability merging", fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_merged_annotations(
    ann: pd.DataFrame,
    D_merged: np.ndarray,
    cluster_col_names: List[str],
    cluster_members: dict,
    short_names: dict,
    output_path: Path,
) -> None:
    """
    Write merged annotations CSV (same format as original, drop-in replacement).
    Cluster column names are the joined constituent full names; these are
    interpretable and will be handled correctly by load_annotations.
    Also writes a cluster_map.json documenting the grouping.
    """
    id_cols = ["dataset_name", "sample_id"]
    out_df = ann[id_cols].copy()
    for i, name in enumerate(cluster_col_names):
        out_df[name] = D_merged[:, i]

    csv_path = Path(f"{output_path}.csv")
    out_df.to_csv(csv_path, index=False)
    print(f"  Merged annotations -> {csv_path}")

    # Cluster map
    cluster_map = {}
    for name, members in cluster_members.items():
        acronyms = [short_names.get(m, m) for m in members]
        cluster_map[name] = {
            "members": members,
            "acronyms": acronyms,
            "size": len(members),
        }
    map_path = Path(f"{output_path}_cluster_map.json")
    with open(map_path, "w") as f:
        json.dump(cluster_map, f, indent=2)
    print(f"  Cluster map       -> {map_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cluster collinear capabilities and produce merged annotations"
    )
    parser.add_argument(
        "--annotations", default="Suitability/data/processed/annotations_consensus.csv",
        help="Path to annotations CSV",
    )
    parser.add_argument(
        "--abilities", default=str(Path(__file__).parent.parent / "config" / "abilities.csv"),
        help="Path to abilities CSV",
    )
    parser.add_argument(
        "--results", nargs="+", default=None,
        help="Optional results CSV(s) — restricts to matched items only "
             "(same as diagnose_collinearity.py --results)",
    )
    parser.add_argument(
        "--capabilities", nargs="+", default=None,
        help="Capability subset by acronym or full name "
             "(same as run_inference.py --capabilities)",
    )
    parser.add_argument(
        "--group-source", default=None, metavar="PATH",
        help="Derive the clustering (linkage) from this annotations file instead "
             "of --annotations, while still merging demand values from "
             "--annotations. Use a z-scored consensus here to group capabilities "
             "free of per-capability scale/offset artefacts.",
    )
    parser.add_argument(
        "--cluster-names", default=None, metavar="PATH",
        help="JSON mapping of display names for merged clusters, keyed by the "
             '"+"-joined sorted member acronyms (e.g. {"CR+FP": "Instrumental '
             'Reasoning"}). Unmatched clusters fall back to joined member names.',
    )
    parser.add_argument(
        "--n-clusters", type=int, default=None,
        help="Target number of clusters. Inspect dendrogram first to choose.",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Distance threshold for cutting the dendrogram (alternative to "
             "--n-clusters; distance = 1 - Pearson r).",
    )
    parser.add_argument(
        "--output", default="figures/clustering/diag",
        help="Output path prefix for figures and reports",
    )
    parser.add_argument(
        "--merged-output", default=None,
        metavar="PATH",
        help="Path prefix for merged annotations CSV and cluster map JSON. "
             "Required to actually write merged files; "
             "omit to only plot the dendrogram.",
    )
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    show = not args.no_show

    if (args.n_clusters is not None) and (args.threshold is not None):
        parser.error("Specify only one of --n-clusters or --threshold, not both.")

    merge_requested = args.merged_output is not None
    cut_requested = args.n_clusters is not None or args.threshold is not None
    if merge_requested and not cut_requested:
        parser.error("--merged-output requires --n-clusters or --threshold.")

    # ---- Load ----
    abilities_df = load_abilities(args.abilities)
    short_names = dict(zip(abilities_df["Abilities"], abilities_df["Acronym"]))

    cap_filter = None
    if args.capabilities:
        cap_filter = resolve_capability_filter(args.capabilities, abilities_df)

    cluster_names = None
    if args.cluster_names:
        with open(args.cluster_names) as f:
            cluster_names = json.load(f)
        print(f"Loaded {len(cluster_names)} cluster display name(s) from {args.cluster_names}")

    print("Loading item set...")
    D, cap_cols, ann = load_item_set(
        args.annotations, args.results, cap_filter, abilities_df,
    )
    K = len(cap_cols)
    print(f"  {D.shape[0]} items, {K} capabilities")
    if args.results:
        print(f"  Filtered to items in: {', '.join(args.results)}")

    # ---- Correlation matrix ----
    if args.group_source:
        print(f"Computing grouping correlation from --group-source: {args.group_source}")
        D_group = load_group_source(
            args.group_source, ann, cap_cols, cap_filter, abilities_df,
        )
        corr = demand_correlation_matrix(D_group)
        print("  (linkage from group-source; merged demand values from --annotations)")
    else:
        print("Computing demand-profile correlation matrix...")
        corr = demand_correlation_matrix(D)

    # ---- Cluster ----
    labels, Z, cut_dist = cluster_capabilities(
        corr,
        n_clusters=args.n_clusters,
        threshold=args.threshold,
    )
    n_clusters_found = int(labels.max())

    # ---- Text report ----
    print(f"\n{'='*60}")
    print("DEMAND-PROFILE CORRELATION (Pearson r, full D columns)")
    print(f"{'='*60}")
    print(f"  {'':35}  " + "  ".join(f"{short_names.get(c,c):>5}" for c in cap_cols))
    for i, ci in enumerate(cap_cols):
        row = "  ".join(f"{corr[i,j]:>5.2f}" for j in range(K))
        print(f"  {ci:<35}  {row}")

    if cut_requested:
        print(f"\n{'='*60}")
        print(f"CLUSTERS  (n={n_clusters_found})")
        print(f"{'='*60}")

        # Merge demands for reporting even if not saving
        D_merged, cluster_col_names, cluster_members = merge_demands(
            D, cap_cols, labels, short_names=short_names, cluster_names=cluster_names,
        )

        for c in range(1, n_clusters_found + 1):
            members = [cap_cols[i] for i in np.where(labels == c)[0]]
            acronyms = [short_names.get(m, m) for m in members]
            print(f"\n  Cluster {c}: {' + '.join(acronyms)}")
            for m in members:
                cov = (D[:, cap_cols.index(m)] > 0).mean()
                print(f"    {m:<45} coverage={cov*100:.1f}%")

        # SV comparison
        sv_orig_abs = np.linalg.svd(D, compute_uv=False, full_matrices=False)
        sv_merg_abs = np.linalg.svd(D_merged, compute_uv=False, full_matrices=False)
        sv_orig_bin = sv_spectrum((D > 0).astype(float))
        sv_merg_bin = sv_spectrum((D_merged > 0).astype(float))

        print(f"\n{'='*60}")
        print("IDENTIFIABILITY: BEFORE vs AFTER MERGING")
        print(f"{'='*60}")
        print(f"  Min SV of D (absolute):  {sv_orig_abs[-1]:.4f}  ->  {sv_merg_abs[-1]:.4f}")
        ratio_orig = sv_orig_bin[0] / sv_orig_bin[1] if len(sv_orig_bin) > 1 else float("inf")
        ratio_merg = sv_merg_bin[0] / sv_merg_bin[1] if len(sv_merg_bin) > 1 else float("inf")
        print(f"  SV1/SV2 of is_on:        {ratio_orig:.2f}  ->  {ratio_merg:.2f}")
        print(f"  (lower SV1/SV2 = less dominant general factor)")

    else:
        D_merged = cluster_col_names = cluster_members = None

    # ---- Plots ----
    print(f"\nPlot 1: Dendrogram...")
    plot_dendrogram(
        Z, cap_cols, short_names, cut_dist,
        out.parent / f"{out.stem}_dendrogram.png", show,
    )

    print(f"Plot 2: Correlation heatmap...")
    plot_correlation_heatmap(
        corr, cap_cols, short_names,
        labels if cut_requested else None,
        out.parent / f"{out.stem}_correlation.png", show,
    )

    if cut_requested and D_merged is not None:
        print(f"Plot 3: SV comparison...")
        plot_sv_comparison(
            D, D_merged, cluster_col_names, short_names,
            out.parent / f"{out.stem}_sv_comparison.png", show,
        )

    # ---- Save merged annotations ----
    if merge_requested and D_merged is not None:
        merged_out = Path(args.merged_output)
        merged_out.parent.mkdir(parents=True, exist_ok=True)
        print(f"\nSaving merged annotations...")
        save_merged_annotations(
            ann, D_merged, cluster_col_names, cluster_members,
            short_names, merged_out,
        )

    print(f"\nOutputs written to {out.parent}/")
    if not cut_requested:
        print(
            "\nNext: inspect the dendrogram and choose a cut.\n"
            "Re-run with --n-clusters N (or --threshold T) and\n"
            "--merged-output Suitability/data/processed/annotations_clusteredN\n"
            "to produce a merged annotations file for run_inference.py."
        )
    print("Done.")


if __name__ == "__main__":
    main()
