#!/usr/bin/env python
"""
Compute suitability scores for agents across tasks.

This script computes how suitable each agent is for different tasks based
on their inferred capability profiles and task demand profiles.

Usage:
    python -m Suitability.scripts.run_suitability \
        --agents gpt-4o-mini o4-mini \
        --idata-base Suitability/data/results/llm_shared_tau1 \
        --cluster-map Suitability/data/processed/annotations_battery_8d_cluster_map.json \
        --ability-matrix Suitability/data/processed/ability_matrix_combined.csv \
        --output figures/suitability_scores.png

The defaults are the production ("neutral") configuration: p=0 (geometric mean),
sharpness=1 (raw measured importance weights), no column normalisation, empirical
per-task weight uncertainty kappa_t ~ n_t, and log-capability reporting.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import xarray as xr
import arviz as az

from Suitability.src.core.capabilities import standardize_capability_names, validate_capability_alignment
from Suitability.src.core.model import collect_capability_means
from Suitability.src.core.visualization import plot_radar_capabilities, plot_suitability_scores
from Suitability.src.utils.io import load_abilities, load_tasks, load_ability_matrix, load_agent_idata
from Suitability.src.pipeline.suitability import score_all_tasks
from Suitability.src.pipeline.questionnaire import (
    load_questionnaire_data,
    apply_quality_control,
    task_attempter_counts,
)

REPO_ROOT = Path(__file__).parent.parent


def parse_cluster_expansion(scoring_cols, demand_df, cluster_map=None):
    """
    Build expansion from cluster capability names to their canonical constituents.

    Uses cluster_map (loaded from *_cluster_map.json) when provided — required when
    cluster capabilities have been renamed to clean names (e.g. "Social Cognition")
    that no longer embed constituent names as "/"-separated tokens.

    Falls back to "/" splitting for backwards compatibility with compound-name CSVs.

    Returns:
        expanded_cols: ordered list of canonical capability names that exist in demand_df
        expansion_map: dict mapping each scoring col to its list of canonical constituent names
    """
    expanded_cols = []
    expansion_map = {}
    demand_col_set = set(demand_df.columns)

    for col in scoring_cols:
        if cluster_map and col in cluster_map:
            constituents = cluster_map[col]["members"]
        elif "/" in col:
            constituents = [c.strip() for c in col.split("/")]
        else:
            constituents = [col]

        found = [c for c in constituents if c in demand_col_set]
        if not found:
            print(f"  WARNING: Cluster '{col}' has no matching columns in ability matrix — skipping")
            continue
        expansion_map[col] = found
        for c in found:
            if c not in expanded_cols:
                expanded_cols.append(c)

    return expanded_cols, expansion_map


def expand_agent_idata(agent_idata, scoring_cols, expansion_map, expanded_cols):
    """
    Broadcast each cluster's posterior samples to all its constituent capability columns.

    Returns a new agent_idata dict with InferenceData objects whose 'c' posterior has
    canonical capability dimensions (expanded_cols) instead of compound cluster names.
    """
    # For each canonical col, find which cluster it came from and its index in scoring_cols
    cluster_index = {col: i for i, col in enumerate(scoring_cols)}
    col_to_cluster = {}
    for cluster, constituents in expansion_map.items():
        for c in constituents:
            col_to_cluster[c] = cluster

    indices = [cluster_index[col_to_cluster[c]] for c in expanded_cols]

    expanded = {}
    for agent, idata in agent_idata.items():
        c_orig = idata.posterior["c"]
        cap_dim = [d for d in c_orig.dims if d not in ["chain", "draw"]][0]

        c_values = c_orig.values[:, :, indices]  # (chain, draw, n_expanded)
        c_new = xr.DataArray(
            c_values,
            dims=["chain", "draw", cap_dim],
            coords={"chain": c_orig.coords["chain"], "draw": c_orig.coords["draw"],
                    cap_dim: expanded_cols},
        )
        # Build a fresh posterior Dataset containing only the new c.
        # We cannot reuse idata.posterior.assign() because other variables (e.g. kappa)
        # share the same capability dimension at the original size, causing a silent no-op.
        new_posterior = xr.Dataset({"c": c_new})
        expanded[agent] = az.InferenceData(posterior=new_posterior)

    return expanded


def resolve_kappa(kappa_arg, tasks_df, task_index, companies_path, online_path, domain=0):
    """
    Resolve --kappa into either a scalar or an empirical per-task Series.

    ``--kappa nt`` derives kappa_t from the number of questionnaire respondents who
    attempted each task, so tasks rated by fewer people get wider weight-uncertainty
    intervals. kappa only sets interval width, never the ranking. Missing tasks fall
    back to the median count; a floor of 1 keeps the Dirichlet well-defined.
    """
    if str(kappa_arg).lower() != "nt":
        return float(kappa_arg)

    df, tasks_full, _, _ = load_questionnaire_data(
        companies_path=companies_path,
        online_path=online_path,
        tasks_path=str(REPO_ROOT / "config" / "tasks.csv"),
        abilities_path=str(REPO_ROOT / "config" / "abilities.csv"),
        domains_path=str(REPO_ROOT / "config" / "domains.csv"),
    )
    df_qc = apply_quality_control(df)
    counts = task_attempter_counts(df_qc, tasks_full, source="combined", domain=domain)
    kt = counts.reindex(task_index).astype(float)
    kt = kt.fillna(kt.median() if kt.notna().any() else 500.0).clip(lower=1.0)
    return kt


def main():
    parser = argparse.ArgumentParser(description="Compute suitability scores")
    parser.add_argument(
        "--agents",
        nargs="+",
        required=True,
        help="List of agent names to include",
    )
    parser.add_argument(
        "--idata-base",
        required=True,
        help="Base path for inference data files",
    )
    parser.add_argument(
        "--abilities",
        default=REPO_ROOT / "config" / "abilities.csv",
        help="Path to abilities definition file",
    )
    parser.add_argument(
        "--tasks",
        default=REPO_ROOT / "config" / "tasks.csv",
        help="Path to tasks definition file",
    )
    parser.add_argument(
        "--ability-matrix",
        required=True,
        help="Path to ability matrix CSV (task x ability demands)",
    )
    parser.add_argument(
        "--cluster-map",
        default=None,
        metavar="JSON",
        help="Path to cluster map JSON (e.g. annotations_battery_8d_cluster_map.json). "
             "Required when the model was fitted on renamed cluster capabilities so the "
             "suitability pipeline can expand each cluster to its canonical constituents.",
    )
    parser.add_argument(
        "--output",
        default=REPO_ROOT / "data" / "results" / "figures" / "suitability_scores.png",
        help="Output path for suitability plot",
    )
    parser.add_argument(
        "--radar-output",
        default=REPO_ROOT / "data" / "results" / "figures" / "capability_radar.png",
        help="Output path for radar plot",
    )
    parser.add_argument(
        "--power",
        type=float,
        default=0.0,
        help="Compensability power for aggregation (default 0 = geometric mean, the "
             "scale-appropriate neutral midpoint for ratio-scale theta; requires --use-ratio)",
    )
    parser.add_argument(
        "--kappa",
        default="nt",
        help="Dirichlet concentration for weight uncertainty: 'nt' (default) = empirical "
             "kappa_t ~ n_t attempter counts, or a float for a fixed global value. Sets "
             "interval width only; does not affect the ranking",
    )
    parser.add_argument(
        "--companies-data",
        default=REPO_ROOT / "data" / "raw" / "company_data.csv",
        help="Questionnaire company data, used only to derive --kappa nt",
    )
    parser.add_argument(
        "--online-data",
        default=REPO_ROOT / "data" / "raw" / "online_data.csv",
        help="Questionnaire online data, used only to derive --kappa nt",
    )
    parser.add_argument(
        "--sharpness",
        type=float,
        default=1.0,
        help="Demand sharpness parameter (default 1 = raw measured importance weights, no "
             "sharpening)",
    )
    parser.add_argument(
        "--column-normalize",
        action="store_true",
        help="Min-max normalise each capability column across tasks before computing "
             "demand weights. Not needed with the selection-weighted ability matrices "
             "produced by build_ability_matrix",
    )
    parser.add_argument(
        "--use-ratio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use ratio-scale capabilities theta = exp(c) (default on; required for power <= 0)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display plots interactively (just save to file)",
    )
    parser.add_argument(
        "--portrait",
        action="store_true",
        help="Render suitability plot in portrait orientation (tasks on y-axis)",
    )
    parser.add_argument(
        "--log-suitability",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Plot suitability on the log-capability (c) scale (default on; equalises the "
             "multiplicative error bars). Pass --no-log-suitability for linear theta.",
    )

    args = parser.parse_args()

    if args.power <= 0 and not args.use_ratio:
        print("ERROR: --power <= 0 requires ratio-scale capabilities; drop --no-use-ratio")
        sys.exit(1)

    print("Loading data...")
    abilities_df = load_abilities(args.abilities)
    tasks_df = load_tasks(args.tasks)
    demand_df = load_ability_matrix(args.ability_matrix, tasks_df, abilities_df, use_short_names=True)

    capability_cols = list(abilities_df["Abilities"])

    print(f"  - {len(abilities_df)} abilities")
    print(f"  - {len(tasks_df)} tasks")
    print(f"  - Agents: {args.agents}")

    print("\nLoading inference data...")
    agent_idata, model_capability_cols = load_agent_idata(args.idata_base, args.agents)

    if not agent_idata:
        print("ERROR: No inference data found for specified agents")
        sys.exit(1)

    print(f"  - Loaded data for {list(agent_idata.keys())}")

    # model_capability_cols is the subset actually inferred (may be < 18)
    # fall back to all 18 only if no metadata was found
    scoring_cols = model_capability_cols if model_capability_cols else capability_cols
    print(f"  - Scoring over {len(scoring_cols)} capabilities")

    # If the model was fitted on clustered annotations, compound capability names won't appear
    # in the ability matrix. Expand each cluster by broadcasting its posterior samples to all
    # constituent canonical capabilities (preserves task differentiation).
    reference_abilities = set(abilities_df["Abilities"])
    is_clustered = any(c not in reference_abilities for c in scoring_cols)
    if is_clustered:
        print("\nDetected clustered capability model — expanding clusters to canonical constituents...")
        cluster_map = None
        if args.cluster_map:
            with open(args.cluster_map) as f:
                cluster_map = json.load(f)
            print(f"  - Loaded cluster map from {args.cluster_map}")
        expanded_cols, expansion_map = parse_cluster_expansion(scoring_cols, demand_df, cluster_map)
        missing_entirely = [c for c in scoring_cols if c not in expansion_map]
        if missing_entirely:
            print(f"  ERROR: {len(missing_entirely)} cluster(s) could not be matched to the ability matrix.")
            print(f"  Pass --cluster-map to provide the constituent mapping, e.g.:")
            print(f"    --cluster-map Suitability/data/processed/annotations_battery_8d_cluster_map.json")
            for c in missing_entirely:
                print(f"    - {c}")
            sys.exit(1)
        agent_idata = expand_agent_idata(agent_idata, scoring_cols, expansion_map, expanded_cols)
        scoring_cols = expanded_cols
        print(f"  - Expanded to {len(scoring_cols)} canonical capabilities")
        for orig, constituents in expansion_map.items():
            if constituents != [orig]:
                print(f"    {orig!r} -> {constituents}")

    # Display-name mapping for known agents
    label_map = {
        "strong_generalist":    "Strong Generalist",
        "weak_generalist":      "Weak Generalist",
        "social_specialist":    "Social Specialist",
        "strategic_specialist": "Strategic Specialist",
        "physical_specialist":  "Physical Specialist",
        "gpt-4o-mini":          "GPT-4o-mini",
        "gpt-5-nano":           "GPT-5-nano",
        "o4-mini":              "o4-mini",
        "gemini-2.5-flash":       "Gemini-2.5-flash",
        "gemini-3-flash-preview": "Gemini-3-flash",
        "gemini-3.1-pro-preview": "Gemini-3.1-pro",
    }

    # Extract capability means (model_capability_cols from metadata, capability_cols for display)
    capability_df = collect_capability_means(
        agent_idata,
        scoring_cols,
        capability_cols,
    )

    # Generate radar plot (log scale by default)
    print("\nGenerating capability radar plot...")
    plot_radar_capabilities(
        capability_df,
        capability_info=abilities_df,
        overlay=True,
        title="Agent Capability Profiles (log scale)",
        save_path=args.radar_output,
        use_theta=False,
        label_map=label_map,
        show=not args.no_show,
    )

    # Weight-uncertainty concentration: scalar, or empirical kappa_t ~ n_t
    kappa = resolve_kappa(
        args.kappa, tasks_df, demand_df.index,
        args.companies_data, args.online_data,
    )
    if isinstance(kappa, pd.Series):
        print(f"\nEmpirical weight uncertainty: kappa_t ~ n_t "
              f"(median {kappa.median():.0f}, range {kappa.min():.0f}-{kappa.max():.0f})")

    # Compute suitability scores using only the inferred capability subset.
    # demand_weights are re-normalized over the subset automatically.
    print("\nComputing suitability scores...")
    mean_df, ci_lo_df, ci_hi_df, samples = score_all_tasks(
        agent_idata=agent_idata,
        capability_cols=scoring_cols,
        demand_df=demand_df,
        draws_cap=2000,
        use_ratio=args.use_ratio,
        weight_uncertainty="dirichlet",
        kappa=kappa,
        power_param=args.power,
        demand_sharpness=args.sharpness,
        column_normalize=args.column_normalize,
        seed=123,
    )

    # Generate suitability plot
    print("\nGenerating suitability scores plot...")
    plot_suitability_scores(
        mean_df,
        ci_lo_df,
        ci_hi_df,
        title="Agent Suitability Scores by Task",
        label_map=label_map,
        portrait=args.portrait,
        save_path=args.output,
        show=not args.no_show,
        log_scale=args.log_suitability,
    )

    # Print summary
    print("\nSuitability Score Summary:")
    print(mean_df.round(2).to_string())

    print("\nDone!")


if __name__ == "__main__":
    main()
