#!/usr/bin/env python
"""
Generate suitability score plots across all domain-specific ability matrices.

Loads the inference results once and iterates through all domain matrices, using the
production scoring configuration (see Suitability/README.md §3). For ad-hoc runs over a
single matrix, use run_suitability.py instead.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from Suitability.src.core.model import collect_capability_means
from Suitability.src.core.visualization import plot_suitability_scores
from Suitability.src.utils.io import load_abilities, load_tasks, load_ability_matrix, load_agent_idata
from Suitability.src.pipeline.suitability import score_all_tasks
from Suitability.scripts.run_suitability import parse_cluster_expansion, expand_agent_idata

# Configuration
AGENTS = [
    "gpt-4o-mini", "o4-mini", "gemini-2.5-flash",
    "gemini-3-flash-preview", "gemini-3.1-pro-preview", "gpt-5-nano",
]
# Production fits: soft-min tau=1, shared intercept across agents
MODELS = {
    "shared_tau1": "Suitability/data/results/llm_shared_tau1",
}
# Production scoring parameters (README §3). kappa affects interval width only, so a
# fixed value is used here rather than the empirical per-task kappa_t.
POWER = 0.0
SHARPNESS = 1.0
KAPPA = 500.0
DOMAINS = {
    "AOP": "Admin, Org & Planning",
    "CMH": "Customer Service, Marketing & HR",
    "HSC": "Hospitality, Sales & Client Care",
    "MMR": "Manufacture, Maintenance & Repair",
    "NDP": "Numerical, Data & Programming",
    "WL": "Warehouse & Logistics",
}
REPO_ROOT = Path(__file__).parent.parent
DOMAIN_MATRIX_PATTERN = str(
    REPO_ROOT / "data" / "processed" / "ability_matrix_combined_domain_{}.csv"
)

CLUSTER_MAP = REPO_ROOT / "data" / "processed" / "annotations_battery_8d_cluster_map.json"

LABEL_MAP = {
    "gpt-4o-mini": "GPT-4o-mini",
    "gpt-5-nano": "GPT-5-nano",
    "o4-mini": "o4-mini",
    "gemini-2.5-flash": "Gemini-2.5-flash",
    "gemini-3-flash-preview": "Gemini-3-flash",
    "gemini-3.1-pro-preview": "Gemini-3.1-pro",
}


def load_and_expand(idata_base, abilities_df, demand_df):
    """Load the agents' profiles and, if they were fitted on clustered capabilities,
    expand each cluster's posterior to its constituent canonical capabilities.

    Returns (agent_idata, scoring_cols), or (None, None) if no profiles were found.
    """
    agent_idata, model_capability_cols = load_agent_idata(idata_base, AGENTS)
    if not agent_idata:
        return None, None

    scoring_cols = model_capability_cols or list(abilities_df["Abilities"])
    if any(c not in set(abilities_df["Abilities"]) for c in scoring_cols):
        with open(CLUSTER_MAP) as f:
            cluster_map = json.load(f)
        expanded_cols, expansion_map = parse_cluster_expansion(
            scoring_cols, demand_df, cluster_map
        )
        agent_idata = expand_agent_idata(
            agent_idata, scoring_cols, expansion_map, expanded_cols
        )
        scoring_cols = expanded_cols
    return agent_idata, scoring_cols


def main():
    print("Loading config...")
    abilities_df = load_abilities(REPO_ROOT / "config" / "abilities.csv")
    tasks_df = load_tasks(REPO_ROOT / "config" / "tasks.csv")
    capability_cols = list(abilities_df["Abilities"])

    # Load all domain matrices
    print("Loading domain ability matrices...")
    domain_matrices = {}
    for acronym, name in DOMAINS.items():
        path = DOMAIN_MATRIX_PATTERN.format(acronym)
        if Path(path).exists():
            domain_matrices[acronym] = load_ability_matrix(
                path, tasks_df, abilities_df, use_short_names=True
            )
            print(f"  - {acronym}: {name} ({domain_matrices[acronym].shape})")
        else:
            print(f"  - WARNING: {path} not found, skipping")

    # Process each model
    for model_name, idata_base in MODELS.items():
        print(f"\n{'='*60}")
        print(f"Loading model: {model_name} ({idata_base})")
        print(f"{'='*60}")

        agent_idata, scoring_cols = load_and_expand(
            idata_base, abilities_df, next(iter(domain_matrices.values()))
        )
        if not agent_idata:
            print(f"  ERROR: No data for {AGENTS}, skipping")
            continue
        print(f"  Loaded {list(agent_idata)}; scoring over {len(scoring_cols)} capabilities")

        # Generate suitability for each domain
        for acronym, demand_df in domain_matrices.items():
            domain_name = DOMAINS[acronym]
            print(f"\n  Computing suitability for domain: {acronym} ({domain_name})")

            try:
                mean_df, ci_lo_df, ci_hi_df, samples = score_all_tasks(
                    agent_idata=agent_idata,
                    capability_cols=scoring_cols,
                    demand_df=demand_df,
                    draws_cap=2000,
                    use_ratio=True,
                    weight_uncertainty="dirichlet",
                    kappa=KAPPA,
                    power_param=POWER,
                    demand_sharpness=SHARPNESS,
                    seed=123,
                )

                output_path = f"figures/suitability_{model_name}_{acronym}.png"
                plot_suitability_scores(
                    mean_df,
                    ci_lo_df,
                    ci_hi_df,
                    title=f"Agent Suitability ({model_name}) - {domain_name}",
                    save_path=output_path,
                    label_map=LABEL_MAP,
                )
                plt.close("all")

                print(f"    Scores: {mean_df.min().min():.2f} - {mean_df.max().max():.2f}")

            except Exception as e:
                print(f"    ERROR: {e}")

        # Free memory
        del agent_idata

    # Generate a comparison summary plot across domains for each model
    print(f"\n{'='*60}")
    print("Generating domain comparison summary plots...")
    print(f"{'='*60}")

    for model_name, idata_base in MODELS.items():
        print(f"\nLoading model: {model_name}")
        agent_idata, scoring_cols = load_and_expand(
            idata_base, abilities_df, next(iter(domain_matrices.values()))
        )
        if not agent_idata:
            continue

        # Collect mean suitability per domain
        domain_means = {}
        domain_ci_lo = {}
        domain_ci_hi = {}

        for acronym, demand_df in domain_matrices.items():
            try:
                mean_df, ci_lo_df, ci_hi_df, _ = score_all_tasks(
                    agent_idata=agent_idata,
                    capability_cols=scoring_cols,
                    demand_df=demand_df,
                    draws_cap=2000,
                    use_ratio=True,
                    weight_uncertainty="dirichlet",
                    kappa=KAPPA,
                    power_param=POWER,
                    demand_sharpness=SHARPNESS,
                    seed=123,
                )
                domain_means[acronym] = mean_df.mean(axis=1).mean()
                domain_ci_lo[acronym] = ci_lo_df.mean(axis=1).mean()
                domain_ci_hi[acronym] = ci_hi_df.mean(axis=1).mean()
            except Exception as e:
                print(f"  ERROR for {acronym}: {e}")

        del agent_idata

        if not domain_means:
            continue

        # Plot domain comparison
        fig, ax = plt.subplots(figsize=(10, 5))
        domains_sorted = sorted(domain_means.keys(), key=lambda d: domain_means[d], reverse=True)
        x = np.arange(len(domains_sorted))
        means = [domain_means[d] for d in domains_sorted]
        lo = [domain_ci_lo[d] for d in domains_sorted]
        hi = [domain_ci_hi[d] for d in domains_sorted]
        err_lo = [m - l for m, l in zip(means, lo)]
        err_hi = [h - m for m, h in zip(means, hi)]
        labels = [f"{d}\n{DOMAINS[d]}" for d in domains_sorted]

        ax.barh(x, means, xerr=[err_lo, err_hi], capsize=4, color="steelblue", alpha=0.8)
        ax.set_yticks(x)
        ax.set_yticklabels(labels, fontsize=10)
        ax.set_xlabel("Mean Suitability Score (across tasks)")
        ax.set_title(
            f"Mean Domain Suitability ({model_name})",
            fontsize=14,
            weight="bold",
        )
        ax.grid(alpha=0.3, axis="x")
        ax.invert_yaxis()
        plt.tight_layout()

        output_path = f"figures/domain_comparison_{model_name}.png"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved domain comparison: {output_path}")
        plt.close("all")

    print("\nDone!")


if __name__ == "__main__":
    main()
