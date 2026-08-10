#!/usr/bin/env python
"""
Re-fit the LLM agents JOINTLY with a single shared intercept — the production
configuration for AI capability fits.

Soft-min pooling is shift-equivariant, so with a *free per-agent* intercept an agent's
overall capability level slides unidentified against its own intercept. The profile
*shape* (contrasts between dimensions) stays identified, but the *level* does not, and
downstream suitability ranking degrades toward chance. Tying one intercept across all
agents removes that freedom and identifies each agent's level relative to the others,
which is exactly what between-agent ranking needs.

Each agent's posterior is extracted from the joint fit and saved in the single-agent
.nc format, so it drops straight into run_suitability.py and visualize_profiles.py.
Pass --also-independent to additionally fit the matched free-intercept baseline.

Usage:
    python -m Suitability.scripts.refit_shared_intercept_real \
        --agents gpt-4o-mini o4-mini gemini-3-flash-preview gemini-3.1-pro-preview \
                 gpt-5-nano gemini-2.5-flash \
        --tau 1.0 --mu-c 3.0 --sigma-c 0.8 \
        --output Suitability/data/results/llm_shared_tau1
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr
import arviz as az
import pytensor

# Disabling the C backend makes sampling considerably slower, but is the only way to
# run on a machine without a working C/BLAS toolchain (pytensor otherwise fails during
# compilation). Must be set before the model is built, hence before argparse: opt in
# with --no-cxx or PYTENSOR_NO_CXX=1.
if "--no-cxx" in sys.argv or os.environ.get("PYTENSOR_NO_CXX"):
    pytensor.config.cxx = ""

from Suitability.src.core.model import build_capability_model, build_population_model, fit_model


def load_joint_matrix(battery, results_dir, agents, dims):
    """Build the (N, J) score matrix over the union of items, with NaN for missing,
    and the aligned (J, K) demand matrix from the battery annotations."""
    # Normalise dataset_name (case/whitespace) when building the join key: the
    # annotation and results files disagree on capitalisation for some datasets
    # (e.g. Abstract_Narrative_Understanding), which would silently drop them.
    def _cid(df):
        ds = df["dataset_name"].astype(str).str.strip().str.lower()
        return ds + "_" + df["sample_id"].astype(str)

    ann = pd.read_csv(battery)
    ann["composite_id"] = _cid(ann)
    Dmap = ann.set_index("composite_id")[dims]

    cols = {}
    for a in agents:
        r = pd.read_csv(Path(results_dir) / f"{a}_results.csv")
        r = r.sort_values("score", na_position="last").drop_duplicates(
            subset=["dataset_name", "sample_id"], keep="first")
        r["composite_id"] = _cid(r)
        cols[a] = r.set_index("composite_id")["score"]

    Y = pd.DataFrame(cols).T                      # (N, J_union), agents x items
    items = [c for c in Y.columns if c in Dmap.index]
    Y = Y[items]
    D = Dmap.loc[items, dims].to_numpy(float)
    return Y, D


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--battery",
                   default="Suitability/data/processed/annotations_battery_8d.csv")
    p.add_argument("--results-dir", default="Suitability/data/raw")
    p.add_argument("--agents", nargs="+", required=True)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--mu-c", type=float, default=3.0)
    p.add_argument("--sigma-c", type=float, default=0.8)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--tune", type=int, default=1000)
    p.add_argument("--also-independent", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="also refit each agent alone (free intercept, matched prior) as a "
                        "diagnostic baseline, so the only difference is the intercept. Off "
                        "by default: it roughly doubles runtime and is not used downstream")
    p.add_argument("--output", default="Suitability/data/results/llm_shared_tau1")
    p.add_argument("--no-cxx", action="store_true",
                   help="Disable pytensor's C backend. Much slower, but required on "
                        "machines without a working C/BLAS toolchain. Equivalent to "
                        "setting PYTENSOR_NO_CXX=1")
    args = p.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    bat = pd.read_csv(args.battery)
    dims = [c for c in bat.columns if c not in ("dataset_name", "sample_id")]

    Y, D = load_joint_matrix(args.battery, args.results_dir, args.agents, dims)
    N, J = Y.shape
    n_obs = int(np.isfinite(Y.to_numpy(float)).sum())
    print(f"Joint matrix: {N} agents x {J} items, {n_obs} observed "
          f"({100*n_obs/(N*J):.1f}% complete)")
    print("Per-agent accuracy:")
    for a in args.agents:
        v = Y.loc[a].to_numpy(float)
        print(f"  {a:<26} {np.nanmean(v):.3f}  ({int(np.nansum(v))}/{int(np.isfinite(v).sum())})")

    pool = "add" if args.tau == 0 else "softmin"
    normalize = pool == "add"
    print(f"\nFitting joint shared-intercept model (pool={pool}, tau={args.tau}, "
          f"mu_c={args.mu_c}) ...", flush=True)
    model = build_population_model(
        Y_matrix=Y.to_numpy(float), D=D,
        participant_names=list(args.agents), capability_cols=dims,
        lam=1.0, mu_c=args.mu_c, sigma_c=args.sigma_c,
        alpha_prior=(0.0, 5.0), pool=pool, tau=args.tau, normalize=normalize,
        fix_kappa=True, pool_capabilities=False,
    )
    idata = fit_model(model, draws=args.draws, tune=args.tune, seed=0)

    # shared intercept posterior (the anchor itself)
    a_draws = idata.posterior["alpha"].values.ravel()
    print(f"\nShared intercept alpha: mean={a_draws.mean():.3f} "
          f"sd={a_draws.std():.3f}  [{np.percentile(a_draws,2.5):.3f}, "
          f"{np.percentile(a_draws,97.5):.3f}]")

    # save joint + per-agent single-agent .nc (so diagnose_posterior_collinearity works)
    az.to_netcdf(idata, f"{out}_population.nc")
    c = idata.posterior["c"].transpose("participant", "chain", "draw", "capability")
    for a in args.agents:
        ca = c.sel(participant=a).values                      # (chain, draw, K)
        ds = xr.Dataset({"c": xr.DataArray(
            ca, dims=["chain", "draw", "c_dim_0"],
            coords={"c_dim_0": np.arange(len(dims))})})
        az.InferenceData(posterior=ds).to_netcdf(f"{out}_{a}.nc")
        json.dump({"capability_cols": dims, "agent_name": a},
                  open(f"{out}_{a}_meta.json", "w"), indent=2)
    print(f"\nSaved joint -> {out}_population.nc and per-agent -> {out}_<agent>.nc")

    # matched independent baseline: same data/prior/pooling, free per-agent intercept
    if args.also_independent:
        indep_base = out.parent / f"{out.name}_indep"
        print(f"\nRefitting independent baseline (free intercept, matched prior) "
              f"-> {indep_base}_<agent>.nc", flush=True)
        Yf = Y.to_numpy(float)
        for n, a in enumerate(args.agents):
            yv = Yf[n]
            ok = np.isfinite(yv)
            model_i = build_capability_model(
                Y=yv[ok].astype(int), D=D[ok], lam=1.0,
                mu_c=args.mu_c, sigma_c=args.sigma_c, alpha_prior=(0.0, 5.0),
                pool=pool, tau=args.tau, normalize=normalize, fix_kappa=True,
            )
            idata_i = fit_model(model_i, draws=args.draws, tune=args.tune, seed=n)
            ci = idata_i.posterior["c"].transpose("chain", "draw", "c_dim_0").values
            ds_i = xr.Dataset({"c": xr.DataArray(
                ci, dims=["chain", "draw", "c_dim_0"],
                coords={"c_dim_0": np.arange(len(dims))})})
            az.InferenceData(posterior=ds_i).to_netcdf(f"{indep_base}_{a}.nc")
            json.dump({"capability_cols": dims, "agent_name": a},
                      open(f"{indep_base}_{a}_meta.json", "w"), indent=2)
            print(f"    indep {a} ({n + 1}/{len(args.agents)})", flush=True)

    print("\nNext: score these profiles against an ability matrix, e.g.")
    print(f"  python -m Suitability.scripts.run_suitability "
          f"--agents {' '.join(args.agents)} --idata-base {out} "
          f"--cluster-map {Path(args.battery).with_name(Path(args.battery).stem + '_cluster_map.json')} "
          f"--ability-matrix Suitability/data/processed/ability_matrix_combined.csv")
    print("DONE")


if __name__ == "__main__":
    main()
