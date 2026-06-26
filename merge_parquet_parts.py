#!/usr/bin/env python3
"""
merge_parquet_parts.py
----------------------
Concatenate partial parquet files produced by parallel format_to_parquet.py
workers into final normalized tables.

Usage
-----
    python merge_parquet_parts.py \\
        --output RMDC26_ML_Data.parquet \\
        --n-workers 16
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import yaml

def merge_table(base_name, suffix, n_workers, output_path):
    """Merge partials for a specific table (obs, meta, or epoch)."""
    base, ext = os.path.splitext(base_name)
    # The format we used in format_to_parquet.py: {base}.part{idx}_{suffix}{ext}
    part_paths = [f"{base}.part{i:03d}_{suffix}{ext}" for i in range(n_workers)]
    
    existing_parts = [p for p in part_paths if os.path.exists(p)]
    if not existing_parts:
        print(f"  No parts found for {suffix} table. Skipping.")
        return None

    print(f"  Merging {len(existing_parts)} parts into {output_path}...")
    dfs = [pd.read_parquet(p, engine="pyarrow") for p in existing_parts]
    final_df = pd.concat(dfs, ignore_index=True)
    
    # For epochs, we need to ensure global uniqueness across workers 
    # just in case there was overlap or different local IDs.
    if suffix == "epoch":
        # Drop duplicates based on the data (BJD, etc) and reset IDs
        epoch_cols = ["bjd", "obs_x", "obs_y", "obs_z"]
        final_df = final_df.drop_duplicates(subset=epoch_cols).reset_index(drop=True)
        final_df.index.name = "epoch_id"
        final_df = final_df.reset_index()

    final_df.to_parquet(output_path, engine="pyarrow")
    return final_df

def main():
    parser = argparse.ArgumentParser(description="Merge Triple-Table Parquet outputs.")
    parser.add_argument("--config", default=None, help="Path to YAML config.")
    parser.add_argument("--output", default=None, help="Final output base path.")
    parser.add_argument("--n-workers", type=int, required=True, help="Number of workers used.")
    args = parser.parse_args()

    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            yaml_cfg = yaml.safe_load(f)
        if args.output is None:
            args.output = yaml_cfg.get('output')

    if not args.output:
        print("Error: Output path must be provided via --output or YAML.")
        sys.exit(1)

    # 1. Merge the three tables
    print(f"Starting merge for {args.output}...")
    
    # Observations
    obs_out = f"{os.path.splitext(args.output)[0]}_obs.parquet"
    merge_table(args.output, "obs", args.n_workers, obs_out)
    
    # Metadata
    meta_out = f"{os.path.splitext(args.output)[0]}_meta.parquet"
    merge_table(args.output, "meta", args.n_workers, meta_out)
    
    # Epochs
    epoch_out = f"{os.path.splitext(args.output)[0]}_epoch.parquet"
    merge_table(args.output, "epoch", args.n_workers, epoch_out)

    # 2. Merge Manifests
    base, _ = os.path.splitext(args.output)
    manifest_paths = [f"{base}.part{i:03d}_name_manifest.csv" for i in range(args.n_workers)]
    existing_manifests = [mp for mp in manifest_paths if os.path.exists(mp)]
    
    if existing_manifests:
        print(f"Merging {len(existing_manifests)} manifests...")
        manifests = [pd.read_csv(mp) for mp in existing_manifests]
        merged_manifest = pd.concat(manifests, ignore_index=True)
        manifest_out = f"{base}_name_manifest.csv"
        merged_manifest.to_csv(manifest_out, index=False)
        print(f"Merged manifest written to {manifest_out}")

    print("\nAll tables merged successfully.")

if __name__ == "__main__":
    main()
