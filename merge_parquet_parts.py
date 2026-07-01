#!/usr/bin/env python3
"""
merge_parquet_parts.py
----------------------
Concatenate partial parquet files produced by parallel format_to_parquet.py
workers into final normalized tables.
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import yaml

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

    print(f"Starting merge for {args.output}...")
    base, ext = os.path.splitext(args.output)

    # 1. Merge Epochs first to build the global epoch mapping
    epoch_out = f"{base}_epoch.parquet"
    print(f"Merging epoch tables...")
    epoch_dfs = []
    for i in range(args.n_workers):
        p = f"{base}.part{i:03d}_epoch{ext}"
        if os.path.exists(p):
            df = pd.read_parquet(p, engine="pyarrow")
            df["_worker_idx"] = i
            epoch_dfs.append(df)

    worker_epoch_maps = {}
    if epoch_dfs:
        all_epochs = pd.concat(epoch_dfs, ignore_index=True)
        epoch_cols = ["bjd", "obs_x", "obs_y", "obs_z"]
        global_epochs = all_epochs[epoch_cols].drop_duplicates().reset_index(drop=True)
        global_epochs.index.name = "epoch_id"
        global_epochs = global_epochs.reset_index()

        # Build mapping from local (worker, old_epoch_id) to global epoch_id
        merged_epochs = all_epochs.merge(global_epochs, on=epoch_cols, suffixes=("_old", ""))
        for w_idx, group in merged_epochs.groupby("_worker_idx"):
            worker_epoch_maps[int(w_idx)] = dict(zip(group["epoch_id_old"], group["epoch_id"]))

        # Drop the internal column and write the final merged epoch table
        global_epochs.to_parquet(epoch_out, engine="pyarrow")
        print(f"  Merged epoch table written to {epoch_out} ({len(global_epochs):,} epochs)")
    else:
        print("  No epoch parts found.")

    # 2. Merge Observations, applying the global epoch mapping
    obs_out = f"{base}_obs.parquet"
    print(f"Merging observation tables...")
    
    import gc
    import pyarrow as pa
    import pyarrow.parquet as pq
    
    obs_writer = None
    has_obs_parts = False
    
    for i in range(args.n_workers):
        p = f"{base}.part{i:03d}_obs{ext}"
        if os.path.exists(p):
            print(f"  Processing observations part {i:03d}...")
            df = pd.read_parquet(p, engine="pyarrow")
            
            # Map the epoch IDs to global IDs
            if i in worker_epoch_maps:
                df["epoch_id"] = df["epoch_id"].map(worker_epoch_maps[i])
                try:
                    df["epoch_id"] = df["epoch_id"].astype(np.int64)
                except Exception as e:
                    print(f"Warning: Failed to cast epoch_id to int: {e}")
            
            # Convert to PyArrow Table for streaming write
            table = pa.Table.from_pandas(df, preserve_index=False)
            has_obs_parts = True
            
            if obs_writer is None:
                obs_writer = pq.ParquetWriter(obs_out, table.schema)
                
            obs_writer.write_table(table)
            
            # Bounded memory cleanup
            del df
            del table
            gc.collect()

    if obs_writer:
        obs_writer.close()
        print(f"  Merged observations table written to {obs_out}")
    elif not has_obs_parts:
        print("  No observation parts found.")

    # 3. Merge Metadata table
    meta_out = f"{base}_meta.parquet"
    print(f"Merging metadata tables...")
    meta_dfs = []
    for i in range(args.n_workers):
        p = f"{base}.part{i:03d}_meta{ext}"
        if os.path.exists(p):
            meta_dfs.append(pd.read_parquet(p, engine="pyarrow"))

    if meta_dfs:
        final_meta = pd.concat(meta_dfs, ignore_index=True)
        final_meta.to_parquet(meta_out, engine="pyarrow")
        print(f"  Merged metadata table written to {meta_out} ({len(final_meta):,} rows)")
    else:
        print("  No metadata parts found.")

    # 4. Merge Manifests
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
