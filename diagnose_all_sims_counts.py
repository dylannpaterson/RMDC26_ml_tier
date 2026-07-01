#!/usr/bin/env python3
import os
import glob
import h5py
import yaml
import pandas as pd

def main():
    config_path = "ml_sims.yaml"
    if not os.path.exists(config_path):
        print(f"Error: Config file '{config_path}' not found in current directory.")
        return

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    sims = config.get("simulations", [])
    if not sims:
        print("Error: No simulations found in config.")
        return

    results = []

    print("==========================================================")
    print("Beginning Multi-Simulation Dataset Audit")
    print("==========================================================")

    for s in sims:
        sim_name = s.get("name")
        lc_dir = s.get("dir")
        hdf5_paths = s.get("hdf5", [])

        print(f"\nAuditing simulation: {sim_name}...")

        # 1. Load HDF5 Metadata Keys
        hdf5_keys = set()
        hdf5_rows_total = 0
        
        for hdf5_path in hdf5_paths:
            if not os.path.exists(hdf5_path):
                print(f"  [Warning] HDF5 file not found: {hdf5_path}")
                continue
                
            try:
                with h5py.File(hdf5_path, "r") as f:
                    main_key = None
                    for k in ['Event', 'Events', sim_name]:
                        if k in f:
                            main_key = k
                            break
                    if main_key is None:
                        main_key = list(f.keys())[0]
                        
                    data = f[main_key][:]
                    df = pd.DataFrame(data)
                    hdf5_rows_total += len(df)
                    
                    id_cols = [c for c in ['SubRun', 'Field', 'EventID'] if c in df.columns]
                    if len(id_cols) == 3:
                        keys = set(zip(
                            df['SubRun'].astype(int), 
                            df['Field'].astype(int), 
                            df['EventID'].astype(int)
                        ))
                        hdf5_keys.update(keys)
            except Exception as e:
                print(f"  [Error] Failed to read HDF5 {hdf5_path}: {e}")

        print(f"  Total rows in HDF5: {hdf5_rows_total:,}")
        print(f"  Unique event keys in HDF5: {len(hdf5_keys):,}")

        # 2. Load disk .lc files
        lc_keys = set()
        lc_files_found = 0
        
        if not os.path.exists(lc_dir):
            print(f"  [Warning] Lightcurve directory not found: {lc_dir}")
        else:
            lc_pattern = os.path.join(lc_dir, "**", "*.lc")
            lc_files = glob.glob(lc_pattern, recursive=True)
            lc_files_found = len(lc_files)
            
            for p in lc_files:
                base = os.path.basename(p)
                # Extract numbers from filename (e.g. "GULLS_1_2_1001.lc")
                parts = []
                for term in base.replace(".lc", "").split("_"):
                    try:
                        parts.append(int(term))
                    except ValueError:
                        pass
                
                # The last 3 numbers are SubRun, Field, EventID
                if len(parts) >= 3:
                    lc_keys.add((parts[-3], parts[-2], parts[-1]))

        print(f"  Total .lc files on disk: {lc_files_found:,}")
        print(f"  Unique event keys parsed from filenames: {len(lc_keys):,}")

        # 3. Compute Intersection / Outer Joins
        both = len(hdf5_keys.intersection(lc_keys))
        only_hdf5 = len(hdf5_keys - lc_keys)
        only_disk = len(lc_keys - hdf5_keys)

        print(f"  Overlap (both HDF5 and Disk) : {both:,}")
        print(f"  Only in HDF5 (missing on disk): {only_hdf5:,}")
        print(f"  Only on Disk (missing in HDF5): {only_disk:,}")

        results.append({
            "Simulation": sim_name,
            "HDF5 Rows": hdf5_rows_total,
            "Disk LC Files": lc_files_found,
            "Matched (Both)": both,
            "Missing on Disk": only_hdf5,
            "Extra on Disk": only_disk
        })

    print("\n==========================================================")
    print("FINAL SUMMARY TABLE")
    print("==========================================================")
    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False))
    print("==========================================================")
    print("Audit Complete.")

if __name__ == "__main__":
    main()
