import pandas as pd
import glob
import os

hdf5_path = "/fs/project/gaudi.1/RMDC26/ML_Sims/RMDC26_CPSQ610100_ML/analysis/RMDC26_CPSQ610100_ML.out.hdf5"
lc_dir = "/fs/project/gaudi.1/RMDC26/ML_Sims/RMDC26_CPSQ610100_ML/lc"
raw_dir = "/fs/project/gaudi.1/RMDC26/ML_Sims/RMDC26_CPSQ610100_ML/raw"

print("==========================================================")
print("Analyzing Raw .out Files vs HDF5 and Disk")
print("==========================================================")

# 1. Get unique (SubRun, Field) pairs from raw .out files
print(f"Scanning raw .out files in {raw_dir}...")
out_files = glob.glob(os.path.join(raw_dir, "*.out"))
print(f"Found {len(out_files):,} raw .out files.")

raw_pairs = set()
for p in out_files:
    base = os.path.basename(p)
    # e.g., RMDC26_CPSQ610100_ML_0_122.out
    base_fn = base.split('.', 1)[0]
    parts = base_fn.split('_')
    if len(parts) >= 2:
        try:
            sr = int(parts[-2])
            fld = int(parts[-1])
            raw_pairs.add((sr, fld))
        except ValueError:
            pass
print(f"Parsed {len(raw_pairs):,} unique (SubRun, Field) pairs from raw filenames.")

# 2. Get unique (SubRun, Field) pairs on disk (from .lc files)
print(f"\nScanning disk files in {lc_dir}...")
lc_files = glob.glob(os.path.join(lc_dir, "**", "*.lc"), recursive=True)
disk_pairs = set()
for p in lc_files:
    base = os.path.basename(p)
    base_fn = base.split('.', 1)[0]
    parts = base_fn.split('_')
    if len(parts) >= 3:
        try:
            disk_pairs.add((int(parts[-3]), int(parts[-2])))
        except ValueError:
            pass
print(f"Parsed {len(disk_pairs):,} unique (SubRun, Field) pairs from disk (.lc files).")

# 3. Get unique (SubRun, Field) pairs in HDF5
print(f"\nLoading HDF5: {hdf5_path}...")
df = pd.read_hdf(hdf5_path, 'out')
h5_pairs = set(zip(df['SubRun'].astype(int), df['Field'].astype(int)))
print(f"Loaded {len(h5_pairs):,} unique (SubRun, Field) pairs from HDF5.")

# 4. Compare raw vs disk
print("\n--- Comparison of Raw vs Disk ---")
missing_raw_for_disk = disk_pairs - raw_pairs
print(f"Unique (SubRun, Field) pairs on Disk but missing in raw/ (no .out file): {len(missing_raw_for_disk)}")
if missing_raw_for_disk:
    print("Sample of missing raw .out files:")
    for pair in sorted(list(missing_raw_for_disk))[:10]:
        print(f"  Missing: RMDC26_CPSQ610100_ML_{pair[0]}_{pair[1]}.out")

# 5. Compare raw vs HDF5
print("\n--- Comparison of Raw vs HDF5 ---")
missing_h5_for_raw = raw_pairs - h5_pairs
print(f"Unique (SubRun, Field) pairs in raw/ but missing in HDF5 (not merged): {len(missing_h5_for_raw)}")
if missing_h5_for_raw:
    print("Sample of raw .out files not merged into HDF5:")
    for pair in sorted(list(missing_h5_for_raw))[:10]:
        print(f"  Present in raw but not in HDF5: RMDC26_CPSQ610100_ML_{pair[0]}_{pair[1]}.out")

print("\n==========================================================")
print("Analysis Complete.")
print("==========================================================")
