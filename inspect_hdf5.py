import argparse
import pandas as pd
import numpy as np
import sys
import os

def inspect_hdf5(file_path):
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found.")
        return

    print(f"\n{'='*60}")
    print(f"Inspecting HDF5: {file_path}")
    print(f"{'='*60}")

    try:
        with pd.HDFStore(file_path, 'r') as store:
            keys = store.keys()
            print(f"Keys found in HDF5: {keys}")
            
            for key in keys:
                print(f"\n--- Key: {key} ---")
                df = store.select(key)
                print(f"Shape: {df.shape}")
                print("\nColumns:")
                for col in df.columns:
                    dtype = df[col].dtype
                    # Get a sample value to see what the data looks like
                    sample = df[col].iloc[0] if len(df) > 0 else "N/A"
                    print(f"  {col:<30} | Type: {str(dtype):<10} | Sample: {sample}")
                
                print("\nFirst 5 rows:")
                print(df.head())

    except Exception as e:
        print(f"An error occurred while reading the HDF5 file: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect columns and data in a GULLS .out.hdf5 file.")
    parser.add_argument("file", help="Path to the .out.hdf5 file")
    args = parser.parse_args()
    
    inspect_hdf5(args.file)
