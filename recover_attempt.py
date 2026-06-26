import pyarrow.parquet as pq
import os

file_path = './data/RMDC26_ML_Data.part005_obs.parquet'

def try_recover_count(path):
    print(f"Analyzing {path}...")
    try:
        # Try reading the file as a stream to find row groups
        with open(path, 'rb') as f:
            # We can't use pq.ParquetFile because it needs the footer
            # But we can try to see if we can read the first row group
            # if we can guess the structure, but that's hard.
            
            # Instead, let's check the file size and assume an average row size
            # if we can just read a small slice of the data.
            size = os.path.getsize(path)
            print(f"File size: {size / (1024*1024):.2f} MB")
            
            # Try to read the first few MBs to see if we can identify the schema
            # and estimate row size.
            f.seek(0)
            header = f.read(1024 * 1024)
            print(f"First 1MB read successfully.")
            
    except Exception as e:
        print(f"Error during manual scan: {e}")

if __name__ == "__main__":
    try_recover_count(file_path)
