import pandas as pd
import pyarrow.parquet as pq

file_path = './data/RMDC26_ML_Data.part005_obs.parquet'

print("Attempting to read with fastparquet...")
try:
    df_fast = pd.read_parquet(file_path, engine='fastparquet')
    print(f"Fastparquet success! Rows: {len(df_fast)}")
except Exception as e:
    print(f"Fastparquet failed: {e}")

print("\nAttempting to read only first 100 rows with pyarrow...")
try:
    df_arrow_head = pd.read_parquet(file_path, engine='pyarrow', columns=None).head(100)
    print(f"Pyarrow head success! Rows in head: {len(df_arrow_head)}")
except Exception as e:
    print(f"Pyarrow head failed: {e}")
