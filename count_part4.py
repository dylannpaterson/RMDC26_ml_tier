import pandas as pd
import pyarrow.parquet as pq

file_path = './data/RMDC26_ML_Data.part004_obs.parquet'

try:
    df = pd.read_parquet(file_path)
    count = len(df)
    print(f"Observations in part004: {count}")
    print(f"Total estimated observations (16x): {count * 16}")
    print(f"Columns: {df.columns.tolist()}")
except Exception as e:
    print(f"Error reading part004: {e}")
