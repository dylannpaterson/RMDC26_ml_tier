import pandas as pd

file_path = './data/RMDC26_ML_Data.part005_obs.parquet'
df = pd.read_parquet(file_path)
print(f"Observations in this file: {len(df)}")
print(f"Total estimated observations (16x): {len(df) * 16}")
