import pyarrow.parquet as pq

file_path = './data/RMDC26_ML_Data.part005_obs.parquet'
try:
    parquet_file = pq.ParquetFile(file_path)
    print(f"Observations in this file: {parquet_file.metadata.num_rows}")
    print(f"Total estimated observations (16x): {parquet_file.metadata.num_rows * 16}")
except Exception as e:
    print(f"Error: {e}")
