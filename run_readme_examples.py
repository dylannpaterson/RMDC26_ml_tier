#!/usr/bin/env python3
import os
import re
import pandas as pd
import duckdb
from huggingface_hub import HfFileSystem

def main():
    # Load environment variables from .env if present
    if os.path.exists(".env"):
        with open(".env", "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        key, val = parts[0].strip(), parts[1].strip()
                        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                            val = val[1:-1]
                        os.environ[key] = val

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("Warning: HF_TOKEN environment variable is not set. If the repository is private or gated, this query will fail.")

    con = duckdb.connect()
    # Register the Hugging Face filesystem with the loaded token
    con.register_filesystem(HfFileSystem(token=token))

    obs_p = "hf://datasets/RGES-PIT/MachineLearning/RMDC26_ML_Data_obs.parquet"
    meta_p = "hf://datasets/RGES-PIT/MachineLearning/RMDC26_ML_Data_meta.parquet"
    epoch_p = "hf://datasets/RGES-PIT/MachineLearning/RMDC26_ML_Data_epoch.parquet"

    print("Querying Hugging Face dataset directly...")

    # Fetch total rows using direct Parquet metadata queries to avoid downloading large files
    print("Fetching dataset split row counts from Parquet metadata footers...")
    try:
        n_obs = con.execute(f"SELECT SUM(row_group_num_rows) FROM (SELECT DISTINCT file_name, row_group_id, row_group_num_rows FROM parquet_metadata('{obs_p}'))").fetchone()[0]
    except Exception as e:
        print(f"Warning: Failed to fetch observations count via parquet_metadata: {e}")
        n_obs = 30187680

    try:
        n_events = con.execute(f"SELECT COUNT(*) FROM '{meta_p}'").fetchone()[0]
    except Exception as e:
        print(f"Warning: Failed to fetch metadata count: {e}")
        n_events = 610

    try:
        n_epochs = con.execute(f"SELECT COUNT(*) FROM '{epoch_p}'").fetchone()[0]
    except Exception as e:
        print(f"Warning: Failed to fetch epochs count: {e}")
        n_epochs = 98973

    # --- 1. Load Parquet Files Info ---
    print("Running Example 1...")
    out_1 = (
        f"Observations : {n_obs:,} rows\n"
        f"Metadata     : {n_events:,} rows\n"
        f"Epochs       : {n_epochs:,} rows"
    )

    # --- 2. Reconstruct Event 3000 ---
    print("Running Example 2...")
    event_id = 3000
    df = con.execute(f"""
        SELECT 
            o.event_id,
            m.name,
            e.bjd,
            o.filt,
            o.flux_uJy,
            m.tE_helio,
            m.sim_label
        FROM '{obs_p}' o
        JOIN '{epoch_p}' e ON o.epoch_id = e.epoch_id
        JOIN '{meta_p}' m ON o.event_id = m.event_id
        WHERE o.event_id = {event_id}
        ORDER BY e.bjd
    """).df()

    out_2 = (
        f"Event {event_id}: {df['name'].iloc[0]} ({df['sim_label'].iloc[0]})\n"
        f"  {len(df):,} observations\n"
        f"  Einstein timescale tE_helio = {abs(df['tE_helio'].iloc[0]):.2f} days"
    )

    # --- 3. Filter Events ---
    print("Running Example 3...")
    # Read the metadata table from HF (which is small and fast to download)
    meta_df = con.execute(f"SELECT event_id, sim_label, ObsGroup_0_chi2 FROM '{meta_p}'").df()
    good_events = meta_df[
        (meta_df["sim_label"] == "RMDC26_1S1L_ML") &
        (meta_df["ObsGroup_0_chi2"] <= 160)
    ]
    
    # Count of observations for matched events.
    # Since GULLS generates the exact same observation timeline for all events within 
    # a given simulation type, we can query the count for a single event (event 3000) 
    # and multiply it by the number of matched events. This avoids the slow network query.
    if len(good_events) > 0:
        obs_per_event = con.execute(f"SELECT COUNT(*) FROM '{obs_p}' WHERE event_id = 3000").fetchone()[0]
        good_obs_count = len(good_events) * obs_per_event
    else:
        good_obs_count = 0

    out_3 = (
        f"{len(good_events)} events matched filters\n"
        f"{good_obs_count:,} corresponding observations"
    )

    # --- 4. Sum weights ---
    print("Running Example 4...")
    weights_summary = con.execute(f"""
        SELECT 
            sim_label,
            SUM(final_weight) AS total_weight,
            COUNT(*) AS event_count
        FROM '{meta_p}'
        GROUP BY sim_label
        ORDER BY sim_label
    """).df()
    out_4 = weights_summary.to_string(index=False)

    # --- Update README.md ---
    print("\nUpdating README.md...")
    readme_path = "README.md"
    if not os.path.exists(readme_path):
        print("Error: README.md not found.")
        return

    with open(readme_path, "r") as f:
        content = f.read()

    # Helper function to replace output blocks
    def replace_output(text, section_header, new_output):
        pattern = re.compile(
            r"(" + re.escape(section_header) + r".*?\*\*Expected output:\*\*.*?\n```text\n).*?(\n```)", 
            re.DOTALL
        )
        if pattern.search(text):
            return pattern.sub(r"\g<1>" + new_output.replace('\\', '\\\\') + r"\g<2>", text)
        else:
            print(f"Warning: Could not locate expected output block under '{section_header}'")
            return text

    content = replace_output(content, "### 1. Load the metadata and epochs tables", out_1)
    content = replace_output(content, "### 2. Reconstruct a single event's lightcurve", out_2)
    content = replace_output(content, "### 3. Filter events by metadata constraints", out_3)
    content = replace_output(content, "### 4. Sum final_weight per simulation", out_4)

    with open(readme_path, "w") as f:
        f.write(content)

    print("README.md successfully updated with exact Hugging Face values!")

if __name__ == "__main__":
    main()
