import os
import argparse
from collections import defaultdict
import time

def build_index(gulls_dir):
    print(f"Scanning {gulls_dir}...")
    start_time = time.time()
    
    # mapping: (runname, subrun, field, event) -> file_path
    index = {}
    
    # We also want to group by runname to avoid re-walking
    # But a flat dict is fastest for lookup
    
    count = 0
    for root, dirs, files in os.walk(gulls_dir):
        for fn in files:
            if fn.endswith((".lc", ".det.lc", ".all.lc")):
                # Logic from format_to_parquet.py:
                # base_fn = fn.split('.', 1)[0]
                # parts = base_fn.split('_')
                # runname_val = "_".join(parts[:-3])
                # subrun_str = parts[-3]
                # field_str = parts[-2]
                # eid_str = parts[-1]
                
                base_fn = fn.split('.', 1)[0]
                parts = base_fn.split('_')
                if len(parts) >= 4:
                    runname = "_".join(parts[:-3])
                    subrun = parts[-3]
                    field = parts[-2]
                    event = parts[-1]
                    
                    # Try to convert to int to match the metadata types later
                    try:
                        subrun = int(subrun)
                    except ValueError:
                        pass
                    try:
                        field = int(field)
                    except ValueError:
                        pass
                    try:
                        event = int(event)
                    except ValueError:
                        pass
                    
                    key = (runname, subrun, field, event)
                    index[key] = os.path.join(root, fn)
                    count += 1
                    
    end_time = time.time()
    print(f"Found {count} lightcurve files in {end_time - start_time:.2f}s")
    return index

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Gulls stars directory")
    parser.add_argument("--output", required=True, help="Output pickle file for the index")
    args = parser.parse_args()
    
    idx = build_index(args.dir)
    import pickle
    with open(args.output, 'wb') as f:
        pickle.dump(idx, f)
    print(f"Index saved to {args.output}")
