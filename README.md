# RMDC26 ML Tier pipeline

This repository contains the processing and audit scripts used to build the Roman Microlensing Data Challenge machine-learning-tier tables. The published dataset is hosted at [RGES-PIT/MachineLearning on Hugging Face](https://huggingface.co/datasets/RGES-PIT/MachineLearning); its schema and data-use examples are documented in [`DATASET_CARD.md`](DATASET_CARD.md).

`DATASET_CARD.md` preserves the Hugging Face card content; publish it as `README.md` in the dataset repository when updating the dataset page.

## Processing workflow

The conversion pipeline runs against the GULLS simulation files and light curves configured in [`ml_sims.yaml`](ml_sims.yaml):

1. Edit the simulation paths, source catalogs, output name, and worker count for your environment.
2. Submit the formatting array job. Each worker writes observation, metadata, and epoch Parquet parts.
3. After all workers succeed, submit the merge job to align epoch IDs and write the final tables.

On the configured SLURM cluster, submit both jobs with an after-success dependency:

```bash
ARRAY_JOB_ID=$(sbatch --parsable submit_format_parquet.sh)
sbatch --dependency=afterok:"$ARRAY_JOB_ID" submit_merge_parquet.sh
```

The worker count (`N_WORKERS`) must match the `--array` range in `submit_format_parquet.sh` and the count in `submit_merge_parquet.sh`. The job scripts assume the cluster's `mamba` module and the `~/synthpop_env` environment; adjust those settings and the `#SBATCH` resource requests as needed. The paths in `ml_sims.yaml` are cluster-specific and must point to accessible simulation inputs.

The converter imports `utils.config_manager.load_config`; that module is not included in this checkout and must be available in the runtime environment for `format_to_parquet.py` to run.

## Repository files

| File | Purpose |
| :--- | :--- |
| `format_to_parquet.py` | Reads GULLS light curves and HDF5 metadata and writes worker Parquet tables. |
| `merge_parquet_parts.py` | Merges worker outputs, assigns globally aligned epoch IDs, and streams the large observations table to Parquet. |
| `metadata_columns.txt` | Metadata column allowlist used by the converter. |
| `diagnose_all_sims_counts.py` | Compares HDF5 event keys with light-curve files for all simulations in the YAML config. |
| `check_fields.py` | Compares raw `.out`, HDF5, and light-curve field pairs for the CPSQ610100 simulation; its input paths are currently hard-coded. |
| `run_readme_examples.py` | Refreshes the expected output blocks in `DATASET_CARD.md` from the published Hugging Face dataset. |
| `submit_format_parquet.sh`, `submit_merge_parquet.sh` | SLURM submission scripts for the conversion and merge stages. |

## Environment

The processing scripts require Python with pandas, NumPy, PyTables (for `pandas.read_hdf`), PyYAML, Astropy, and PyArrow. `h5py` is used by the diagnostic script. SciPy and Matplotlib are optional for converter features. The SLURM scripts also require the cluster's configured environment modules.

To refresh the dataset-card examples, install `duckdb` and `huggingface_hub`, then set `HF_TOKEN` if needed for Hugging Face access:

```bash
python run_readme_examples.py
```

Generated data and local credentials are excluded from version control (`data/` and `.env`). Do not commit access tokens.
