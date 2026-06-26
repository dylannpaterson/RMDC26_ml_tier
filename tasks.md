# ML Tier Parquet Formatting Tasks

## Completed Changes:
- [x] **Normalized Triple-Table Schema**:
    - Created `_obs.parquet`: Signal and measurement data.
    - Created `_meta.parquet`: Full `.out` HDF5 metadata (all columns).
    - Created `_epoch.parquet`: Shared BJD and observatory positions linked by `epoch_id`.
- [x] **Flux Conversion**: Lightcurves are now stored in flux units ($\mu\text{Jy}$).
- [x] **Remove Variability**: Completely stripped out `gulls_butterpy` and variability injection logic.
- [x] **ID System**:
    - Updated IDs to start at `RMDC26_003000`.
    - Removed random shuffling; IDs and table order are now stable/sequential.
    - Maintained `name_manifest.csv` for mapping to original simulations.
- [x] **Storage Efficiency**: 
    - Redundant temporal/positional columns removed from observations.
    - Normalized metadata to avoid repeating event properties.

## Open Loops / Future:
- [ ] Verify final file sizes on cluster.
- [ ] Test join operations between obs, meta, and epoch tables.
