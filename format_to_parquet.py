import os
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

"""
format_to_parquet.py
--------------------
Main simulation processing script that parses raw GULLS HDF5 catalogs and individual
lightcurve files (.lc), normalizes them, and formats them into a high-performance 
triple-table schema (Observations, Metadata, Epochs).

Designed to be executed in parallel as a SLURM cluster array job. Each worker process:
1. Loads a segment of the event manifest based on its task ID.
2. Reads the relevant events from the HDF5 catalog and the corresponding individual lightcurves.
3. Decodes binary-source parameters, applies out-of-season calculations, and constructs an epoch mapping.
4. Outputs partial Parquet files for observations, metadata, and epochs.
"""

import argparse
import gc
import io
import sys
import warnings
import pandas as pd
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from typing import Dict, Tuple, List
from utils.config_manager import load_config
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import yaml
except ImportError:
    yaml = None

import time as _time

try:
    from scipy.spatial import cKDTree
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False
_SCRIPT_START = _time.time()

def log_mem(label: str) -> None:
    """Print current RSS memory from /proc/self/status (Linux only)."""
    elapsed = _time.time() - _SCRIPT_START
    try:
        with open('/proc/self/status') as _f:
            for _line in _f:
                if _line.startswith('VmRSS:'):
                    rss_kb = int(_line.split()[1])
                    print(f"[MEM {elapsed:7.1f}s] {label}: RSS={rss_kb/1024:.1f} MB", flush=True)
                    return
    except Exception:
        pass  # non-Linux; skip silently
    print(f"[MEM {elapsed:7.1f}s] {label}", flush=True)



def hdf5_load_filtered(hdf_p, key, filter_df, inf_filter_col):
    """Load an HDF5 file filtered to exact (SubRun, Field, EventID) rows.

    ``filter_df`` must be a DataFrame with columns ['SubRun', 'Field', 'EventID']
    representing exactly the rows this worker needs.  Filtering by EventID alone
    is insufficient because the same EventID appears in every SubRun/Field
    combination, so we always use a three-column merge.

    Two strategies, tried in order:
      1. Chunked iteration + merge  — bounded peak RAM (one chunk at a time).
      2. Full load + merge          — fallback for fixed-format HDF5.
    """
    q_col = inf_filter_col

    def _apply_filters(df):
        """Apply inf-filter then exact (SubRun, Field, EventID) merge."""
        # Remove inf rows for the planet mass-ratio column
        if q_col and q_col in df.columns:
            df = df[df[q_col] != np.inf]
        # Exact match on (SubRun, Field, EventID) via merge
        if filter_df is not None and not filter_df.empty:
            merge_keys = [c for c in ('SubRun', 'Field', 'EventID')
                          if c in df.columns and c in filter_df.columns]
            if merge_keys:
                fdf = filter_df[merge_keys].drop_duplicates()
                # Cast to match HDF5 column dtypes to avoid merge type mismatches
                for col in merge_keys:
                    try:
                        fdf = fdf.copy()
                        fdf[col] = fdf[col].astype(df[col].dtype)
                    except (ValueError, TypeError):
                        pass
                df = df.merge(fdf, on=merge_keys, how='inner')
        return df

    # ---- Strategy 1: chunked iteration + merge (bounded peak RAM) ----
    try:
        chunks = []
        for chunk in pd.read_hdf(hdf_p, key, chunksize=100_000):
            chunk = _apply_filters(chunk)
            if not chunk.empty:
                chunks.append(chunk)
        df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        print(f"  HDF5 loaded via chunked+merge ({len(df):,} rows).")
        return df
    except Exception as _e:
        print(f"  chunked iteration failed ({_e}), falling back to full load.")

    # ---- Strategy 2: full load + merge (fallback for fixed-format HDF5) ----
    print("  WARNING: Loading full HDF5 into RAM (fixed format). This may be slow.")
    df_full = pd.read_hdf(hdf_p, key)
    df = _apply_filters(df_full)
    del df_full
    gc.collect()
    print(f"  HDF5 fully loaded and filtered to {len(df):,} rows.")
    return df



KEYS_STANDARD = [
    "#fs:", "#fs2:", "#Sourcemag:", "#Source2mag:", "#Sourcedata:", "#Source2data:",
    "#Obssrcmag:", "#Obssrc2mag:", "#Lensmag:", "#Lens2mag:", "#Lensdata:", "#Lens2data:",
    "#Obslensmag:", "#Obslensmag:", "#Planet:", "#Event:", "#VBM_function:",
    "#Astrometry_Frame:", "#Astrometry_PM:", "#Astrometry_Contract:",
    "#Astrometry_Columns:", "#Astrometry_BAGLE:", "#Obsgroup:"
]

def load_all_headers(src_path):
    headers_dict = {}
    obslens_count = 0
    with open(src_path, 'r') as f:
        for line in f:
            if line.startswith('#'):
                parts = line.strip().split()
                if not parts:
                    continue
                key = parts[0]
                val = " ".join(parts[1:]) + " "
                if key == "#Obslensmag:":
                    headers_dict[f"#Obslensmag_{obslens_count}:"] = val
                    obslens_count += 1
                else:
                    headers_dict[key] = val
            else:
                break
    return headers_dict

def normalize_and_write_headers(src_path, dst_path):
    headers_dict = load_all_headers(src_path)
    
    defaults = {
        "#fs:": "0 0 0 0 0 0 ",
        "#fs2:": "0 0 0 0 0 0 ",
        "#Sourcemag:": "99 99 99 99 99 99 ",
        "#Source2mag:": "99 99 99 99 99 99 ",
        "#Sourcedata:": "0 0 0 0 0 0 0 0 0 0 5000.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
        "#Source2data:": "0 0 0 0 0 0 0 0 0 0 5000.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
        "#Obssrcmag:": "99 99 99 99 99 99 ",
        "#Obssrc2mag:": "99 99 99 99 99 99 ",
        "#Lensmag:": "99 99 99 99 99 99 ",
        "#Lens2mag:": "99 99 99 99 99 99 ",
        "#Lensdata:": "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
        "#Lens2data:": "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
        "#Obslensmag_0:": "99 99 99 99 99 99 ",
        "#Obslensmag_1:": "99 99 99 99 99 99 ",
        "#Planet:": " ",
        "#Event:": "0 0 0 0 0 0 0 0 ",
        "#VBM_function:": "name=BinaryMag2 ",
        "#Astrometry_Frame:": " ",
        "#Astrometry_PM:": " ",
        "#Astrometry_Contract:": " ",
        "#Astrometry_Columns:": " ",
        "#Astrometry_BAGLE:": " ",
        "#Obsgroup:": "0 0 0 0 0 "
    }
    
    with open(dst_path, 'w') as f_out:
        obslens_write_count = 0
        for key in KEYS_STANDARD:
            if key == "#Obslensmag:":
                dict_key = f"#Obslensmag_{obslens_write_count}:"
                obslens_write_count += 1
            else:
                dict_key = key
            
            val = headers_dict.get(dict_key, defaults.get(dict_key, ""))
            f_out.write(f"{key} {val}\n")
            
        with open(src_path, 'r') as f_in:
            for line in f_in:
                if not line.startswith('#'):
                    f_out.write(line)

# Constants
FILTERS = ["F146", "F087", "F213"]
OBS_TO_FILT = {0: "F146", 1: "F087", 2: "F213", 3: "F146", 4: "F087", 5: "F213"}
ENCIRCLED_ENERGY = {
    "F062": 0.7905675,
    "F087": 0.77562064,
    "F106": 0.739126,
    "F129": 0.6644769,
    "F146": 0.64787585,
    "F158": 0.6039329,
    "F184": 0.5208933,
    "F213": 0.64783967,
}
leff_2MASS_Ks = 2.152164
leff_Roman = {'F087': 0.86339, 'F146': 1.30138, 'F213': 2.111687}

def Alambda_Aref_SODC(eff_wavelength: float, R_V: float = 3.1) -> float:
    x = 1. / eff_wavelength
    if x >= 1.1:
        y = x - 1.82
        a = 1 + 0.104*y - 0.609*y**2 + 0.701*y**3 + 1.137*y**4 - 1.718*y**5 - 0.827*y**6 + 1.647*y**7 - 0.505*y**8
        b = 1.952*y + 2.908*y**2 - 3.989*y**3 - 7.985*y**4 + 11.102*y**5 + 5.491*y**6 - 10.805*y**7 + 3.347*y**8
    else:
        xpow = x ** 2.255
        a = 0.53974 * xpow
        b = -0.495567 * xpow
    return a + b / R_V

AKs_AV = Alambda_Aref_SODC(leff_2MASS_Ks, R_V=2.5)
AV_AKs = AKs_AV**-1
ARoman_AV = {f: Alambda_Aref_SODC(w, R_V=2.5) for f, w in leff_Roman.items()}

def AKs_ARoman(AKs, filt, AV_AKs=AV_AKs, ARoman_AV=ARoman_AV):
    return AKs * AV_AKs * ARoman_AV[filt]

def _array_to_filter_dict(arr):
    if len(arr) == 0:
        return {f: 0.0 for f in FILTERS}
    return dict(zip(FILTERS, arr))

def load_lightcurve(filename):
    """Read a GULLS .lc file in a single pass, returning the DataFrame and header params."""
    header_rows = {}
    data_lines = []
    has_header = False
    first_data_seen = False

    with open(filename, "r") as fh:
        for line in fh:
            if line.startswith("#"):
                parts = line.split()
                if len(parts) >= 2:
                    key = parts[0]
                    if key == "#Obslensmag:":
                        idx = header_rows.get("_obslens_count", 0)
                        header_rows[f"#Obslensmag_{idx}:"] = np.array(parts[1:], dtype=float)
                        header_rows["_obslens_count"] = idx + 1
                    else:
                        try:
                            header_rows[key] = np.array(parts[1:], dtype=float)
                        except ValueError:
                            header_rows[key] = parts[1:]
            else:
                if not first_data_seen:
                    first_data_seen = True
                    parts = line.split()
                    if parts:
                        try:
                            float(parts[0])
                            has_header = False
                        except ValueError:
                            has_header = True
                data_lines.append(line)

    def _hget(key):
        val = header_rows.get(key, np.array([]))
        if isinstance(val, np.ndarray) and val.dtype.kind in ("f", "i", "u"):
            return val
        return np.array([])

    lc_params = {
        "fs1":     _array_to_filter_dict(_hget("#fs:")),
        "fs2":     _array_to_filter_dict(_hget("#fs2:")),
        "mag_src1": _array_to_filter_dict(_hget("#Obssrcmag:")),
        "mag_src2": _array_to_filter_dict(_hget("#Obssrc2mag:")),
        "event":   _hget("#Event:"),
        "planet":  _hget("#Planet:"),
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.ParserWarning)
        buf = io.StringIO("".join(data_lines))

        try:
            if has_header:
                lc = pd.read_csv(buf, sep=r'\s+', engine='python', on_bad_lines='skip')
            else:
                lc = pd.read_csv(buf, sep=r'\s+', header=None, engine='python', on_bad_lines='skip')
        except TypeError:
            # Fallback for older pandas versions
            buf.seek(0)
            if has_header:
                lc = pd.read_csv(buf, sep=r'\s+', engine='python', error_bad_lines=False, warn_bad_lines=False)
            else:
                lc = pd.read_csv(buf, sep=r'\s+', header=None, engine='python', error_bad_lines=False, warn_bad_lines=False)

        col_map = {
            0: "Simulation_time",
            1: "measured_relative_flux",
            2: "measured_relative_flux_error",
            3: "true_relative_flux",
            4: "true_relative_flux_error",
            5: "observatory_code",
            6: "saturation_flag",
            7: "best_single_lens_fit"
        }

        col_map[17] = "parallax_shift_x"
        col_map[18] = "parallax_shift_y"
        col_map[19] = "parallax_shift_z"

        lc.rename(columns=col_map, inplace=True)

        # Strictly look for BJD/bjd columns by name
        if "BJD" not in lc.columns and "bjd" not in lc.columns:
            sim_time_col = None
            for possible_col in ["Simulation_time", "Simulation Time", "time", 0]:
                if possible_col in lc.columns:
                    sim_time_col = possible_col
                    break
            if sim_time_col is not None:
                lc["bjd"] = pd.to_numeric(lc[sim_time_col], errors='coerce').astype(float) + 2461406.5

        for col in ["parallax_shift_x", "parallax_shift_y", "parallax_shift_z"]:
            if col in lc.columns:
                lc[col] = pd.to_numeric(lc[col], errors='coerce').astype(float)

        # Correct for known bug in some simulations where parallax shifts are 3x too large
        if "parallax_shift_x" in lc.columns and "parallax_shift_y" in lc.columns:
            mask = (lc["parallax_shift_x"]**2 + lc["parallax_shift_y"]**2) > 3
            for col in ["parallax_shift_x", "parallax_shift_y", "parallax_shift_z"]:
                if col in lc.columns:
                    lc.loc[mask, col] = lc.loc[mask, col] / 3.0

    return lc, lc_params

def calc_mag(flux, flux_err, ms, fs):
    """Calculate magnitudes and symmetric magnitude errors from fluxes.

    Parameters:
        flux: Array of source fluxes.
        flux_err: Array of flux uncertainties.
        ms: Baseline star magnitude (system parameter).
        fs: Source flux fraction parameter.
    """
    f_safe = np.maximum(flux, 1e-5)
    m0 = ms + 2.5*np.log10(fs)
    mag = m0 - 2.5*np.log10(f_safe)
    mag_err = (2.5/np.log(10)) * (flux_err/f_safe)
    return mag, mag_err

def calc_shifted_mag(flux, flux_err, ms, fs):
    """Calculate magnitudes and asymmetric/shifted magnitude errors from fluxes.

    Useful for low signal-to-noise ratio (SNR) values to prevent log10 domain errors
    when computing upper error bounds.
    """
    f_safe = np.maximum(flux, 1e-5)
    m0 = ms + 2.5*np.log10(fs)
    mag = m0 - 2.5*np.log10(f_safe)
    frac_flux_err = flux_err/f_safe
    mag_err_lower = 2.5*np.log10(1 + frac_flux_err)
    i_frac_lt1 = np.where(frac_flux_err < 1)[0]
    i_frac_gt1 = np.where(frac_flux_err >= 1)[0]
    mag_err_upper = np.zeros(mag_err_lower.shape[0])
    mag_err_upper[i_frac_lt1] = np.abs(2.5*np.log10(1 - frac_flux_err[i_frac_lt1]))
    mag_err_upper[i_frac_gt1] = mag_err_lower[i_frac_gt1]
    mag_err = 0.5*(mag_err_lower + mag_err_upper)
    return mag, mag_err

def lb2rd(l, b):
    """Convert Galactic coordinates (l, b) to Equatorial ICRS coordinates (RA, Dec)."""
    lb = SkyCoord(l, b, frame='galactic', unit=(u.deg, u.deg))
    return lb.icrs.ra.deg, lb.icrs.dec.deg

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAVE_MPL = True
except ImportError:
    _HAVE_MPL = False

def make_sanity_plot(anon_name, original_name, combined_df, plot_dir):
    if not _HAVE_MPL: return
    FILT_COLORS = {"F146": "#e67e22", "F087": "#2980b9", "F213": "#8e44ad"}
    SCATTER_PARAMS = {"F146": {"s": 2, "alpha": 0.15}, "F087": {"s": 8, "alpha": 0.60}, "F213": {"s": 8, "alpha": 0.60}}
    present_filts = sorted(combined_df["filt"].unique())
    n_lc_rows = len(present_filts)
    total_rows = n_lc_rows + 1
    fig = plt.figure(figsize=(20, 4.2 * total_rows))
    gs = fig.add_gridspec(total_rows, 3, hspace=0.45, wspace=0.25)
    fig.suptitle(f"{anon_name} | {original_name}", fontsize=14, fontweight="bold", y=0.98)
    
    t0 = None
    if "true_mag" in combined_df.columns and not combined_df["true_mag"].isna().all():
        t0 = combined_df.loc[combined_df["true_mag"].idxmin(), "bjd"]
    elif "flux_uJy" in combined_df.columns and not combined_df["flux_uJy"].isna().all():
        t0 = combined_df.loc[combined_df["flux_uJy"].idxmax(), "bjd"]
    
    tE = 30.0
    if "tE" in combined_df.columns and not combined_df["tE"].isna().all():
        tE = combined_df["tE"].iloc[0]
    zoom_half_width = np.clip(3 * tE, 15.0, 100.0)

    for i, filt in enumerate(present_filts):
        ax_full_lc = fig.add_subplot(gs[i, 0])
        ax_zoom_lc = fig.add_subplot(gs[i, 1])
        ax_anom_lc = fig.add_subplot(gs[i, 2])
        grp = combined_df[combined_df["filt"] == filt]
        col = FILT_COLORS.get(filt, "grey")
        params = SCATTER_PARAMS.get(filt, {"s": 2, "alpha": 0.15})
        
        m0_filt = grp["m0"].iloc[0] if "m0" in grp.columns else np.nan
        ee = ENCIRCLED_ENERGY.get(filt, 1.0)
        scale_uJy = 3.631e9 * 10**(-m0_filt / 2.5) * ee if np.isfinite(m0_filt) else 1.0

        for ax_lc in [ax_full_lc, ax_zoom_lc, ax_anom_lc]:
            if "flux_uJy" in grp.columns:
                ax_lc.scatter(grp["bjd"].values, grp["flux_uJy"].values, color=col, s=params["s"], alpha=params["alpha"], lw=0)
            if "true_mag" in grp.columns:
                grp_s = grp.sort_values("bjd")
                true_f = scale_uJy * 10**((m0_filt - grp_s["true_mag"].values)/2.5)
                ax_lc.plot(grp_s["bjd"].values, true_f, color=col, lw=1.0)
            if t0 is not None: ax_lc.axvline(t0, color="red", ls="--", alpha=0.4)
            ax_lc.set_xlabel("BJD"); ax_lc.set_ylabel("Flux (uJy)")

        ax_full_lc.set_title(f"Full - {filt}")
        if t0 is not None: ax_zoom_lc.set_xlim(t0 - zoom_half_width, t0 + zoom_half_width)
        ax_zoom_lc.set_title(f"Zoom - {filt}")
        ax_anom_lc.set_title(f"Tight - {filt}")

    ax_full_ast = fig.add_subplot(gs[n_lc_rows, 0])
    ax_zoom_ast = fig.add_subplot(gs[n_lc_rows, 1])
    ax_anom_ast = fig.add_subplot(gs[n_lc_rows, 2])
    ref_ra = combined_df["measured_ra_deg"].median() if "measured_ra_deg" in combined_df.columns else 0.0
    ref_dec = combined_df["measured_dec_deg"].median() if "measured_dec_deg" in combined_df.columns else 0.0
    for ax_ast in [ax_full_ast, ax_zoom_ast, ax_anom_ast]:
        for filt, grp in combined_df.groupby("filt"):
            if "measured_ra_deg" in grp.columns:
                ax_ast.scatter((grp["measured_ra_deg"]-ref_ra)*3.6e6, (grp["measured_dec_deg"]-ref_dec)*3.6e6, s=2, alpha=0.15)
        ax_ast.set_xlabel("dRA (mas)"); ax_ast.set_ylabel("dDec (mas)"); ax_ast.invert_xaxis()
    
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(plot_dir, f"{anon_name}_sanity.png"), dpi=120)
    plt.close(fig)

def load_metadata_columns(path):
    """Load a list of columns to keep from a text file."""
    if not path or not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        return [line.strip() for line in f if line.strip() and not line.startswith('#')]

def main():
    parser = argparse.ArgumentParser(description="Convert RMDC26 lightcurves to ML-ready Parquet format.")
    parser.add_argument("--config", "--sims-config", "--ms-config", help="Path to YAML config.")
    parser.add_argument("--sim-id", help="Simulation ID.")
    parser.add_argument("--gulls-stars-dir", default=None, help="Starfields dir.")
    parser.add_argument("--output", default=None, help="Output base filename.")
    parser.add_argument("--full-output", default=None, help="Full secrets output.")
    parser.add_argument("--sanity-plots-dir", default=None, help="Sanity plots dir.")
    parser.add_argument("--max-sanity-plots", type=int, default=None, help="Max sanity plots.")
    parser.add_argument("--n-workers", type=int, default=None, help="Total workers.")
    parser.add_argument("--worker-index", type=int, default=None, help="Worker index.")
    parser.add_argument("--sample-limit", type=int, default=None, help="Limit number of events per simulation for testing.")
    parser.add_argument("--meta-cols", help="Path to text file containing columns to keep in metadata.")
    args_namespace = parser.parse_args()

    config_path = getattr(args_namespace, 'config', None) or getattr(args_namespace, 'sims_config', None) or getattr(args_namespace, 'ms_config', None)
    config_dict = load_config(args_namespace, config_path=config_path)
    if config_dict.get('output') is None: config_dict['output'] = args_namespace.output
    if config_dict.get('full_output') is None: config_dict['full_output'] = args_namespace.full_output or config_dict.get('output')

    if yaml is None:
        print("Error: PyYAML not installed."); sys.exit(1)

    simulations = config_dict.get('simulations', [])
    if args_namespace.sim_id:
        target_sim = next((s for s in simulations if s.get('name') == args_namespace.sim_id), None)
        if not target_sim: print(f"Error: Sim {args_namespace.sim_id} not found"); sys.exit(1)
        sim_pairs = [target_sim]
        for k, v in target_sim.items():
            if k != 'name' and args_namespace.__dict__.get(k) is None: config_dict[k] = v
        if args_namespace.output is None and 'parquet_output' in target_sim: config_dict['output'] = target_sim['parquet_output']
    else:
        sim_pairs = simulations
    
    if not sim_pairs: print("Error: No sims found"); sys.exit(1)

    class ConfigProxy:
        def __init__(self, d):
            for k, v in d.items(): setattr(self, k, v)
            for k, v in args_namespace.__dict__.items():
                if not hasattr(self, k): setattr(self, k, v)

    args = ConfigProxy(config_dict)
    meta_cols_to_keep = load_metadata_columns(args.meta_cols)

    # Calculate worker output paths
    if not args.output:
        raise ValueError("Output path must be provided via --output or config.")

    output_base, output_ext = os.path.splitext(args.output)
    if args.n_workers and args.n_workers > 1:
        worker_obs_out = f"{output_base}.part{args.worker_index:03d}_obs{output_ext}"
        worker_meta_out = f"{output_base}.part{args.worker_index:03d}_meta{output_ext}"
        worker_epoch_out = f"{output_base}.part{args.worker_index:03d}_epoch{output_ext}"
    else:
        worker_obs_out = f"{output_base}_obs{output_ext}"
        worker_meta_out = f"{output_base}_meta{output_ext}"
        worker_epoch_out = f"{output_base}_epoch{output_ext}"

    global_epoch_map = {}
    next_epoch_id = 0

    log_mem("START")

    # Restored directory scanner for missing event lists.
    # OPTIMISATION: a single os.walk simultaneously builds all_metas AND a
    # per-simulation lc path lookup dict, so we never walk the directory twice.
    # The event list is saved as a CSV beside the output file so that all
    # subsequent runs (including the other 15 array workers on the same job)
    # can skip the walk entirely with a fast pd.read_csv.
    all_metas = []
    sim_lc_path_lookups = []   # [{(rn, sr, fld, eid) -> full_path}, ...], one per sim
    for s in sim_pairs:
        gulls_out_dir = s.get('dir')
        event_list_path = s.get('event_list')

        # Auto-derived cache path next to the output file so all workers share it
        auto_cache_path = None
        if args.output:
            cache_stem = os.path.splitext(args.output)[0]
            # Use a stable identifier for the simulation to avoid collision/naming issues
            sim_id_str = s.get('name', 'unknown').replace(' ', '_')
            auto_cache_path = f"{cache_stem}_{sim_id_str}_event_list.csv"

        df_meta = None
        lc_path_lookup = None

        if event_list_path and os.path.exists(event_list_path):
            print(f"Loading event list from {event_list_path}")
            df_meta = pd.read_csv(event_list_path, sep=r'\s+', header=0)
        elif auto_cache_path:
            lock_path = auto_cache_path + ".lock"
            while True:
                if os.path.exists(auto_cache_path):
                    print(f"Loading cached event list from {auto_cache_path}")
                    try:
                        df_meta = pd.read_csv(auto_cache_path)
                        if 'lc_path' not in df_meta.columns:
                            print("Old cache format detected (missing 'lc_path'). Rebuilding cache...")
                            try:
                                os.remove(auto_cache_path)
                            except Exception:
                                pass
                            continue
                        break
                    except FileNotFoundError:
                        print(f"Cache file {auto_cache_path} was deleted or not found. Retrying...")
                        _time.sleep(1)
                        continue
                    except Exception as e:
                        print(f"Error reading cache file {auto_cache_path}: {e}. Retrying...")
                        _time.sleep(1)
                        continue
                
                # Try to acquire lock to build cache
                try:
                    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.close(fd)
                    has_lock = True
                except FileExistsError:
                    has_lock = False
                
                if has_lock:
                    print(f"No event list found for {gulls_out_dir}, scanning recursively for .lc files...")
                    ev_runnames, ev_subruns, ev_fields, ev_eids = [], [], [], []
                    ev_lc_paths = []
                    lc_path_lookup = {}
                    if gulls_out_dir and os.path.exists(gulls_out_dir):
                        for root, dirs, files in os.walk(gulls_out_dir):
                            for fn in files:
                                if fn.endswith((".lc", ".det.lc", ".all.lc")):
                                    base_fn = fn.split('.', 1)[0]
                                    parts = base_fn.split('_')
                                    if len(parts) >= 4:
                                        runname_val = "_".join(parts[:-3])
                                        subrun_str, field_str, eid_str = parts[-3], parts[-2], parts[-1]
                                        try: subrun_val = int(subrun_str)
                                        except ValueError: subrun_val = subrun_str
                                        try: field_val = int(field_str)
                                        except ValueError: field_val = field_str
                                        try: eid_val = int(eid_str)
                                        except ValueError: eid_val = eid_str
                                        ev_runnames.append(runname_val)
                                        ev_subruns.append(subrun_val)
                                        ev_fields.append(field_val)
                                        ev_eids.append(eid_val)
                                        
                                        path_val = os.path.join(root, fn)
                                        ev_lc_paths.append(path_val)
                                        lc_path_lookup[(runname_val, subrun_str, field_str, eid_str)] = path_val
                                        try:
                                            lc_path_lookup[(runname_val, subrun_val, field_val, eid_val)] = path_val
                                        except ValueError:
                                            pass
                    if not ev_runnames:
                        df_meta = pd.DataFrame(columns=['runname', 'subrun', 'field', 'event', 'det_type', 'lc_path'])
                    else:
                        df_meta = pd.DataFrame({
                            'runname':  ev_runnames,
                            'subrun':   ev_subruns,
                            'field':    ev_fields,
                            'event':    ev_eids,
                            'det_type': '1S',
                            'lc_path':  ev_lc_paths
                        })
                    
                    if not df_meta.empty:
                        try:
                            tmp_cache_path = auto_cache_path + ".tmp"
                            df_meta.to_csv(tmp_cache_path, index=False)
                            os.replace(tmp_cache_path, auto_cache_path)
                            print(f"  Saved event list cache to {auto_cache_path} ({len(df_meta):,} events).")
                        except Exception as e:
                            print(f"  Warning: could not save event list cache: {e}")
                    
                    try:
                        os.remove(lock_path)
                    except Exception:
                        pass
                    break
                else:
                    # Wait for lock to be released or cache to be written
                    print(f"Another worker is building the cache. Waiting...")
                    _time.sleep(10)
        
        # If loaded from cache or event_list_path, reconstruct lc_path_lookup
        if lc_path_lookup is None and df_meta is not None and 'lc_path' in df_meta.columns:
            lc_path_lookup = {}
            for _, row in df_meta.iterrows():
                rn, sr, fld, eid = str(row['runname']), str(row['subrun']), str(row['field']), str(row['event'])
                lc_path_lookup[(rn, sr, fld, eid)] = row['lc_path']
                try:
                    lc_path_lookup[(rn, int(row['subrun']), int(row['field']), int(row['event']))] = row['lc_path']
                except ValueError:
                    pass

        all_metas.append(df_meta)
        sim_lc_path_lookups.append(lc_path_lookup)


    total_events = sum(len(m) for m in all_metas)
    log_mem(f"after all_metas build ({total_events:,} total events)")

    all_ids = np.arange(3000, 3000 + total_events)
    id_map = []
    cursor = 0
    for m in all_metas:
        id_map.append(all_ids[cursor : cursor + len(m)])
        cursor += len(m)

    # Map the original HDF5 columns to consistent Roman-style names
    # Flux Fractions
    fs_map = {
        'Obs_0_fs': 'fs_F146',
        'Obs_1_fs': 'fs_F087',
        'Obs_2_fs': 'fs_F213',
        'Obs_0_fs2ofs1': 'fs2_F146',
        'Obs_1_fs2ofs1': 'fs2_F087',
        'Obs_2_fs2ofs1': 'fs2_F213'
    }
    # Magnitudes (W146 -> F146, Z087 -> F087, K213 -> F213)
    mag_map = {
        'Lens_W146': 'Lens_F146', 'Lens_Z087': 'Lens_F087', 'Lens_K213': 'Lens_F213',
        'Source_W146': 'Source_F146', 'Source_Z087': 'Source_F087', 'Source_K213': 'Source_F213',
        'Source2_W146': 'Source2_F146', 'Source2_Z087': 'Source2_F087', 'Source2_K213': 'Source2_F213',
    }
    full_rename_map = {**fs_map, **mag_map}

    master_meta_cols = set()
    print("Pre-scanning HDF5 files for metadata schema...")
    for s in sim_pairs:
        sim_hdf_paths = s.get('hdf5', [])
        if isinstance(sim_hdf_paths, str): sim_hdf_paths = [sim_hdf_paths]
        for hdf_p in sim_hdf_paths:
            if os.path.exists(hdf_p):
                try:
                    # Rename columns to match target Roman-style names so they don't get dropped by the whitelist filter
                    cols = pd.read_hdf(hdf_p, 'out', stop=0).columns
                    renamed_cols = [full_rename_map.get(c, c) for c in cols]
                    master_meta_cols.update(renamed_cols)
                except Exception as e:
                    print(f"Warning: Failed to read HDF5 schema from {hdf_p}: {e}")
    
    master_meta_cols.update(['name', 'event_id', 'sim_label', 'is_out_of_season', 'extinction_F146', 'extinction_F087', 'extinction_F213'])
    
    if meta_cols_to_keep:
        # Use the order from the whitelist file instead of alphabetical sorting
        dynamic_cols = ['name', 'event_id', 'sim_label', 'is_out_of_season', 'extinction_F146', 'extinction_F087', 'extinction_F213']
        
        # Start with whitelist order, but only keep columns that actually exist in the data
        ordered_cols = [c for c in meta_cols_to_keep if c in master_meta_cols]
        
        # Add dynamic columns that aren't already in the ordered list
        for dc in dynamic_cols:
            if dc not in ordered_cols:
                ordered_cols.append(dc)
        
        master_meta_cols = ordered_cols
    else:
        master_meta_cols = sorted(list(master_meta_cols))
        
    log_mem(f"after HDF5 schema pre-scan ({len(master_meta_cols)} columns)")


    out_cols = ["event_id", "epoch_id", "filt", "flux_uJy", "flux_err_uJy", "true_flux_uJy", "saturation_flag"]
    SEASONS = [(41.25, 111.74), (226.25, 296.75), (406.25, 476.75), (1322.25, 1392.75), (1502.25, 1572.75), (1687.25, 1757.75)]

    cat_cache = {}
    name_manifest = []
    flat_task_counter = -1

    obs_buffer = []
    meta_buffer = []
    epoch_buffer = []
    CHUNK_SIZE = 500

    if args.sanity_plots_dir: os.makedirs(args.sanity_plots_dir, exist_ok=True)
    sanity_plot_count = 0

    obs_writer = None
    meta_writer = None
    epoch_writer = None

    # -----------------------------------------------------------------------
    # Pre-compute exactly which (runname, subrun, field, event_id) tuples and
    # event_ids this worker will process.  We use the same flat_task_counter
    # logic as the main loop so the sets are perfectly consistent.
    # This lets us build a minimal lc_index (1/N_WORKERS of all files) and
    # load only this worker's rows from the HDF5, avoiding OOM on large sims.
    # -----------------------------------------------------------------------
    _pre_counter = -1
    _worker_lc_keys: set = set()               # (rn_str, sr_str, fld_str, eid_str)
    _worker_eids_per_sim: list = [set() for _ in sim_pairs]
    for _si, _meta in enumerate(all_metas):
        for _i, _row in _meta.iterrows():
            _row_idx = _meta.index.get_loc(_i)
            if args.sample_limit and _row_idx >= args.sample_limit:
                break
            _pre_counter += 1
            if args.n_workers and args.n_workers > 1:
                if _pre_counter % args.n_workers != args.worker_index:
                    continue
            _worker_lc_keys.add((
                str(_row['runname']), str(_row['subrun']),
                str(_row['field']),   str(_row['event'])
            ))
            _worker_eids_per_sim[_si].add(_row['event'])
    print(f"This worker will process {len(_worker_lc_keys)} events.")

    # Build a filter DataFrame with the exact (SubRun, Field, EventID) triples
    # this worker needs.  Used for the merge-based HDF5 filter — much more
    # precise than filtering on EventID alone.
    _all_sfe = []
    _pre_counter2 = -1
    for _si2, _meta2 in enumerate(all_metas):
        for _i2, _row2 in _meta2.iterrows():
            _row_idx2 = _meta2.index.get_loc(_i2)
            if args.sample_limit and _row_idx2 >= args.sample_limit:
                break
            _pre_counter2 += 1
            if args.n_workers and args.n_workers > 1:
                if _pre_counter2 % args.n_workers != args.worker_index:
                    continue
            _all_sfe.append((_row2['subrun'], _row2['field'], _row2['event']))
    _worker_hdf_filter = pd.DataFrame(_all_sfe, columns=['SubRun', 'Field', 'EventID']) \
        if _all_sfe else pd.DataFrame(columns=['SubRun', 'Field', 'EventID'])

    log_mem(f"after worker key pre-compute ({len(_worker_lc_keys)} events)")

    # Pre-build per-simulation lc path indices — only for this worker's events.
    # This turns an O(N_events * N_files) walk into a single O(N_files) scan,
    # and keeps the dict small (1/N_WORKERS entries vs all files).
    # Pre-build per-simulation lc path indices — only for this worker's events.
    # If we have lc_path_lookup from the walk above, use it directly (no second
    # walk).  Otherwise fall back to a fresh os.walk (e.g. when event list was
    # loaded from a cached CSV with no path info).
    sim_lc_index = []
    for _si, s in enumerate(sim_pairs):
        lc_path_lookup = sim_lc_path_lookups[_si]   # None when loaded from CSV
        lc_index = {}
        if lc_path_lookup is not None:
            # Build from the in-memory lookup built during the initial walk
            for (rn, sr, fld, eid), full_path in lc_path_lookup.items():
                if (rn, sr, fld, eid) in _worker_lc_keys:
                    lc_index[(rn, sr, fld, eid)] = full_path
                    try:
                        lc_index[(rn, int(sr), int(fld), int(eid))] = full_path
                    except ValueError:
                        pass
            print(f"  lc index built from walk cache: {len(lc_index)//2} files for this worker.")
        else:
            # Fall back: walk the directory (event list was loaded from CSV)
            gulls_out_dir = s.get('dir')
            if gulls_out_dir and os.path.exists(gulls_out_dir):
                print(f"Building lc path index for {gulls_out_dir}...")
                for root, dirs, files in os.walk(gulls_out_dir):
                    for fn in files:
                        if fn.endswith((".lc", ".det.lc", ".all.lc")):
                            base_fn = fn.split('.', 1)[0]
                            parts = base_fn.split('_')
                            if len(parts) >= 4:
                                rn = "_".join(parts[:-3])
                                sr, fld, eid = parts[-3], parts[-2], parts[-1]
                                if (rn, sr, fld, eid) not in _worker_lc_keys:
                                    continue
                                full_path = os.path.join(root, fn)
                                lc_index[(rn, sr, fld, eid)] = full_path
                                try:
                                    lc_index[(rn, int(sr), int(fld), int(eid))] = full_path
                                except ValueError:
                                    pass
                print(f"  Indexed {len(lc_index)//2} lc files for this worker.")
        sim_lc_index.append(lc_index)

    log_mem("after lc_index build")


    # HDF5 cache keyed by file path so each file is loaded at most once.
    hdf_file_cache = {}
    
    worker_task_counter = 0

    for sim_idx in range(len(sim_pairs)):
        s = sim_pairs[sim_idx]
        meta = all_metas[sim_idx]
        lc_index = sim_lc_index[sim_idx]

        # Load sources file for this simulation
        src_list = pd.DataFrame()
        sim_sources_file = s.get('sources_file', getattr(args, 'sources_file', None))
        sim_gulls_stars_dir = s.get('gulls_stars_dir', getattr(args, 'gulls_stars_dir', None))
        if sim_sources_file and sim_gulls_stars_dir:
            src_list_path = os.path.join(sim_gulls_stars_dir, sim_sources_file)
            if os.path.exists(src_list_path):
                print(f"Loading sources file from {src_list_path} for simulation {s.get('name')}...")
                src_list = pd.read_csv(src_list_path, sep=r'\s+', header=None)
                src_list.columns = ['field', 'l', 'b', 'l_sep', 'b_sep', 'solid_angle', 'filename']
            else:
                print(f"Warning: sources file not found at {src_list_path} for simulation {s.get('name')}")

        # Load and cache HDF5 — filtered to THIS WORKER'S events only (not all
        # events in the simulation) to avoid loading 16x more data than needed.
        sim_hdf_paths = s.get('hdf5', [])
        if isinstance(sim_hdf_paths, str): sim_hdf_paths = [sim_hdf_paths]
        sim_event_meta = None
        _this_worker_eids = _worker_eids_per_sim[sim_idx]
        for hdf_p in sim_hdf_paths:
            if hdf_p in hdf_file_cache:
                sim_event_meta = hdf_file_cache[hdf_p]
                break
            if os.path.exists(hdf_p):
                print(f"Loading HDF5: {hdf_p}")
                # Pick the correct planet mass-ratio column from the schema
                # already known from the stop=0 pre-scan (no extra I/O).
                q_col = 'Planet_0_q' if 'Planet_0_q' in master_meta_cols else 'Planet_q'
                df_out = hdf5_load_filtered(
                    hdf_p, 'out',
                    filter_df=_worker_hdf_filter,
                    inf_filter_col=q_col,
                )
                # Set MultiIndex for O(1) lookups in the loop
                df_out = df_out.set_index(['SubRun', 'Field', 'EventID'], drop=False)
                hdf_file_cache[hdf_p] = df_out
                sim_event_meta = df_out
                log_mem(f"after HDF5 load ({len(df_out):,} rows)")
                gc.collect()
                break
        if sim_event_meta is None: continue

        for i, row in meta.iterrows():
            row_idx = meta.index.get_loc(i)
            
            # Testing: limit events per simulation
            if args.sample_limit and row_idx >= args.sample_limit:
                print(f"    [DEBUG] Sim {s.get('name')} reached sample limit ({args.sample_limit}). Breaking inner loop.")
                break
                
            flat_task_counter += 1
            if args.n_workers and args.n_workers > 1 and flat_task_counter % args.n_workers != args.worker_index: 
                continue

            worker_task_counter += 1
            if worker_task_counter % 1000 == 0 or worker_task_counter == 1:
                log_mem(f"event loop iter {worker_task_counter} (meta_buf={len(meta_buffer)})")
            
            print(f"    [DEBUG] Processing {s.get('name')} event {row_idx}", flush=True)

            runname, subrun, field, event_id = row['runname'], row['subrun'], row['field'], row['event']
            label = row['det_type'][:2]

            # O(1) lookup instead of os.walk per event
            lc_full_path = (
                lc_index.get((runname, subrun, field, event_id)) or
                lc_index.get((str(runname), str(subrun), str(field), str(event_id)))
            )
            if not lc_full_path: continue

            event_meta = sim_event_meta
            subrun_query, field_query, event_id_query = subrun, field, event_id
            if 'SubRun' in event_meta.columns:
                try: subrun_query = event_meta['SubRun'].dtype.type(subrun)
                except: pass
            if 'Field' in event_meta.columns:
                try: field_query = event_meta['Field'].dtype.type(field)
                except: pass
            if 'EventID' in event_meta.columns:
                try: event_id_query = event_meta['EventID'].dtype.type(event_id)
                except: pass
            
            try:
                # O(1) index lookup is 100x faster than boolean masking over the entire DataFrame
                event = event_meta.loc[(subrun_query, field_query, event_id_query)]
                if isinstance(event, pd.DataFrame):
                    event = event.iloc[0]
            except KeyError:
                continue

            flatchi2 = event['ObsGroup_0_flatchi2'] if 'ObsGroup_0_flatchi2' in event else 1000.0
            delta_chi2_pspl = event['ObsGroup_0_chi2'] if 'ObsGroup_0_chi2' in event else 500.0
            t0_sim = event['t0lens1']
            is_low_significance, is_out_of_season = flatchi2 < 500, not any(seas_s <= t0_sim <= e for seas_s, e in SEASONS)

            try:
                lc, lc_params = load_lightcurve(lc_full_path)
            except Exception as e:
                print(f"[Warning] Skipping malformed lightcurve file: {lc_full_path} (Error: {e})", flush=True)
                continue
            t_offset = 2461406.5


            anon_name = f"RMDC26_{id_map[sim_idx][row_idx]:06d}"
            event_id_int = int(anon_name.split('_')[1])
            name_manifest.append({"name": anon_name, "sim_idx": sim_idx + 1, "event_list": s.get('event_list'), "gulls_out_dir": gulls_out_dir, "runname": runname, "subrun": subrun, "field": field, "event_id": event_id, "lc_name": os.path.basename(lc_full_path)})
            
            # We will populate meta_row after event_AKs is calculated below

            lc["name"], lc["label"], lc["filt"] = anon_name, label, lc["observatory_code"].map(OBS_TO_FILT)
            lc["l_deg"], lc["b_deg"] = event["galactic_l"], event["galactic_b"]
            lc["ra_deg"], lc["dec_deg"] = lb2rd(event["galactic_l"], event["galactic_b"])
            lc["is_low_significance"], lc["delta_chi2_pspl"], lc["is_out_of_season"] = is_low_significance, delta_chi2_pspl, is_out_of_season

            event_AKs = np.nan
            # 1. Try to read extinction directly from HDF5 metadata row
            if 'Source_A_Ks' in event:
                event_AKs = event['Source_A_Ks']
            elif 'Source_AKs' in event:
                event_AKs = event['Source_AKs']
            elif 'Source_Av' in event:
                event_AKs = event['Source_Av'] / AV_AKs
            elif 'Source_A_v' in event:
                event_AKs = event['Source_A_v'] / AV_AKs
            
            # 2. Fallback to catalog nearest-neighbor search if direct extinction is not in HDF5
            if np.isnan(event_AKs) and not src_list.empty:
                match_mask = (src_list['field'].astype(str) == str(field))
                if not match_mask.any():
                    try: match_mask = (src_list['field'].astype(float) == float(field))
                    except: pass
                if match_mask.any():
                    cat_fn = src_list[match_mask]['filename'].values[0]
                    if cat_fn not in cat_cache:
                        cp = os.path.join(sim_gulls_stars_dir, cat_fn)
                        if not os.path.exists(cp):
                            # Fallback: search in potential subdirectories or parent directories
                            for possible_path in [
                                os.path.join(sim_gulls_stars_dir, 'Huston2023_surot2d', os.path.basename(cat_fn)),
                                os.path.join(os.path.dirname(sim_gulls_stars_dir), os.path.basename(cat_fn)),
                                os.path.join(os.path.dirname(sim_gulls_stars_dir), 'Huston2023_surot2d', os.path.basename(cat_fn))
                            ]:
                                if os.path.exists(possible_path):
                                    cp = possible_path
                                    break
                        if os.path.exists(cp):
                            sep = r'\s+'
                            try:
                                with open(cp, 'r') as fh:
                                    first_line = fh.readline()
                                    if ',' in first_line:
                                        sep = ','
                            except Exception:
                                pass
                            df_cat = pd.read_csv(cp, sep=sep, header=0)
                            
                            tree = None
                            c_l, c_b = None, None
                            index_map = None
                            if _HAVE_SCIPY and not df_cat.empty:
                                c_l = next((c for c in df_cat.columns if c.strip('#').strip().lower() in ['l', 'galactic_l']), None)
                                c_b = next((c for c in df_cat.columns if c.strip('#').strip().lower() in ['b', 'galactic_b']), None)
                                if c_l in df_cat.columns and c_b in df_cat.columns:
                                    valid_coords = df_cat[[c_l, c_b]].dropna()
                                    if not valid_coords.empty:
                                        tree = cKDTree(valid_coords.values)
                                        index_map = valid_coords.index.values
                            
                            cat_cache[cat_fn] = {
                                "df": df_cat,
                                "tree": tree,
                                "c_l": c_l,
                                "c_b": c_b,
                                "index_map": index_map
                            }
                    
                    if cat_fn in cat_cache:
                        cat_info = cat_cache[cat_fn]
                        cat = cat_info["df"]
                        tree = cat_info["tree"]
                        c_l, c_b = cat_info["c_l"], cat_info["c_b"]
                        index_map = cat_info["index_map"]
                        
                        if not cat.empty:
                            nearest_idx = None
                            if tree is not None and index_map is not None:
                                _, pos_idx = tree.query([event['galactic_l'], event['galactic_b']])
                                nearest_idx = index_map[pos_idx]
                            elif c_l in cat.columns and c_b in cat.columns:
                                dists = np.sqrt((cat[c_l] - event['galactic_l'])**2 + (cat[c_b] - event['galactic_b'])**2)
                                nearest_idx = dists.idxmin()
                            
                            if nearest_idx is not None:
                                norm_cols = {c: c.strip('#').strip().lower() for c in cat.columns}
                                aks_col = next((orig for orig, norm in norm_cols.items() if norm in ['a_ks', 'aks', 'a_k']), None)
                                if aks_col is not None:
                                    event_AKs = cat.loc[nearest_idx, aks_col]
                                else:
                                    av_col = next((orig for orig, norm in norm_cols.items() if norm in ['av', 'a_v']), None)
                                    if av_col is not None:
                                        event_AKs = cat.loc[nearest_idx, av_col] / AV_AKs

            meta_row = event.copy()
            if 't0lens1' in meta_row:
                meta_row['t0lens1'] = meta_row['t0lens1'] + t_offset
            meta_row['name'] = anon_name
            meta_row['event_id'] = event_id_int
            meta_row['sim_label'] = s.get('sim_label', s.get('name', 'unknown'))
            meta_row['is_out_of_season'] = is_out_of_season
            
            # Ensure planet parameters are NULL for SINGLE simulations
            if '1S1L' in str(meta_row.get('sim_label', '')).upper():
                planet_cols = [c for c in meta_row.index if c.startswith('Planet_')]
                for pc in planet_cols:
                    meta_row[pc] = np.nan

            # Renaming map is always applied for consistency with target schema
            meta_row = meta_row.rename(full_rename_map)

            # Apply explicit column filtering if requested
            if meta_cols_to_keep:
                dynamic_cols = {'name', 'event_id', 'sim_label', 'is_out_of_season', 'extinction_F146', 'extinction_F087', 'extinction_F213'}
                current_cols = meta_row.index.tolist()
                keep_list = [col for col in current_cols if col in meta_cols_to_keep or col in dynamic_cols]
                meta_row = meta_row[keep_list]
            else:
                # Fallback to previous trimming logic if no text file is provided
                # Note: after renaming, the Roman filter names are F146, F087, F213
                roman_mags = ['F146', 'F087', 'F213']
                cols_to_drop = [c for c in meta_row.index if '_cov_' in c]
                mag_cols = [c for c in meta_row.index if (c.startswith('Lens_') or c.startswith('Source_')) 
                            and not any(rm in c for rm in roman_mags)]
                labels_to_drop = [c for c in (cols_to_drop + mag_cols) if c in meta_row.index]
                meta_row = meta_row.drop(labels=labels_to_drop)

            for f_name in FILTERS:
                meta_row[f'extinction_{f_name}'] = AKs_ARoman(event_AKs, f_name)
            meta_buffer.append(meta_row)

            event_dfs = []
            should_plot = bool(args.sanity_plots_dir and _HAVE_MPL and (args.max_sanity_plots is None or sanity_plot_count < args.max_sanity_plots))

            for filt_name, lc_filt in lc.groupby("filt"):
                lc_filt = lc_filt.copy().reset_index(drop=True)
                fs1, fs2, ms1 = lc_params["fs1"][filt_name], lc_params["fs2"][filt_name], lc_params["mag_src1"][filt_name]
                m0 = ms1 + 2.5*np.log10(fs1)
                # Catalog magnitudes describe total flux; convert the simulated aperture flux using EE.
                ee = ENCIRCLED_ENERGY.get(filt_name, 1.0)
                scale_uJy = 3.631e9 * 10**(-m0 / 2.5) * ee
                
                lc_filt["flux_uJy"] = scale_uJy * lc_filt["measured_relative_flux"].values
                lc_filt["flux_err_uJy"] = scale_uJy * lc_filt["measured_relative_flux_error"].values
                if "true_relative_flux" in lc_filt.columns:
                    lc_filt["true_flux_uJy"] = scale_uJy * lc_filt["true_relative_flux"].values
                else:
                    lc_filt["true_flux_uJy"] = np.nan
                
                # Calculate magnitude helpers only if we are generating diagnostic plots
                if should_plot:
                    lc_filt["m0"] = m0
                    if "true_relative_flux" in lc_filt.columns:
                        lc_filt["true_mag"] = ms1 + 2.5 * np.log10(fs1) - 2.5 * np.log10(np.maximum(lc_filt["true_relative_flux"], 1e-5))
                
                lc_filt.rename(columns={"BJD": "bjd", "parallax_shift_x": "obs_x", "parallax_shift_y": "obs_y", "parallax_shift_z": "obs_z"}, inplace=True)
                if "saturation_flag" not in lc_filt.columns: 
                    lc_filt["saturation_flag"] = np.nan
                event_dfs.append(lc_filt)
            
            if event_dfs:
                combined_event_df = pd.concat(event_dfs, ignore_index=True)
                if should_plot:
                    make_sanity_plot(anon_name, os.path.basename(lc_full_path), combined_event_df, args.sanity_plots_dir)
                    sanity_plot_count += 1
                
                # Original Epoch processing logic
                epoch_cols = ["bjd", "obs_x", "obs_y", "obs_z"]
                # Fill nan with 0.0 to prevent nan != nan KeyErrors when matching tuples in python dictionary
                event_epochs = combined_event_df[epoch_cols].fillna(0.0).drop_duplicates()
                # Vectorised: convert to numpy tuples in bulk, far faster than apply(tuple, axis=1)
                epoch_tuples = list(map(tuple, event_epochs.values))
                for e_tuple, (_, e_row) in zip(epoch_tuples, event_epochs.iterrows()):
                    if e_tuple not in global_epoch_map:
                        global_epoch_map[e_tuple] = next_epoch_id
                        epoch_buffer.append({"epoch_id": next_epoch_id, "bjd": e_row["bjd"], "obs_x": e_row["obs_x"], "obs_y": e_row["obs_y"], "obs_z": e_row["obs_z"]})
                        next_epoch_id += 1

                # Map epoch_id back to all rows using vectorised numpy tuple conversion
                all_epoch_tuples = list(map(tuple, combined_event_df[epoch_cols].fillna(0.0).values))
                combined_event_df["epoch_id"] = [global_epoch_map[t] for t in all_epoch_tuples]
                combined_event_df["event_id"] = event_id_int
                obs_buffer.append(combined_event_df[out_cols])

            if len(meta_buffer) >= CHUNK_SIZE:
                obs_df = pd.concat(obs_buffer, ignore_index=True) if obs_buffer else pd.DataFrame(columns=out_cols)
                meta_df = pd.DataFrame(meta_buffer).reindex(columns=master_meta_cols).reset_index(drop=True)
                epoch_df = pd.DataFrame(epoch_buffer)
                if epoch_df.empty:
                    epoch_df = pd.DataFrame(columns=["epoch_id", "bjd", "obs_x", "obs_y", "obs_z"])
                
                if obs_writer is None:
                    # Use a sample if possible or a defined schema to avoid null types on first empty chunk
                    obs_writer = pq.ParquetWriter(worker_obs_out, pa.Schema.from_pandas(obs_df))
                    meta_writer = pq.ParquetWriter(worker_meta_out, pa.Schema.from_pandas(meta_df))
                    epoch_writer = pq.ParquetWriter(worker_epoch_out, pa.Schema.from_pandas(epoch_df))
                
                if obs_writer and not obs_df.empty:
                    obs_writer.write_table(pa.Table.from_pandas(obs_df, preserve_index=False))
                if meta_writer and not meta_df.empty:
                    meta_writer.write_table(pa.Table.from_pandas(meta_df, preserve_index=False))
                if epoch_writer and not epoch_df.empty:
                    epoch_writer.write_table(pa.Table.from_pandas(epoch_df, preserve_index=False))
                
                obs_buffer.clear(); meta_buffer.clear(); epoch_buffer.clear()
                gc.collect()

    if meta_buffer or obs_buffer or epoch_buffer:
        obs_df = pd.concat(obs_buffer, ignore_index=True) if obs_buffer else pd.DataFrame(columns=out_cols)
        meta_df = pd.DataFrame(meta_buffer).reindex(columns=master_meta_cols).reset_index(drop=True)
        epoch_df = pd.DataFrame(epoch_buffer)
        if epoch_df.empty:
            epoch_df = pd.DataFrame(columns=["epoch_id", "bjd", "obs_x", "obs_y", "obs_z"])
        
        if obs_writer is None:
            obs_writer = pq.ParquetWriter(worker_obs_out, pa.Schema.from_pandas(obs_df))
            meta_writer = pq.ParquetWriter(worker_meta_out, pa.Schema.from_pandas(meta_df))
            epoch_writer = pq.ParquetWriter(worker_epoch_out, pa.Schema.from_pandas(epoch_df))
        
        if obs_writer and not obs_df.empty:
            obs_writer.write_table(pa.Table.from_pandas(obs_df, preserve_index=False))
        if meta_writer and not meta_df.empty:
            meta_writer.write_table(pa.Table.from_pandas(meta_df, preserve_index=False))
        if epoch_writer and not epoch_df.empty:
            epoch_writer.write_table(pa.Table.from_pandas(epoch_df, preserve_index=False))

    if obs_writer: obs_writer.close()
    if meta_writer: meta_writer.close()
    if epoch_writer: epoch_writer.close()

    output_base, _ = os.path.splitext(worker_obs_out)
    pd.DataFrame(name_manifest).to_csv(f"{output_base}_name_manifest.csv", index=False)

if __name__ == "__main__":
    main()
