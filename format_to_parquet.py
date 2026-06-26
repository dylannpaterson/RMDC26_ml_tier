import argparse
import os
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
    header_rows = {}
    with open(filename, "r") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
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
        
        has_header = False
        with open(filename, "r") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                parts = line.split()
                if parts:
                    try:
                        float(parts[0])
                        has_header = False
                    except ValueError:
                        has_header = True
                break

        if has_header:
            lc = pd.read_csv(filename, sep=r'\s+', comment='#', engine='python')
        else:
            lc = pd.read_csv(filename, sep=r'\s+', comment='#', header=None, engine='python')
            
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
            
            bjd_col_idx = None
            for col in lc.columns:
                if pd.api.types.is_numeric_dtype(lc[col]):
                    median_val = lc[col].median()
                    if median_val > 1000000:
                        bjd_col_idx = col
                        break
            
            if bjd_col_idx is None and 10 in lc.columns:
                bjd_col_idx = 10
                
            if bjd_col_idx is not None:
                col_map[bjd_col_idx] = "BJD"
            
            col_map[17] = "parallax_shift_x"
            col_map[18] = "parallax_shift_y"
            col_map[19] = "parallax_shift_z"
                
            lc.rename(columns=col_map, inplace=True)
            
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
    f_safe = np.maximum(flux, 1e-5)
    m0 = ms + 2.5*np.log10(fs)
    mag = m0 - 2.5*np.log10(f_safe)
    mag_err = (2.5/np.log(10)) * (flux_err/f_safe)
    return mag, mag_err

def calc_shifted_mag(flux, flux_err, ms, fs):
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
        scale_uJy = 3.631e9 * 10**(-m0_filt / 2.5) if np.isfinite(m0_filt) else 1.0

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
    
    # Restored directory scanner for missing event lists
    all_metas = []
    for s in sim_pairs:
        gulls_out_dir = s.get('dir')
        event_list_path = s.get('event_list')
        if event_list_path and os.path.exists(event_list_path):
            all_metas.append(pd.read_csv(event_list_path, sep=r'\s+', header=0))
        else:
            print(f"No event list found for {gulls_out_dir}, scanning recursively for .lc files...")
            events_found = []
            if gulls_out_dir and os.path.exists(gulls_out_dir):
                for root, dirs, files in os.walk(gulls_out_dir):
                    for fn in files:
                        if fn.endswith((".lc", ".det.lc", ".all.lc")):
                            base_fn = fn.split('.', 1)[0]
                            parts = base_fn.split('_')
                            if len(parts) >= 4:
                                runname_val = "_".join(parts[:-3])
                                subrun_str = parts[-3]
                                field_str = parts[-2]
                                eid_str = parts[-1]
                                try: subrun_val = int(subrun_str)
                                except ValueError: subrun_val = subrun_str
                                try: field_val = int(field_str)
                                except ValueError: field_val = field_str
                                try: eid_val = int(eid_str)
                                except ValueError: eid_val = eid_str
                                events_found.append({'runname': runname_val, 'subrun': subrun_val, 'field': field_val, 'event': eid_val, 'det_type': '1S'})
            if not events_found:
                all_metas.append(pd.DataFrame(columns=['runname', 'subrun', 'field', 'event', 'det_type']))
            else:
                all_metas.append(pd.DataFrame(events_found))

    total_events = sum(len(m) for m in all_metas)
    all_ids = np.arange(3000, 3000 + total_events)
    id_map = []
    cursor = 0
    for m in all_metas:
        id_map.append(all_ids[cursor : cursor + len(m)])
        cursor += len(m)

    master_meta_cols = set()
    print("Pre-scanning HDF5 files for metadata schema...")
    for s in sim_pairs:
        sim_hdf_paths = s.get('hdf5', [])
        if isinstance(sim_hdf_paths, str): sim_hdf_paths = [sim_hdf_paths]
        for hdf_p in sim_hdf_paths:
            if os.path.exists(hdf_p):
                try:
                    # OOM Patch: stop=0 reads only headers, avoiding massive RAM spikes
                    master_meta_cols.update(pd.read_hdf(hdf_p, 'out', stop=0).columns)
                except Exception as e:
                    print(f"Warning: Failed to read HDF5 schema from {hdf_p}: {e}")
    
    master_meta_cols.update(['name', 'event_id', 'sim_label', 'extinction_F146', 'extinction_F087', 'extinction_F213'])
    master_meta_cols = sorted(list(master_meta_cols))

    out_cols = ["event_id", "epoch_id", "filt", "flux_uJy", "flux_err_uJy", "saturation_flag"]
    SEASONS = [(41.25, 111.74), (226.25, 296.75), (406.25, 476.75), (1322.25, 1392.75), (1502.25, 1572.75), (1687.25, 1757.75)]
    
    src_list = pd.DataFrame()
    if hasattr(args, 'sources_file') and args.sources_file:
        src_list_path = os.path.join(args.gulls_stars_dir, args.sources_file)
        if os.path.exists(src_list_path):
            src_list = pd.read_csv(src_list_path, sep=r'\s+', header=None)
            src_list.columns = ['field', 'l', 'b', 'l_sep', 'b_sep', 'solid_angle', 'filename']

    cat_cache = {}
    name_manifest = []
    flat_task_counter = -1

    if args.n_workers and args.n_workers > 1:
        output_base, output_ext = os.path.splitext(args.output)
        worker_obs_out = f"{output_base}.part{args.worker_index:03d}_obs{output_ext}"
        worker_meta_out = f"{output_base}.part{args.worker_index:03d}_meta{output_ext}"
        worker_epoch_out = f"{output_base}.part{args.worker_index:03d}_epoch{output_ext}"
    else:
        output_base, output_ext = os.path.splitext(args.output)
        worker_obs_out = f"{output_base}_obs{output_ext}"
        worker_meta_out = f"{output_base}_meta{output_ext}"
        worker_epoch_out = f"{output_base}_epoch{output_ext}"

    global_epoch_map = {}
    next_epoch_id = 0
    
    obs_buffer = []
    meta_buffer = []
    epoch_buffer = []
    CHUNK_SIZE = 100 

    if args.sanity_plots_dir: os.makedirs(args.sanity_plots_dir, exist_ok=True)
    sanity_plot_count = 0

    obs_writer = None
    meta_writer = None
    epoch_writer = None

    for sim_idx in range(len(sim_pairs)):
        s = sim_pairs[sim_idx]
        meta = all_metas[sim_idx]
        gulls_out_dir = s.get('dir')
        
        sim_hdf_cache = {}
        for i, row in meta.iterrows():
            row_idx = meta.index.get_loc(i)
            flat_task_counter += 1
            if args.n_workers and args.n_workers > 1 and flat_task_counter % args.n_workers != args.worker_index: continue

            runname, subrun, field, event_id = row['runname'], row['subrun'], row['field'], row['event']
            label = row['det_type'][:2]
            
            lc_full_path = None
            if gulls_out_dir and os.path.exists(gulls_out_dir):
                for root, dirs, files in os.walk(gulls_out_dir):
                    for fn in files:
                        if fn.startswith(f"{runname}_{subrun}_{field}_{event_id}") and fn.endswith((".lc", ".det.lc", ".all.lc")):
                            lc_full_path = os.path.join(root, fn)
                            break
                    if lc_full_path: break
            if not lc_full_path: continue

            hdf_key = (gulls_out_dir, runname)
            if hdf_key not in sim_hdf_cache:
                sim_hdf_paths = s.get('hdf5', [])
                if isinstance(sim_hdf_paths, str): sim_hdf_paths = [sim_hdf_paths]
                found_hdf = False
                for hdf_p in sim_hdf_paths:
                    if os.path.exists(hdf_p):
                        df_out = pd.read_hdf(hdf_p, 'out')
                        q_col = 'Planet_0_q' if 'Planet_0_q' in df_out.columns else 'Planet_q'
                        
                        # Drop infinites
                        df_out = df_out[df_out[q_col] != np.inf]
                        
                        # OOM Patch: Aggressively trim RAM by keeping only events required by this worker
                        if 'EventID' in df_out.columns:
                            needed_events = meta['event'].astype(df_out['EventID'].dtype)
                            df_out = df_out[df_out['EventID'].isin(needed_events)]
                            
                        sim_hdf_cache[hdf_key] = df_out
                        found_hdf = True
                        import gc; gc.collect()
                        break
                if not found_hdf: continue
            if hdf_key not in sim_hdf_cache: continue

            event_meta = sim_hdf_cache[hdf_key]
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
            
            event = event_meta[(event_meta['SubRun'] == subrun_query) & (event_meta['Field'] == field_query) & (event_meta['EventID'] == event_id_query)]
            if event.empty: continue
            event = event.iloc[0]

            flatchi2 = event['ObsGroup_0_flatchi2'] if 'ObsGroup_0_flatchi2' in event else 1000.0
            delta_chi2_pspl = event['ObsGroup_0_chi2'] if 'ObsGroup_0_chi2' in event else 500.0
            t0_sim = event['t0lens1']
            is_low_significance, is_out_of_season = flatchi2 < 500, not any(seas_s <= t0_sim <= e for seas_s, e in SEASONS)

            lc, lc_params = load_lightcurve(lc_full_path)
            if "Source2_x_thE" in lc.columns and "Source_x_thE" in lc.columns:
                fs2 = lc_params.get("fs2", {})
                if any(v > 1e-5 for v in fs2.values()) or ( "Source2_relative_flux" in lc.columns and (lc["Source2_relative_flux"] > 1e-5).any()):
                    thE_mas = 1.0
                    with open(lc_full_path, "r") as fh:
                        for line in fh:
                            if not line.startswith("#"): break
                            if "#Astrometry_Frame:" in line:
                                for p in line.split():
                                    if "thE_mas=" in p: thE_mas = float(p.split("=")[1]); break
                    if np.sqrt((lc["Source2_x_thE"].iloc[0]-lc["Source_x_thE"].iloc[0])**2 + (lc["Source2_y_thE"].iloc[0]-lc["Source_y_thE"].iloc[0])**2)*thE_mas > 330.0: continue

            anon_name = f"RMDC26_{id_map[sim_idx][row_idx]:06d}"
            event_id_int = int(anon_name.split('_')[1])
            name_manifest.append({"name": anon_name, "sim_idx": sim_idx + 1, "event_list": s.get('event_list'), "gulls_out_dir": gulls_out_dir, "runname": runname, "subrun": subrun, "field": field, "event_id": event_id, "lc_name": os.path.basename(lc_full_path)})
            
            # We will populate meta_row after event_AKs is calculated below

            lc["name"], lc["label"], lc["filt"] = anon_name, label, lc["observatory_code"].map(OBS_TO_FILT)
            lc["l_deg"], lc["b_deg"] = event["galactic_l"], event["galactic_b"]
            lc["ra_deg"], lc["dec_deg"] = lb2rd(event["galactic_l"], event["galactic_b"])
            lc["is_low_significance"], lc["delta_chi2_pspl"], lc["is_out_of_season"] = is_low_significance, delta_chi2_pspl, is_out_of_season

            event_AKs = 0.0
            if not src_list.empty:
                match_mask = (src_list['field'].astype(str) == str(field))
                if not match_mask.any():
                    try: match_mask = (src_list['field'].astype(float) == float(field))
                    except: pass
                if match_mask.any():
                    cat_fn = src_list[match_mask]['filename'].values[0]
                    if cat_fn not in cat_cache:
                        cp = os.path.join(args.gulls_stars_dir, cat_fn)
                        if os.path.exists(cp): cat_cache[cat_fn] = pd.read_csv(cp, sep=r'\s+', header=0)
                    if cat_fn in cat_cache:
                        cat = cat_cache[cat_fn]
                        sid_col = 'SourceID' if 'SourceID' in event else ('Source_ID' if 'Source_ID' in event else None)
                        if sid_col is not None:
                            sid = int(event[sid_col])
                            match = cat[cat['ID'] == sid]
                            if not match.empty: event_AKs = match['A_Ks'].values[0]

            meta_row = event.copy()
            meta_row['name'] = anon_name
            meta_row['event_id'] = event_id_int
            meta_row['sim_label'] = s.get('sim_label', s.get('name', 'unknown'))
            for f_name in FILTERS:
                meta_row[f'extinction_{f_name}'] = AKs_ARoman(event_AKs, f_name)
            meta_buffer.append(meta_row)

            event_dfs = []
            is_glitched = False
            for filt_name, lc_filt in lc.groupby("filt"):
                lc_filt = lc_filt.copy().reset_index(drop=True)
                fs1, fs2, ms1 = lc_params["fs1"][filt_name], lc_params["fs2"][filt_name], lc_params["mag_src1"][filt_name]
                m0 = ms1 + 2.5*np.log10(fs1)
                lc_filt["m0"], lc_filt["fs1"] = m0, fs1
                h_filt = {"F146": "W146", "F087": "Z087", "F213": "K213"}.get(filt_name)
                m_lens = event[f"Lens_{h_filt}"] if h_filt and f"Lens_{h_filt}" in event else np.nan
                lc_filt["mag_lens"] = m_lens
                if lc["measured_relative_flux"].min() < 0:
                    lc_filt["mag_novar"], lc_filt["mag_err_novar"] = calc_shifted_mag(lc_filt["measured_relative_flux"], lc_filt["measured_relative_flux_error"], ms1, fs1)
                else:
                    lc_filt["mag_novar"], lc_filt["mag_err_novar"] = calc_mag(lc_filt["measured_relative_flux"], lc_filt["measured_relative_flux_error"], ms1, fs1)
                if "true_relative_flux" in lc_filt.columns:
                    lc_filt["true_mag"] = ms1 + 2.5 * np.log10(fs1) - 2.5 * np.log10(np.maximum(lc_filt["true_relative_flux"], 1e-5))
                scale_uJy = 3.631e9 * 10**(-m0 / 2.5)
                lc_filt["flux_uJy"] = scale_uJy * lc_filt["measured_relative_flux"].values
                lc_filt["flux_err_uJy"] = scale_uJy * lc_filt["measured_relative_flux_error"].values
                lc_filt["mag"], lc_filt["mag_err"] = calc_mag(lc_filt["measured_relative_flux"], lc_filt["measured_relative_flux_error"], ms1, fs1)
                is_glitched = bool((lc_filt["saturation_flag"] > 0).any()) if "saturation_flag" in lc_filt.columns else False
                lc_filt.rename(columns={"BJD": "bjd", "parallax_shift_x": "obs_x", "parallax_shift_y": "obs_y", "parallax_shift_z": "obs_z"}, inplace=True)
                if "saturation_flag" not in lc_filt.columns: lc_filt["saturation_flag"] = np.nan
                event_dfs.append(lc_filt)
            
            if event_dfs:
                combined_event_df = pd.concat(event_dfs, ignore_index=True)
                combined_event_df["is_glitched"] = is_glitched
                if args.sanity_plots_dir and _HAVE_MPL and (args.max_sanity_plots is None or sanity_plot_count < args.max_sanity_plots):
                    make_sanity_plot(anon_name, os.path.basename(lc_full_path), combined_event_df, args.sanity_plots_dir)
                    sanity_plot_count += 1
                
                # Original Epoch processing logic
                epoch_cols = ["bjd", "obs_x", "obs_y", "obs_z"]
                event_epochs = combined_event_df[epoch_cols].drop_duplicates()
                for _, e_row in event_epochs.iterrows():
                    e_tuple = tuple(e_row)
                    if e_tuple not in global_epoch_map:
                        global_epoch_map[e_tuple] = next_epoch_id
                        epoch_buffer.append({"epoch_id": next_epoch_id, "bjd": e_row["bjd"], "obs_x": e_row["obs_x"], "obs_y": e_row["obs_y"], "obs_z": e_row["obs_z"]})
                        next_epoch_id += 1
                
                combined_event_df["epoch_id"] = combined_event_df[epoch_cols].apply(tuple, axis=1).map(global_epoch_map)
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
                import gc; gc.collect()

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