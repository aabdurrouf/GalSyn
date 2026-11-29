import h5py
import os, sys
import numpy as np
from astropy.io import fits
from .imgutils import *
from .utils import *
from .dust import *
from .agn import (build_agn_pixel_sources as agn_build_pixel_sources, collect_agn_pixel_results as agn_collect_pixel_results,
                  append_agn_hdus as agn_append_hdus, L_SUN_ERG_S as agn_L_SUN_ERG_S, AGN_TYPE2_AV)
from . import dust_emission as dustem
from joblib import Parallel, delayed, dump, load
from tqdm.auto import tqdm
from tqdm_joblib import tqdm_joblib
import multiprocessing
from scipy.interpolate import interp1d, RegularGridInterpolator
from scipy.integrate import simpson
import importlib.resources
from scipy.ndimage import zoom
import warnings
import tempfile
import shutil
import gc

BAGPIPES_Z_SUN = 0.02
CALIB_Z_SUN = 0.019      # Z_sun of the dust column in the los_physical calibration (FSPS): the same gas gets the same dust whatever the SSP code
DUMP_PATH = os.environ.get('GALSYN_STAR_DUMP')                     # per-star export (off unless set)
_DUMP_SPLIT = bool(os.environ.get('GALSYN_DUMP_SPLIT'))                              # the per-star export also stores L_cont and L_neb separately + stellar Z and mass
_NEB_IMG = os.environ.get('GALSYN_NEB_IMAGES')                                    # also write nebular-only filter images NEB_<F> / NEBDUST_<F>; value = filter-name prefix ('*' = all filters); off unless set
def _neb_sel(f): return bool(_NEB_IMG) and (_NEB_IMG == '*' or f.startswith(_NEB_IMG))
_NO_NEB = bool(os.environ.get('GALSYN_NO_NEBULAR'))                                  # drop the nebular emission (stellar continuum only), as in a SKIRT run with FSPS stars only
_BC_METHOD, _BC_FCOV, _BC_T = 'power_law', BC_COVERING_DEFAULT_FCOV, None     # birth-cloud option (set per worker in init_worker)
_PHYS = None    # parameters + kappa(ssp_wave) of dust_method='los_physical' (set per worker in init_worker)
_SFRAV_K = None  # (log_AV grid, A_lambda/A_V on ssp_wave) of the los_physical effective curve for dust_method='sfr_AV'


def _sfrav_al(av):
    """A_lambda on ssp_wave of the los_physical effective curve for sfr_AV: A_V k(lambda; A_V), linear in log A_V."""
    _x = float(np.clip(np.interp(np.log10(av), _SFRAV_K[0], np.arange(_SFRAV_K[0].size)), 0, _SFRAV_K[0].size - 1.000001)); _i = int(_x); _t = _x - _i
    return av * ((1.0 - _t) * _SFRAV_K[1][_i] + _t * _SFRAV_K[1][_i + 1])
_IR_EXT = False # SSP grid extends past 3.1 um: galaxy curves -> IR extinction law beyond 2.2 um, birth-cloud covering -> transparent (set in init_worker)
_FAST_FILT = os.environ.get('GALSYN_FAST_FILTERS', '1') != '0'   # filter-matrix band fluxes (0 = original filtering() calls)
_FILT_W, _NEB_ROWS, _DL_CM, _LSUN_ERG = None, None, None, None
_SSP_CACHE_ON = os.environ.get('GALSYN_SSP_CACHE', '1') != '0'      # persistent float32 memmap of the SSP grid
_SSP_CACHE_ROOT = os.environ.get('GALSYN_SSP_CACHE_DIR', os.path.join(os.path.expanduser('~'), '.cache', 'galsyn_ssp'))
_VEC_STARS = os.environ.get('GALSYN_VEC_STARS', '1') != '0'          # all stars of a pixel at once (images mode)
_VEC_SPECTRA = os.environ.get('GALSYN_VEC_SPECTRA', '1') != '0'      # spectra mode through _stars_vectorized too
_VEC_BLOCK = int(os.environ.get('GALSYN_VEC_BLOCK', '2000'))          # stars per block (bounds the (n_star, n_wave) work arrays)
_LOKY_LEAK_MB = float(os.environ.get('GALSYN_LOKY_LEAK_MB', '1e6'))   # loky restarts a worker whose RSS grew > 300 MB (memmapped SSP pages count): raise it


def _ssp_cache_dir(ssp_filepath):
    """Cache folder of the float32 SSP memmaps, keyed on the h5 file (absolute path, size, mtime)."""
    import hashlib
    st = os.stat(ssp_filepath)
    key = hashlib.sha1(f'{os.path.abspath(ssp_filepath)}|{st.st_size}|{st.st_mtime_ns}'.encode()).hexdigest()[:16]
    return os.path.join(_SSP_CACHE_ROOT, os.path.splitext(os.path.basename(ssp_filepath))[0] + '_' + key)


def _ssp_cache_publish(tmp_dir, cache_dir):
    """Move a freshly dumped set of memmaps into the cache (atomic rename; if another run published first, use that one)."""
    os.makedirs(os.path.dirname(cache_dir), exist_ok=True)
    open(os.path.join(tmp_dir, 'complete'), 'w').close()
    try:
        shutil.move(tmp_dir, cache_dir) if not os.path.exists(cache_dir) else shutil.rmtree(tmp_dir)
    except OSError:
        if not os.path.exists(os.path.join(cache_dir, 'complete')):
            raise
    return cache_dir
_DE = None      # dust-emission module (add_dust_emission=True): per-worker setup from _init_dust_emission_worker, None when off
STAR_DUMP_EDGES = np.logspace(np.log10(1000.0), np.log10(30000.0), 65)   # 64 log-spaced rest-frame bins [Angstrom]
_DUMP_BANDCACHE = {}
def _dump_band_setup(wave):
    key = (wave.shape[0], float(wave[0]), float(wave[-1]))
    if key not in _DUMP_BANDCACHE:
        dl = np.gradient(wave)
        i0, i1 = np.searchsorted(wave, STAR_DUMP_EDGES[:-1]), np.searchsorted(wave, STAR_DUMP_EDGES[1:])
        cdl = np.concatenate([[0.0], np.cumsum(dl)])
        _DUMP_BANDCACHE[key] = (dl, i0, i1, cdl, np.maximum(cdl[i1] - cdl[i0], 1e-30))
    return _DUMP_BANDCACHE[key]
from functools import lru_cache

@lru_cache(maxsize=1)
def _load_eff_v_filter():
    """Johnson-Cousins V transmission curve (Angstrom, shipped in galsyn/data) used for the effective A_V maps."""
    d = np.loadtxt(str(importlib.resources.files('galsyn.data').joinpath('johnson_cousins_V.txt')))
    return d[:, 0], d[:, 1]

# Conversion factor: (Atoms per Msun) / (cm3 per kpc3)
# (1.189e57) / (2.938e64) = 4.047e-8
MASS_VOL_TO_NH = 4.047e-8

# Global variables for SSP data
ssp_wave = None
ssp_ages_gyr = None
ssp_logzsol_grid = None
ssp_stellar_mass_grid = None
ssp_stellar_continuum_grid = None 
ssp_nebular_emission_grid = None 
ssp_logu_grid = None   

_global_ssp_stellar_mass_interpolator = None
_global_ssp_stellar_continuum_interpolator = None
_global_ssp_nebular_emission_interpolator = None

# Global worker variables
igm_trans = None
snap_z = None
pix_area_kpc2 = None
igm_type = None
dust_index_bc = None
t_esc = None
dust_eta = None
dust_law = None

func_interp_dust_index = None
func_interp_bump_amp = None
func_interp_bump_dwave = None
dust_Alambda_per_AV = None

ssp_interpolation_method = 'nearest'

_worker_scale_dust_tau = None
ssp_code_z_sun = BAGPIPES_Z_SUN      # Z_sun of the SSP grid (file attribute z_sun): stellar and gas metallicities in solar units
_dust_z_sun = BAGPIPES_Z_SUN         # Z_sun of the dust column: ssp_code_z_sun, or CALIB_Z_SUN for dust_method='los_physical'
output_pixel_spectra_flag = False
_worker_output_obs_wave_grid = None 

_worker_filters = None
_worker_filter_transmission = None
_worker_filter_wave_eff = None
_worker_cosmo = None
_worker_stars_mass = None
_worker_stars_age = None
_worker_stars_zmet = None
_worker_stars_init_mass = None
_worker_stars_vel_los_proj = None
_worker_stars_coords = None 
_worker_gas_mass = None
_worker_gas_sfr_inst = None
_worker_gas_zmet = None
_worker_gas_log_temp = None
_worker_gas_mass_H = None
_worker_gas_vel_los_proj = None
_worker_gas_coords = None

_lw_wave_min_rest = 500.0 
_lw_wave_max_rest = 30000.0


def calculate_local_logu(sfr_pixel, nH_local, log_xi_ion=25.39, epsilon=0.3):
    """
    Calculates the ionization parameter log10(U).
    
    Parameters:
    -----------
    sfr_pixel : float
        Instantaneous star formation rate in the pixel (Msun/yr).
    nH_local : float
        Local hydrogen number density (or electron density n_e) in cm^-3.
    log_xi_ion : float, optional
        Ratio-based ionizing photon production efficiency in log10(erg^-1 Hz).
        Default to 25.39.
    epsilon : float, optional
        Volume filling factor of the H II region (dimensionless). Default is 0.3.
        
    Returns:
    --------
    float
        The base-10 logarithm of the ionization parameter U.
    """
    if sfr_pixel <= 0 or nH_local <= 0:
        return -4.0 
    
    # Constant k derived from physical constants: (3 * alpha_B^2 / (16 * pi * c^3))^(1/3)
    # Value: ~5.296e-20 cm * s^(1/3)
    k = np.float64(5.296e-20)

    # 1. Convert ratio-based xi_ion (erg^-1 Hz) to rate-based Q/SFR (photons/s per Msun/yr)
    # Using the rescaled Kennicutt 1998 conversion for Chabrier IMF:
    # L_uv / SFR = 1.28e28 (erg/s/Hz) / (Msun/yr)
    l_uv_per_sfr = np.float64(1.28e28)
    xi_ion_ratio = np.power(10.0, np.float64(log_xi_ion))
    
    # Q_per_sfr is the number of ionizing photons/s produced per 1 Msun/yr
    q_per_sfr = xi_ion_ratio * l_uv_per_sfr

    # Calculate the total ionizing photon rate Q (s^-1) for the pixel
    Q = np.float64(sfr_pixel) * q_per_sfr
    
    # Analytical calculation of U
    U = k * (np.float64(nH_local) * Q * (np.float64(epsilon)**2))**(1/3)
    
    # Returns log10(U), clipped to standard physical ranges found in high-z samples
    return np.log10(np.clip(U, 1e-4, 1e-1))


def _rebin_weights(n_in, factor):
    """Overlap matrix W (n_out x n_in) for rebin_map: W[j, i] = fraction of working pixel i inside output pixel j. Output pixel j covers
    working-pixel coordinates [j*factor, (j+1)*factor) from the same corner, so output pixels are exactly `factor` working pixels wide
    (= pix_kpc). n_out = round(n_in / factor), as scipy.ndimage.zoom gave before; working pixels beyond the last output pixel (when the
    division is rounded down) are added to the last one, so every column of W sums to 1."""
    n_out = max(int(round(n_in * (1.0 / factor))), 1)      # same output size as scipy.ndimage.zoom(..., 1/factor)
    lo_in, hi_in = np.arange(n_in, dtype=float), np.arange(1, n_in + 1, dtype=float)
    lo_out, hi_out = np.arange(n_out, dtype=float) * factor, np.arange(1, n_out + 1, dtype=float) * factor
    hi_out[-1] = max(hi_out[-1], float(n_in))
    w = np.clip(np.minimum(hi_out[:, None], hi_in[None, :]) - np.maximum(lo_out[:, None], lo_in[None, :]), 0.0, None)
    return w / w.sum(axis=0, keepdims=True)


def rebin_map(data, factor, mode='sum'):
    """
    Rebins a 2D or 3D array (Y, X[, ...]) from the working grid to the output grid, `factor` = output / working pixel size.
    Exact area-overlap rebinning : each working pixel is shared among the output pixels it overlaps,
    in proportion to the overlap area, so flux stays where it is (a point source ends up in one output pixel, or at most 2 x 2 for a
    non-integer factor). Replaces the former bilinear scipy.ndimage.zoom + global rescaling, which lost most of a single bright working
    pixel (an AGN) on odd working grids and spread it over the whole image. For an even working grid and factor 2 both give the same
    2 x 2 block sum.

    'sum'  : flux / mass per output pixel (total conserved; NaN counted as 0).
    'mean' : area-weighted mean of the working pixels that hold data (non-zero, non-NaN); 0 where none does.

    Units: 'sum' is only for quantities that add up over area: flux per pixel (F_lambda or F_nu), luminosity, mass, SFR. GalSyn rebins
    images in erg/s/cm2/A per pixel and converts to flux_unit (MJy/sr, nJy, AB mag) only afterwards, with the output pixel area. A map
    in surface-brightness units (e.g. MJy/sr) or magnitudes must be converted to flux per pixel first (or, for surface brightness,
    rebinned with 'mean'); passing it to 'sum' directly gives wrong values.
    """
    if factor == 1.0:
        return data
    data = np.asarray(data, dtype=float)
    wy, wx = _rebin_weights(data.shape[0], factor), _rebin_weights(data.shape[1], factor)

    def _apply(a):
        return np.einsum('jy,yx...,ix->ji...', wy, a, wx, optimize=True)

    if mode == 'mean':
        mask = (data != 0) & (~np.isnan(data))
        sum_val = _apply(np.where(mask, data, 0.0))
        count_val = _apply(mask.astype(float))
        return np.divide(sum_val, count_val, out=np.zeros_like(sum_val), where=count_val > 0)
    elif mode == 'sum':
        return _apply(np.nan_to_num(data, nan=0.0))
    raise ValueError("mode must be 'sum' or 'mean'.")


def _load_filter_transmission_from_paths(filters_list, filter_transmission_path_dict):
    filter_transmission_data = {}
    filter_wave_pivot_data = {}
    for f_name in filters_list:
        file_path = filter_transmission_path_dict[f_name]
        data = np.loadtxt(file_path)
        wave, trans = data[:, 0], data[:, 1]
        filter_transmission_data[f_name] = {'wave': wave, 'trans': trans}
        num = simpson(wave * trans, wave)
        den = simpson(np.where(wave != 0, trans / wave, 0), wave)
        filter_wave_pivot_data[f_name] = np.sqrt(num / den) if den > 0 else np.nan
    return filter_transmission_data, filter_wave_pivot_data

def init_worker(ssp_code_val, snap_z_val, pix_area_kpc2_val, filters_list_val, filter_transmission_path_val,
                igm_type_val, dust_index_bc_val, dust_index_val, t_esc_val, dust_eta_val, precomputed_scale_dust_tau_val,
                cosmo_str_val, dust_law_val, bump_amp_val, bump_dwave_val,
                salim_a0_val, salim_a1_val, salim_a2_val, salim_a3_val, salim_RV_val, salim_B_val, 
                stars_mass_arr, stars_age_arr, stars_zmet_arr, stars_init_mass_arr, 
                stars_vel_los_proj_arr, stars_coords_arr, gas_mass_arr, gas_sfr_inst_arr, gas_zmet_arr, 
                gas_log_temp_arr, gas_mass_H_arr, gas_vel_los_proj_arr, gas_coords_arr, 
                ssp_interpolation_method_val='nearest', output_pixel_spectra_val=False, 
                output_obs_wave_grid_val=None, dust_method_val='los', av_sfrden_relation_val=None, 
                max_dist_neb_val=0.5, log_xi_ion_val=25.39, epsilon_val=0.3, 
                ssp_mmap_path=None, ssp_meta=None, bc_method_val='power_law', bc_fcov_val=BC_COVERING_DEFAULT_FCOV,
                dust_emission_val=None): 
    
    global ssp_wave, ssp_ages_gyr, ssp_logzsol_grid, ssp_logu_grid, ssp_stellar_mass_grid, ssp_code_z_sun, _dust_z_sun
    global ssp_stellar_continuum_grid, ssp_nebular_emission_grid 
    global _global_ssp_stellar_continuum_interpolator, _global_ssp_nebular_emission_interpolator, _global_ssp_stellar_mass_interpolator
    global igm_trans, snap_z, pix_area_kpc2
    global igm_type, dust_index_bc, t_esc, dust_eta, dust_law
    global salim_a0, salim_a1, salim_a2, salim_a3, salim_RV, salim_B, dust_Alambda_per_AV
    global func_interp_dust_index, func_interp_bump_amp, func_interp_bump_dwave
    global ssp_interpolation_method, output_pixel_spectra_flag, _worker_output_obs_wave_grid 
    global _worker_filters, _worker_filter_transmission, _worker_filter_wave_eff, _worker_cosmo
    global _worker_scale_dust_tau, _worker_stars_mass, _worker_stars_age, _worker_stars_zmet, _worker_stars_init_mass, _worker_stars_vel_los_proj, _worker_stars_coords
    global _worker_gas_mass, _worker_gas_sfr_inst, _worker_gas_zmet, _worker_gas_log_temp, _worker_gas_mass_H, _worker_gas_vel_los_proj, _worker_gas_coords
    global _worker_dust_method, func_interp_av_sfrden, _worker_max_dist_neb
    global _worker_log_xi_ion, _worker_epsilon

    try:      # loky's leak check counts the touched pages of the SSP memmap and keeps restarting workers
        from joblib.externals.loky import process_executor as _pe
        _pe._MAX_MEMORY_LEAK_SIZE = max(_pe._MAX_MEMORY_LEAK_SIZE, int(_LOKY_LEAK_MB * 1e6))
    except Exception:
        pass
    # Map worker arrays
    _worker_stars_mass, _worker_stars_age, _worker_stars_zmet = stars_mass_arr, stars_age_arr, stars_zmet_arr
    _worker_stars_init_mass, _worker_stars_vel_los_proj, _worker_stars_coords = stars_init_mass_arr, stars_vel_los_proj_arr, stars_coords_arr
    _worker_gas_mass, _worker_gas_sfr_inst, _worker_gas_zmet = gas_mass_arr, gas_sfr_inst_arr, gas_zmet_arr
    _worker_gas_log_temp, _worker_gas_mass_H, _worker_gas_vel_los_proj, _worker_gas_coords = gas_log_temp_arr, gas_mass_H_arr, gas_vel_los_proj_arr, gas_coords_arr
    _worker_max_dist_neb = max_dist_neb_val
    _worker_log_xi_ion = log_xi_ion_val
    _worker_epsilon = epsilon_val

    # Basic setup
    snap_z, pix_area_kpc2 = snap_z_val, pix_area_kpc2_val
    dust_law = dust_law_val
    dust_index_bc, t_esc, dust_eta, _worker_scale_dust_tau = dust_index_bc_val, t_esc_val, dust_eta_val, precomputed_scale_dust_tau_val
    igm_type = igm_type_val      # was never assigned, so every run used Inoue+14 whatever igm_type was
    _worker_cosmo = define_cosmo(cosmo_str_val)
    ssp_interpolation_method = ssp_interpolation_method_val
    _worker_filters = filters_list_val
    _worker_filter_transmission, _worker_filter_wave_eff = _load_filter_transmission_from_paths(_worker_filters, filter_transmission_path_val)
    output_pixel_spectra_flag = output_pixel_spectra_val
    #_worker_output_obs_wave_grid = np.asarray(output_obs_wave_grid_val) if isinstance(output_obs_wave_grid_val, tuple) else output_obs_wave_grid_val
    _worker_output_obs_wave_grid = np.asarray(output_obs_wave_grid_val)

    # Dust Framework Setup
    _worker_dust_method = dust_method_val
    global _BC_METHOD, _BC_FCOV, _BC_T
    _BC_METHOD, _BC_FCOV, _BC_T = bc_method_val, float(bc_fcov_val), None      # birth clouds: 'power_law' (eta, dust_index_bc) or 'covering' 
    global _PHYS
    _PHYS = dict(av_sfrden_relation_val) if _worker_dust_method == 'los_physical' else None      # physical law (dust.PHYSICAL_CONTINUUM_V1); kappa set below once ssp_wave is known
    global _SFRAV_K
    _SFRAV_K = None
    if _worker_dust_method == 'sfr_AV' and isinstance(av_sfrden_relation_val, dict):
        _r = av_sfrden_relation_val       # 'clamp' (built-in table): hold the end values instead of extrapolating
        func_interp_av_sfrden = interp1d(_r['log_SFR_density'], _r['log_AV'], bounds_error=False,
                                         fill_value=(_r['log_AV'][0], _r['log_AV'][-1]) if _r.get('clamp', False) else 'extrapolate')
        if _r.get('curve', 'dust_law') == 'physical': _SFRAV_K = ('pending', float(_r.get('pix_kpc', 0.25)))

    # Load metadata passed from the main process and memory-map the large arrays
    ssp_wave = ssp_meta['wave']
    ssp_ages_gyr = ssp_meta['ages']
    ssp_logzsol_grid = ssp_meta['logzsol']
    ssp_logu_grid = ssp_meta['logu']
    ssp_code_z_sun = ssp_meta['z_sun']
    _dust_z_sun = CALIB_Z_SUN if _worker_dust_method == 'los_physical' else ssp_code_z_sun
    ssp_stellar_continuum_grid = load(os.path.join(ssp_mmap_path, 'cont.mmap'), mmap_mode='r')
    ssp_nebular_emission_grid = load(os.path.join(ssp_mmap_path, 'neb.mmap'), mmap_mode='r')
    ssp_stellar_mass_grid = load(os.path.join(ssp_mmap_path, 'mass.mmap'), mmap_mode='r')

    # Initialize interpolators only after data is loaded
    method = ssp_interpolation_method_val if ssp_interpolation_method_val in ['linear', 'cubic'] else None
    if method:
        grid_coords = (ssp_ages_gyr, ssp_logzsol_grid, ssp_logu_grid)
        _global_ssp_stellar_continuum_interpolator = RegularGridInterpolator(grid_coords, ssp_stellar_continuum_grid, method=method, bounds_error=False, fill_value=None)
        _global_ssp_nebular_emission_interpolator = RegularGridInterpolator(grid_coords, ssp_nebular_emission_grid, method=method, bounds_error=False, fill_value=None)
        _global_ssp_stellar_mass_interpolator = RegularGridInterpolator(grid_coords, ssp_stellar_mass_grid, method=method, bounds_error=False, fill_value=None)

    # Unified Option 0 Dust Interpolators
    if dust_law == 0:
        # Dust Index (Slope)
        if isinstance(dust_index_val, dict):
            func_interp_dust_index = interp1d(dust_index_val['AV'], dust_index_val['dust_index'], bounds_error=False, fill_value='extrapolate')
        else:
            func_interp_dust_index = lambda av: dust_index_val

        # Bump Amplitude
        if isinstance(bump_amp_val, dict):
            func_interp_bump_amp = interp1d(bump_amp_val['AV'], bump_amp_val['bump_amp'], bounds_error=False, fill_value='extrapolate')
        else:
            func_interp_bump_amp = lambda av: bump_amp_val

        # Bump Width (micron)
        if isinstance(bump_dwave_val, dict):
            func_interp_bump_dwave = interp1d(bump_dwave_val['AV'], bump_dwave_val['bump_dwave'], bounds_error=False, fill_value='extrapolate')
        else:
            func_interp_bump_dwave = lambda av: bump_dwave_val

    # Tabulated Dust Laws (4-9)
    elif dust_law == 1: dust_Alambda_per_AV = salim18_dust_Alambda_per_AV(ssp_wave, salim_a0_val, salim_a1_val, salim_a2_val, salim_a3_val, salim_B_val, salim_RV_val)
    elif dust_law == 2: dust_Alambda_per_AV = calzetti_dust_Alambda_per_AV(ssp_wave)
    elif dust_law == 3: dust_Alambda_per_AV = smc_gordon2003_dust_Alambda_per_AV(ssp_wave)
    elif dust_law == 4: dust_Alambda_per_AV = lmc_gordon2003_dust_Alambda_per_AV(ssp_wave)
    elif dust_law == 5: dust_Alambda_per_AV = ccm89_dust_Alambda_per_AV(ssp_wave)
    elif dust_law == 6: dust_Alambda_per_AV = fitzpatrick99_dust_Alambda_per_AV(ssp_wave)

    if igm_type == 0: igm_trans = igm_att_madau(ssp_wave * (1.0+snap_z), snap_z)
    else: igm_trans = igm_att_inoue(ssp_wave * (1.0+snap_z), snap_z)
    _init_dust_emission_worker(dust_emission_val)
    global _IR_EXT
    _IR_EXT = bool(ssp_wave[-1] > 31000.0)      # only for SSP grids beyond 3 um (the curves below are not defined/positive there)
    if _PHYS is not None: _PHYS['kappa'] = physical_kappa(ssp_wave, _PHYS)      # grain curve normalised at V on the SSP grid (defined at all wavelengths)
    if _SFRAV_K is not None: _SFRAV_K = sfr_av_curve_table(ssp_wave, _SFRAV_K[1])   # sfr_AV with the los_physical effective curve
    global _FILT_W, _NEB_ROWS, _DL_CM, _LSUN_ERG
    if _FAST_FILT:      # filtering() of every band as one weight vector on the observed SSP grid; D_L once
        from astropy.constants import L_sun
        _FILT_W = filter_weight_matrix(ssp_wave * (1.0 + snap_z), _worker_filters, _worker_filter_transmission)
        _NEB_ROWS = np.array([_neb_sel(f) for f in _worker_filters], dtype=bool)
        _DL_CM, _LSUN_ERG = _worker_cosmo.luminosity_distance(snap_z).to('cm').value, L_sun.to('erg/s').value

def dust_reddening_diffuse_ism(dust_AV, wave, dust_law):
    """Calculates attenuation for Option 0 using interpolators or static laws."""
    if dust_law == 0:
        d_idx = func_interp_dust_index(dust_AV)
        b_amp = func_interp_bump_amp(dust_AV)
        b_w   = func_interp_bump_dwave(dust_AV)
        al = modified_calzetti_dust_Alambda_per_AV(wave, dust_index=d_idx, bump_amp=b_amp, bump_dwave=b_w) * dust_AV
    else:
        al = dust_Alambda_per_AV * dust_AV
    if _IR_EXT:      # SSP grid beyond 3 um: Calzetti-type curves turn negative there; use the IR extinction law beyond 2.2 um (dustem.agn_ir_join)
        al = dustem.agn_ir_join(wave, al, dust_AV)
    return al

def _bc_table_ir_ext(tab):
    """Birth-cloud covering table on an SSP grid beyond 3 um: bc_transmission_table holds its edge value beyond the MAPPINGS table (3 um);
    instead the opacity 1 - T falls like the IR continuum, (1 - T_edge) (lambda / lambda_edge)^-1.75, so T -> 1 smoothly."""
    Zg, T = tab
    from .dust import _BC_TABLE_FILE
    lam_max = float(np.load(_BC_TABLE_FILE)["lam_A"].max())
    m = ssp_wave > lam_max
    if m.any():
        i = np.searchsorted(ssp_wave, lam_max) - 1
        T = T.copy(); T[:, m] = 1.0 - (1.0 - T[:, [i]]) * (ssp_wave[m] / ssp_wave[i])[None, :] ** (-dustem.IR_EXT_SLOPE)
    return Zg, T

def _seqsum(acc, rows):
    """acc + rows[0] + rows[1] + ... in this order (the loop's np.nansum over the list of per-star spectra adds the rows one after
    the other, in float32 in images mode): continuing the running sum across blocks keeps the summation order, hence identical sums."""
    return np.nansum(np.concatenate([acc[None, :], rows], axis=0), axis=0)


_SIMPSON_W = {}
def _simpson_weights(x):
    """Weights v with simpson(y, x=x) == v @ y for any y (scipy's simpson is linear in y); cached per grid."""
    key = (x.size, float(x[0]), float(x[-1]))
    if key not in _SIMPSON_W:
        n, v = x.size, np.zeros(x.size)
        for i0 in range(0, n, 512):                         # identity rows in chunks (bounded memory)
            e = np.zeros((min(512, n - i0), n)); e[np.arange(e.shape[0]), i0 + np.arange(e.shape[0])] = 1.0
            v[i0:i0 + e.shape[0]] = simpson(e, x=x, axis=-1)
        _SIMPSON_W[key] = v
    return _SIMPSON_W[key]


def _interp_rows_shifted(y, D):
    """Row k: interp1d(ssp_wave * D[k], y[k], kind='linear', bounds_error=False, fill_value=0)(ssp_wave).
    Interpolating at lambda on the grid stretched by D is interpolating at lambda / D on the SSP grid itself (the same linear weights up
    to round-off, ~1e-16), so every row is one np.interp call; no interpolator objects. (A fully vectorised searchsorted + gather
    version was 8x slower.)"""
    w = ssp_wave
    return np.array([np.interp(w / d, w, yk, left=0.0, right=0.0) for d, yk in zip(D, np.asarray(y, dtype=float))])


def _neb_velocities(star_ids, star_los_dist, gas_ids, gas_los_dist, block=2000):
    """Per star: mass-weighted LOS velocity of the star-forming gas in front of it and within max_dist_neb (3-D), 0 if none."""
    n = len(star_ids); v = np.zeros(n)
    sf = gas_ids[_worker_gas_sfr_inst[gas_ids] > 0.0]; sfl = gas_los_dist[_worker_gas_sfr_inst[gas_ids] > 0.0]
    if sf.size == 0:
        return v
    gm, gv, gc = _worker_gas_mass[sf].astype(float), _worker_gas_vel_los_proj[sf], _worker_gas_coords[sf]
    for b0 in range(0, n, block):
        sl = slice(b0, min(n, b0 + block))
        d3 = np.linalg.norm(_worker_stars_coords[star_ids[sl]][:, None, :] - gc[None, :, :], axis=2)
        m = (sfl[None, :] < star_los_dist[sl][:, None]) & (d3 < _worker_max_dist_neb)
        msum = np.nansum(np.where(m, gm[None, :], 0.0), axis=1)
        ok = msum > 0
        v[sl] = np.where(ok, np.nansum(np.where(m, (gm * gv)[None, :], 0.0), axis=1) / np.where(ok, msum, 1.0), 0.0)
    return v


def _stars_vectorized(star_ids, star_los_dist, gas_ids, gas_los_dist, dynamic_logu, lw_wave_idx, eff_idx, eff_wv, eff_w, effective_av):
    """the per-star loop of _process_pixel_data for all stars of a pixel at once (images mode, nearest
    SSP lookup, no star dump / dust emission). Same quantities as the loop: summed spectra (with and without dust, nebular-only),
    the effective V-band luminosities, sum of the per-star A_V and the per-star luminosities for the light-weighted maps. The float32
    arithmetic of the loop is kept (SSP spectra, in-place attenuation of the float32 spectrum, spec * norm); the integrals are dot
    products with simpson / trapezoid weights and the foreground columns come from cumulative sums along the line of sight,
    so the results agree with the loop to round-off (~1e-7 relative).
    Spectra mode: every star's continuum is Doppler shifted with its own LOS velocity and its nebular spectrum with the
    velocity of the nearby star-forming foreground gas, both re-interpolated onto the SSP grid (_interp_rows_shifted); as in the loop the
    spectra are then float64."""
    n = len(star_ids)
    age, zst = _worker_stars_age[star_ids], _worker_stars_zmet[star_ids]
    logz = np.log10(zst / ssp_code_z_sun)
    ia = np.abs(ssp_ages_gyr[None, :] - age[:, None]).argmin(axis=1)          # nearest grid point (first minimum, as np.argmin)
    iz = np.abs(ssp_logzsol_grid[None, :] - logz[:, None]).argmin(axis=1)
    iu = int(np.argmin(np.abs(ssp_logu_grid - dynamic_logu)))
    norm = _worker_stars_mass[star_ids] / ssp_stellar_mass_grid[ia, iz, iu]

    # foreground cold gas of every star: gas sorted by LOS depth, cumulative sums, count of gas strictly in front of the star
    tauV = np.zeros(n); d_AV = np.zeros(n); has = np.zeros(n, dtype=bool)
    if _worker_dust_method == 'sfr_AV':
        d_AV[:] = effective_av
    elif gas_ids.size > 0:
        cold = (_worker_gas_sfr_inst[gas_ids] > 0.0) | (_worker_gas_log_temp[gas_ids] < 3.9)
        gi, gl = gas_ids[cold], gas_los_dist[cold]
        o = np.argsort(gl, kind='stable'); gi, gl = gi[o], gl[o]
        m = np.nan_to_num(_worker_gas_mass[gi].astype(float)); mz = np.nan_to_num((_worker_gas_mass[gi] * _worker_gas_zmet[gi] / _dust_z_sun).astype(float))
        mh = np.nan_to_num(_worker_gas_mass_H[gi].astype(float))
        cm, cmz, cmh = (np.concatenate([[0.0], np.cumsum(a)]) for a in (m, mz, mh))
        k = np.searchsorted(gl, star_los_dist, side='left')
        g_m_s = cm[k]; has = (k > 0) & (g_m_s > 0)
        g_z = np.where(has, cmz[k] / np.where(has, g_m_s, 1.0), 0.0)
        nH = cmh[k] * 1.247914e+14 / pix_area_kpc2
        tauV = np.where(has, np.clip(_worker_scale_dust_tau * g_z * nH / 2.1e+21, 1e-10, None), 1.0)
        t = tauV
        d_AV = -2.5 * np.log10((1.0 - np.exp(-1.0 * t)) / t)
        if _PHYS is not None:
            d_AV = physical_gamma(t, _PHYS)
        d_AV = np.where(has, d_AV, 0.0)

    young = age <= t_esc
    if _BC_METHOD == 'covering' and young.any():
        global _BC_T
        if _BC_T is None: _BC_T = _bc_table_ir_ext(bc_transmission_table(ssp_wave)) if _IR_EXT else bc_transmission_table(ssp_wave)
    use_eff, use_lw = eff_idx.size > 1, lw_wave_idx.size > 1
    w_eff = _simpson_weights(eff_wv) * eff_w if use_eff else None
    w_lw = _simpson_weights(ssp_wave[lw_wave_idx]) if use_lw else None
    nW = ssp_wave.size
    s_lum, s_lum_d = np.zeros(nW, np.float32), np.zeros(nW, np.float32)
    neb_sum, neb_sum_d = np.zeros(nW, np.float32), np.zeros(nW)
    eff_L = np.zeros(4); L_n, L_d = np.zeros(n), np.zeros(n)
    spec_mode = output_pixel_spectra_flag
    if spec_mode:
        c_kms = 299792.458
        v_star = _worker_stars_vel_los_proj[star_ids]; v_neb = _neb_velocities(star_ids, star_los_dist, gas_ids, gas_los_dist)
        s_lum, s_lum_d, neb_sum = np.zeros(nW), np.zeros(nW), np.zeros(nW)
        L_neb = np.zeros(n)

    for b0 in range(0, n, _VEC_BLOCK):
        sl = slice(b0, min(n, b0 + _VEC_BLOCK))
        s_cont = ssp_stellar_continuum_grid[ia[sl], iz[sl], iu, :]
        n_em = ssp_nebular_emission_grid[ia[sl], iz[sl], iu, :]
        if spec_mode:      # Doppler shifts of the loop: doppler_shift_spectrum + interp1d back onto ssp_wave
            s_cont = _interp_rows_shifted(s_cont, 1 + (v_star[sl] / c_kms))
            n_em = _interp_rows_shifted(n_em, 1 + (v_neb[sl] / c_kms))
            if use_lw: L_neb[sl] = (n_em[:, lw_wave_idx] * norm[sl][:, None]) @ w_lw
        spec = s_cont + (0.0 * n_em if _NO_NEB else n_em)
        spec_dust = spec.copy(); att = np.ones(spec.shape)
        dv = d_AV[sl] > 0
        if dv.any():
            if _PHYS is not None:
                al = physical_gamma(tauV[sl][dv, None] * _PHYS['kappa'][None, :], _PHYS)
            elif _SFRAV_K is not None:      # sfr_AV with the los_physical effective curve: one A_V per pixel
                al = np.broadcast_to(_sfrav_al(float(d_AV[sl][dv][0])), (int(dv.sum()), ssp_wave.size))
            else:
                al = np.vstack([dust_reddening_diffuse_ism(a, ssp_wave, dust_law) for a in d_AV[sl][dv]])
            f = 10.0**(-0.4 * al)
            spec_dust[dv] = spec_dust[dv] * f; att[dv] = att[dv] * f       # float32 * float64 -> stored as float32, as the in-place loop
        yb = young[sl]
        if yb.any() and _BC_METHOD == 'covering':
            f = 10.0**(-0.4 * bc_covering_Alambda(_BC_T[1], _BC_T[0], zst[sl][yb], _BC_FCOV))
            spec_dust[yb] = spec_dust[yb] * f; att[yb] = att[yb] * f
        elif yb.any() and dust_eta != 0.0:
            f = 10.0**(-0.4 * (unresolved_dust_birth_cloud_Alambda_per_AV(ssp_wave, dust_index_bc=dust_index_bc)[None, :] * d_AV[sl][yb, None] * dust_eta))
            spec_dust[yb] = spec_dust[yb] * f; att[yb] = att[yb] * f
        nb = norm[sl][:, None]
        sn, sdn = spec * nb, spec_dust * nb                                  # float32, as array_spec / array_spec_dust of the loop
        s_lum, s_lum_d = _seqsum(s_lum, sn), _seqsum(s_lum_d, sdn)
        if _NEB_IMG:
            neb_sum, neb_sum_d = _seqsum(neb_sum, n_em * nb), _seqsum(neb_sum_d, n_em * att * nb)
        if use_eff:
            cont = s_cont[:, eff_idx]
            eff_L += np.array([np.sum((spec[:, eff_idx] * nb) @ w_eff), np.sum((spec_dust[:, eff_idx] * nb) @ w_eff),
                               np.sum((cont * nb) @ w_eff), np.sum((cont * att[:, eff_idx] * nb) @ w_eff)])
        if use_lw:
            L_n[sl], L_d[sl] = sn[:, lw_wave_idx] @ w_lw, sdn[:, lw_wave_idx] @ w_lw
    out = dict(s_lum=s_lum, s_lum_d=s_lum_d, neb=neb_sum, neb_d=neb_sum_d, eff_L=eff_L, sum_dAV=float(np.sum(d_AV)), L_n=L_n, L_d=L_d)
    if spec_mode:
        out.update(v_los=v_star, v_neb=v_neb, L_neb=L_neb)
    return out


def _process_pixel_data(ii, jj, star_particle_membership_list, gas_particle_membership_list, agn_sources=None):
    global _BC_T
    """
    ii=y jj=x
    Worker function to process calculations for a single pixel (ii, jj).
    This function will be executed in parallel.
    
    star_particle_membership_list: List of (original_particle_index, line_of_sight_distance) for THIS pixel.
    gas_particle_membership_list: List of (original_particle_index, line_of_sight_distance) for THIS pixel.
    """
    current_num_obs_wave_points = len(_worker_output_obs_wave_grid) if output_pixel_spectra_flag else 0

    pixel_results = {
        'map_stars_mass': 0.0, 'map_mw_age': 0.0, 'map_stars_mw_zsol': 0.0, 'map_sfr_100': 0.0,
        'map_sfr_30': 0.0, 'map_sfr_10': 0.0, 'map_gas_mass': 0.0, 'map_sfr_inst': 0.0,
        'map_gas_mw_zsol': 0.0,
        'map_effL': np.zeros(4), 'map_sum_dAV': 0.0, 'map_n_stars': 0.0,     # [L_nodust, L_dust, L_cont_nodust, L_cont_dust] in the V band
        'map_flux': np.zeros(len(_worker_filters)), 'map_flux_dust': np.zeros(len(_worker_filters)),
        'map_flux_neb': np.zeros(len(_worker_filters)), 'map_flux_neb_dust': np.zeros(len(_worker_filters)),
        'obs_spectra_nodust_igm': np.zeros(current_num_obs_wave_points),
        'obs_spectra_dust_igm': np.zeros(current_num_obs_wave_points), 'map_gas_logu': np.nan,
        'map_lw_age_nodust': np.nan, 'map_lw_age_dust': np.nan, 'map_lw_zsol_nodust': np.nan, 'map_lw_zsol_dust': np.nan,
        'map_stars_mw_vel_los': np.nan, 'map_gas_mw_vel_los': np.nan, 'map_stars_vel_disp_los': np.nan,
        'map_gas_vel_disp_los': np.nan, 'map_lw_vel_los_nodust': np.nan, 'map_lw_vel_los_dust': np.nan, 'map_lw_vel_los_nebular': np.nan 
    }

    star_ids0 = np.asarray([x[0] for x in star_particle_membership_list], dtype=int)
    star_los_dist0 = np.asarray([x[1] for x in star_particle_membership_list])
    idx_valid_stars = np.where(~np.isnan(_worker_stars_mass[star_ids0]) & ~np.isnan(_worker_stars_age[star_ids0]) & ~np.isnan(_worker_stars_zmet[star_ids0]) & ~np.isnan(_worker_stars_vel_los_proj[star_ids0]))[0]
    star_ids, star_los_dist = star_ids0[idx_valid_stars], star_los_dist0[idx_valid_stars]

    gas_ids0 = np.asarray([x[0] for x in gas_particle_membership_list], dtype=int)
    gas_los_dist0 = np.asarray([x[1] for x in gas_particle_membership_list])
    idxg = np.where(~np.isnan(_worker_gas_mass[gas_ids0]) & ~np.isnan(_worker_gas_vel_los_proj[gas_ids0]))[0]
    gas_ids, gas_los_dist = gas_ids0[idxg], gas_los_dist0[idxg]

    m_sum = np.nansum(_worker_stars_mass[star_ids])
    pixel_results['map_stars_mass'] = m_sum

    if m_sum > 0:
        pixel_results['map_mw_age'] = np.nansum(_worker_stars_mass[star_ids] * _worker_stars_age[star_ids]) / m_sum
        pixel_results['map_stars_mw_zsol'] = np.nansum(_worker_stars_mass[star_ids] * _worker_stars_zmet[star_ids] / ssp_code_z_sun) / m_sum
        pixel_results['map_stars_mw_vel_los'] = np.nansum(_worker_stars_mass[star_ids] * _worker_stars_vel_los_proj[star_ids]) / m_sum
        pixel_results['map_stars_vel_disp_los'] = np.sqrt(np.nansum(_worker_stars_mass[star_ids] * (_worker_stars_vel_los_proj[star_ids] - pixel_results['map_stars_mw_vel_los'])**2) / m_sum)

    pixel_results['map_sfr_100'] = np.nansum(_worker_stars_init_mass[star_ids[_worker_stars_age[star_ids] <= 0.1]]) / 1e8
    pixel_results['map_sfr_30'] = np.nansum(_worker_stars_init_mass[star_ids[_worker_stars_age[star_ids] <= 0.03]]) / 3e7
    pixel_results['map_sfr_10'] = np.nansum(_worker_stars_init_mass[star_ids[_worker_stars_age[star_ids] <= 0.01]]) / 1e7
    
    g_sum = np.nansum(_worker_gas_mass[gas_ids])
    pixel_results['map_gas_mass'], pixel_results['map_sfr_inst'] = g_sum, np.nansum(_worker_gas_sfr_inst[gas_ids])

    if g_sum > 0:
        pixel_results['map_gas_mw_zsol'] = np.nansum(_worker_gas_mass[gas_ids] * _worker_gas_zmet[gas_ids] / ssp_code_z_sun) / g_sum
        pixel_results['map_gas_mw_vel_los'] = np.nansum(_worker_gas_mass[gas_ids] * _worker_gas_vel_los_proj[gas_ids]) / g_sum
        pixel_results['map_gas_vel_disp_los'] = np.sqrt(np.nansum(_worker_gas_mass[gas_ids] * (_worker_gas_vel_los_proj[gas_ids] - pixel_results['map_gas_mw_vel_los'])**2) / g_sum)

    # Effective AV calculation for sfr_AV method
    effective_av = 0.0
    if _worker_dust_method == 'sfr_AV' and func_interp_av_sfrden is not None:
        sfr_density = pixel_results['map_sfr_inst'] / pix_area_kpc2
        with np.errstate(divide='ignore'):
            effective_av = np.power(10.0, func_interp_av_sfrden(np.log10(sfr_density)))

    de_labs = np.zeros(2)      # dust emission: [L_abs diffuse ISM, L_abs birth clouds] of the stars in this pixel [Lsun]
    if len(star_ids) > 0:
        array_spec, array_spec_dust, array_L_nodust, array_L_dust = [], [], [], []
        array_neb, array_neb_dust = [], []          # nebular-only spectra (GALSYN_NEB_IMAGES)
        
        if output_pixel_spectra_flag: 
            array_vel_los, array_L_nebular, array_vel_los_nebular_weighted = [], [], []

        m_H_pixel = np.nansum(_worker_gas_mass_H[gas_ids])
        if gas_los_dist.size > 0 and (np.max(gas_los_dist) - np.min(gas_los_dist)) > 0:
            volume_kpc3 = pix_area_kpc2 * (np.max(gas_los_dist) - np.min(gas_los_dist))
            nH_local = (m_H_pixel / volume_kpc3) * MASS_VOL_TO_NH
        else:
            # Fallback to a tiny density or zero to avoid the crash
            nH_local = 0.0
            
        sfr_pixel = pixel_results['map_sfr_inst']
        dynamic_logu = calculate_local_logu(sfr_pixel, nH_local, log_xi_ion=_worker_log_xi_ion, epsilon=_worker_epsilon)
        pixel_results['map_gas_logu'] = dynamic_logu

        lw_wave_idx = np.where((ssp_wave >= _lw_wave_min_rest) & (ssp_wave <= _lw_wave_max_rest))[0]
        fw, ft = _load_eff_v_filter()
        eff_idx = np.where((ssp_wave >= fw.min()) & (ssp_wave <= fw.max()))[0]
        eff_wv = ssp_wave[eff_idx]
        eff_w = np.interp(eff_wv, fw, ft) * eff_wv      # photon-counting weight T(lambda)*lambda, as in GalSyn's own broadband photometry
        eff_L, sum_dAV = np.zeros(4), 0.0
        if DUMP_PATH: dump_age, dump_gz, dump_nH, dump_L = [], [], [], []; dump_Lc, dump_Ln, dump_zst, dump_m = [], [], [], []; dl_w, bi0, bi1, bcdl, bwidth = _dump_band_setup(ssp_wave)

        _vec = _VEC_STARS and _global_ssp_stellar_continuum_interpolator is None and (_VEC_SPECTRA or not output_pixel_spectra_flag) and not DUMP_PATH and _DE is None
        if _vec:      # all stars of the pixel at once
            V = _stars_vectorized(star_ids, star_los_dist, gas_ids, gas_los_dist, dynamic_logu, lw_wave_idx, eff_idx, eff_wv, eff_w, effective_av)
            array_spec, array_spec_dust, eff_L, sum_dAV = [V['s_lum']], [V['s_lum_d']], V['eff_L'], V['sum_dAV']
            array_L_nodust, array_L_dust = list(V['L_n']), list(V['L_d'])
            if _NEB_IMG: array_neb, array_neb_dust = [V['neb']], [V['neb_d']]
            if output_pixel_spectra_flag:
                array_vel_los, array_vel_los_nebular_weighted, array_L_nebular = list(V['v_los']), list(V['v_neb']), list(V['L_neb'])
        else:
            for i_sid in range(len(star_ids)):
                star_id = star_ids[i_sid]
                particle_logzsol = np.log10(_worker_stars_zmet[star_id] / ssp_code_z_sun)

                # 3D lookup point: (Age, logZ_star, logU)
                pts = np.array([[ _worker_stars_age[star_id], particle_logzsol, dynamic_logu ]])

                if _global_ssp_stellar_continuum_interpolator is not None:
                    s_cont = _global_ssp_stellar_continuum_interpolator(pts)[0]
                    n_em = _global_ssp_nebular_emission_interpolator(pts)[0]
                    s_mass = _global_ssp_stellar_mass_interpolator(pts)[0]
                else:
                    # Nearest neighbor logic for 3D
                    ia = np.argmin(np.abs(ssp_ages_gyr - _worker_stars_age[star_id]))
                    iz = np.argmin(np.abs(ssp_logzsol_grid - particle_logzsol))
                    iu = np.argmin(np.abs(ssp_logu_grid - dynamic_logu))

                    s_cont = ssp_stellar_continuum_grid[ia, iz, iu, :]
                    n_em = ssp_nebular_emission_grid[ia, iz, iu, :]
                    s_mass = ssp_stellar_mass_grid[ia, iz, iu]

                #if s_mass <= 0:
                #    continue

                norm = _worker_stars_mass[star_id] / s_mass

                if output_pixel_spectra_flag:

                    w_d_s, s_c_d = doppler_shift_spectrum(ssp_wave, s_cont, _worker_stars_vel_los_proj[star_id])
                    s_c_i = interp1d(w_d_s, s_c_d, kind='linear', bounds_error=False, fill_value=0.0)(ssp_wave)
                    g_v_neb, idxg_f = 0.0, np.where(gas_los_dist < star_los_dist[i_sid])[0]
                    sf_g = gas_ids[idxg_f][_worker_gas_sfr_inst[gas_ids[idxg_f]] > 0.0]

                    if sf_g.size > 0:
                        d3d = np.linalg.norm(_worker_stars_coords[star_id] - _worker_gas_coords[sf_g], axis=1)
                        sf_g_near = sf_g[d3d < _worker_max_dist_neb]
                        if sf_g_near.size > 0 and np.nansum(_worker_gas_mass[sf_g_near]) > 0:
                            g_v_neb = np.nansum(_worker_gas_mass[sf_g_near] * _worker_gas_vel_los_proj[sf_g_near]) / np.nansum(_worker_gas_mass[sf_g_near])
                
                    w_d_n, n_e_d = doppler_shift_spectrum(ssp_wave, n_em, g_v_neb)
                    n_e_i = interp1d(w_d_n, n_e_d, kind='linear', bounds_error=False, fill_value=0.0)(ssp_wave)
                    spec = s_c_i + (0.0 * n_e_i if _NO_NEB else n_e_i)
                    cont_arr = s_c_i
                    neb_arr = n_e_i
                    array_vel_los.append(_worker_stars_vel_los_proj[star_id])
                    array_vel_los_nebular_weighted.append(g_v_neb)
                    array_L_nebular.append(simpson(n_e_i[lw_wave_idx]*norm, ssp_wave[lw_wave_idx]) if lw_wave_idx.size > 1 else 0.0)
                else:
                    spec = s_cont + (0.0 * n_em if _NO_NEB else n_em)
                    cont_arr = s_cont
                    neb_arr = n_em

                spec_dust, d_AV = spec.copy(), 0.0
                att_fac = np.ones(spec.shape[0])      # total attenuation factor applied to this star (needed for the continuum-only map)
                g_z_i, nH_i = 0.0, 0.0                # foreground-gas properties of this star (0 = no foreground cold gas)

                # Dust Method Branching
                if _worker_dust_method == 'sfr_AV':
                    d_AV = effective_av
                else:
                    # Default LOS method
                    idx_c = np.where((gas_los_dist < star_los_dist[i_sid]) & ((_worker_gas_sfr_inst[gas_ids] > 0.0) | (_worker_gas_log_temp[gas_ids] < 3.9)))[0]
                    if idx_c.size > 0:
                        g_m_s = np.nansum(_worker_gas_mass[gas_ids[idx_c]])
                        if g_m_s > 0:
                            g_z = np.nansum(_worker_gas_mass[gas_ids[idx_c]]*_worker_gas_zmet[gas_ids[idx_c]]/_dust_z_sun)/g_m_s
                            nH = np.nansum(_worker_gas_mass_H[gas_ids[idx_c]])*1.247914e+14/pix_area_kpc2
                            g_z_i, nH_i = g_z, nH
                            tauV = np.clip(_worker_scale_dust_tau * g_z * nH / 2.1e+21, 1e-10, None)
                            d_AV = -2.5*np.log10((1.0 - np.exp(-1.0*tauV))/tauV)
                            if _PHYS is not None:           # physical law: A_V = Gamma(tau_V); A_lambda = Gamma(tau_V kappa_lambda) below
                                d_AV = float(physical_gamma(tauV, _PHYS))
            
                if d_AV > 0:
                    if _PHYS is not None: al = physical_gamma(tauV * _PHYS['kappa'], _PHYS)
                    elif _SFRAV_K is not None: al = _sfrav_al(d_AV)      # sfr_AV with the los_physical effective curve
                    else: al = dust_reddening_diffuse_ism(d_AV, ssp_wave, dust_law)
                    spec_dust *= 10.0**(-0.4*al)
                    att_fac *= 10.0**(-0.4*al)
                if _DE is not None: de_t_diff, de_t_bc = att_fac.copy(), np.ones(spec.shape[0])      # dust emission: diffuse-ISM and birth-cloud transmissions of this star
            
                if _worker_stars_age[star_id] <= t_esc and _BC_METHOD == 'covering':
                    # covering-screen birth cloud calibrated against SKIRT/MAPPINGS-III (dust.bc_covering_Alambda): independent of d_AV
                    if _BC_T is None: _BC_T = _bc_table_ir_ext(bc_transmission_table(ssp_wave)) if _IR_EXT else bc_transmission_table(ssp_wave)
                    al_bc = bc_covering_Alambda(_BC_T[1], _BC_T[0], _worker_stars_zmet[star_id], _BC_FCOV)
                    spec_dust *= 10.0**(-0.4*al_bc)
                    att_fac *= 10.0**(-0.4*al_bc)
                    if _DE is not None: de_t_bc = 10.0**(-0.4*al_bc)
                elif _worker_stars_age[star_id] <= t_esc and dust_eta != 0.0:
                    al_bc = unresolved_dust_birth_cloud_Alambda_per_AV(ssp_wave, dust_index_bc=dust_index_bc) * d_AV * dust_eta
                    spec_dust *= 10.0**(-0.4*al_bc)
                    att_fac *= 10.0**(-0.4*al_bc)
                    if _DE is not None: de_t_bc = 10.0**(-0.4*al_bc)

                if _DE is not None:      # dust emission: light absorbed in the birth cloud (passed first) and then in the diffuse ISM
                    # BC transmission tracked explicitly : the former att_fac / de_t_diff fell back to 1 where the diffuse
                    # transmission underflowed to 0, booking light absorbed by an opaque diffuse ISM as birth-cloud absorption (total L_abs was unaffected)
                    de_s = spec*norm
                    de_labs[1] += np.trapezoid(de_s * (1.0 - de_t_bc), ssp_wave); de_labs[0] += np.trapezoid(de_s * de_t_bc * (1.0 - de_t_diff), ssp_wave)

                # effective attenuation: accumulate rest-frame V-band luminosities of ALL stars (total and continuum only)
                if eff_idx.size > 1:
                    eff_L[0] += simpson(spec[eff_idx]*norm*eff_w, eff_wv);              eff_L[1] += simpson(spec_dust[eff_idx]*norm*eff_w, eff_wv)
                    eff_L[2] += simpson(cont_arr[eff_idx]*norm*eff_w, eff_wv);          eff_L[3] += simpson((cont_arr*att_fac)[eff_idx]*norm*eff_w, eff_wv)
                sum_dAV += d_AV
                if DUMP_PATH:
                    cf = np.concatenate([[0.0], np.cumsum(spec*norm*dl_w)])
                    dump_age.append(_worker_stars_age[star_id]); dump_gz.append(g_z_i); dump_nH.append(nH_i)
                    dump_L.append(((cf[bi1] - cf[bi0]) / bwidth).astype(np.float32))
                    if _DUMP_SPLIT:                     # continuum and nebular parts separately (the nebular part is stored even when GALSYN_NO_NEBULAR drops it from L)
                        cfc = np.concatenate([[0.0], np.cumsum(cont_arr*norm*dl_w)]); cfn = np.concatenate([[0.0], np.cumsum(neb_arr*norm*dl_w)])
                        dump_Lc.append(((cfc[bi1] - cfc[bi0]) / bwidth).astype(np.float32)); dump_Ln.append(((cfn[bi1] - cfn[bi0]) / bwidth).astype(np.float32))
                        dump_zst.append(_worker_stars_zmet[star_id]); dump_m.append((_worker_stars_mass[star_id], _worker_stars_init_mass[star_id]))

                # ensure dimensional consistency
                if spec.shape[0] != ssp_wave.shape[0]:
                    # This explicitly catches the mismatch causing the IndexError
                    raise ValueError(f"Shape Mismatch: spec length {spec.shape[0]} != grid length {ssp_wave.shape[0]}")

                array_spec.append(spec*norm)
                array_spec_dust.append(spec_dust*norm)
                if _NEB_IMG:                             # nebular emission alone, with the same total attenuation as the star (diffuse + birth cloud)
                    array_neb.append(neb_arr*norm); array_neb_dust.append(neb_arr*att_fac*norm)

                # Slicing with lw_wave_idx is now safe
                if lw_wave_idx.size > 1:
                    array_L_nodust.append(simpson(spec[lw_wave_idx]*norm, ssp_wave[lw_wave_idx]))
                    array_L_dust.append(simpson(spec_dust[lw_wave_idx]*norm, ssp_wave[lw_wave_idx]))
                else:
                    array_L_nodust.append(0.0)
                    array_L_dust.append(0.0)
            
        pixel_results['map_effL'], pixel_results['map_sum_dAV'], pixel_results['map_n_stars'] = eff_L, sum_dAV, float(len(star_ids))
        if DUMP_PATH: pixel_results['dump'] = (ii, jj, np.array(dump_age, dtype=np.float32), np.array(dump_gz, dtype=np.float32), np.array(dump_nH, dtype=np.float64), np.array(dump_L, dtype=np.float32)) + \
                ((np.array(dump_Lc, dtype=np.float32).reshape(-1, STAR_DUMP_EDGES.size - 1), np.array(dump_Ln, dtype=np.float32).reshape(-1, STAR_DUMP_EDGES.size - 1), np.array(dump_zst, dtype=np.float32), np.array(dump_m, dtype=np.float64).reshape(-1, 2)) if _DUMP_SPLIT else ())

        if array_spec:
            s_lum, s_lum_d = np.nansum(array_spec, axis=0), np.nansum(array_spec_dust, axis=0)
            if _FAST_FILT:      # step 2: same redshifting (D_L precomputed) and the filter matrix instead of filtering()
                w_o = ssp_wave * (1 + snap_z)
                f_o_i = redshift_flux_fast(s_lum, snap_z, _DL_CM, _LSUN_ERG) * igm_trans
                f_o_d_i = redshift_flux_fast(s_lum_d, snap_z, _DL_CM, _LSUN_ERG) * igm_trans
            else:
                w_o, f_o = cosmo_redshifting(ssp_wave, s_lum, snap_z, _worker_cosmo)
                _, f_o_d = cosmo_redshifting(ssp_wave, s_lum_d, snap_z, _worker_cosmo)
                f_o_i, f_o_d_i = f_o * igm_trans, f_o_d * igm_trans

            if output_pixel_spectra_flag and _worker_output_obs_wave_grid.size > 0:
                pixel_results['obs_spectra_nodust_igm'] = interp1d(w_o, f_o_i, kind='linear', bounds_error=False, fill_value=0.0)(_worker_output_obs_wave_grid)
                pixel_results['obs_spectra_dust_igm'] = interp1d(w_o, f_o_d_i, kind='linear', bounds_error=False, fill_value=0.0)(_worker_output_obs_wave_grid)

            if _FAST_FILT:
                pixel_results['map_flux'] = list(_FILT_W @ f_o_i)
                pixel_results['map_flux_dust'] = list(_FILT_W @ f_o_d_i)
            else:
                pixel_results['map_flux'] = [filtering(w_o, f_o_i, _worker_filter_transmission[f]['wave'], _worker_filter_transmission[f]['trans']) for f in _worker_filters]
                pixel_results['map_flux_dust'] = [filtering(w_o, f_o_d_i, _worker_filter_transmission[f]['wave'], _worker_filter_transmission[f]['trans']) for f in _worker_filters]
            if _NEB_IMG and array_neb and _FAST_FILT:
                for key, arr in (('map_flux_neb', array_neb), ('map_flux_neb_dust', array_neb_dust)):
                    f_n = redshift_flux_fast(np.nansum(arr, axis=0), snap_z, _DL_CM, _LSUN_ERG) * igm_trans
                    pixel_results[key] = list(np.where(_NEB_ROWS, _FILT_W @ f_n, 0.0))
            elif _NEB_IMG and array_neb:
                for key, arr in (('map_flux_neb', array_neb), ('map_flux_neb_dust', array_neb_dust)):
                    w_n, f_n = cosmo_redshifting(ssp_wave, np.nansum(arr, axis=0), snap_z, _worker_cosmo)
                    f_n = f_n * igm_trans
                    pixel_results[key] = [filtering(w_n, f_n, _worker_filter_transmission[f]['wave'], _worker_filter_transmission[f]['trans']) if _neb_sel(f) else 0.0
                                          for f in _worker_filters]

            L_n, L_d = np.nansum(array_L_nodust), np.nansum(array_L_dust)
            if L_n > 0:
                pixel_results['map_lw_age_nodust'] = np.nansum(np.asarray(array_L_nodust) * _worker_stars_age[star_ids]) / L_n
                pixel_results['map_lw_zsol_nodust'] = np.nansum(np.asarray(array_L_nodust) * _worker_stars_zmet[star_ids] / ssp_code_z_sun) / L_n
            if L_d > 0:
                pixel_results['map_lw_age_dust'] = np.nansum(np.asarray(array_L_dust) * _worker_stars_age[star_ids]) / L_d
                pixel_results['map_lw_zsol_dust'] = np.nansum(np.asarray(array_L_dust) * _worker_stars_zmet[star_ids] / ssp_code_z_sun) / L_d
            
            if output_pixel_spectra_flag:
                v_los = np.asarray(array_vel_los)
                arr_L_nodust = np.asarray(array_L_nodust)
                arr_L_dust = np.asarray(array_L_dust)
                arr_L_nebular = np.asarray(array_L_nebular) if array_L_nebular else np.asarray([])
                arr_v_neb_weight = np.asarray(array_vel_los_nebular_weighted) if array_vel_los_nebular_weighted else np.asarray([])

                if L_n > 0: pixel_results['map_lw_vel_los_nodust'] = np.nansum(arr_L_nodust * v_los) / L_n
                if L_d > 0: pixel_results['map_lw_vel_los_dust'] = np.nansum(arr_L_dust * v_los) / L_d
                if arr_L_nebular.size > 0 and np.nansum(arr_L_nebular) > 0:
                    pixel_results['map_lw_vel_los_nebular'] = np.nansum(arr_L_nebular * arr_v_neb_weight) / np.nansum(arr_L_nebular)

    if agn_sources:      # AGN module (include_agn=True): BH accretion-disk point sources in this pixel
        _add_agn_to_pixel(pixel_results, agn_sources, gas_ids, gas_los_dist)
    if _DE is not None:      # dust emission (add_dust_emission=True): re-radiation of the absorbed light, added to the dusty outputs
        _add_dust_emission_to_pixel(pixel_results, de_labs, gas_ids, agn_sources, ii, jj)

    return ii, jj, pixel_results

def _add_agn_to_pixel(pixel_results, agn_sources, gas_ids, gas_los_dist):
    """
    AGN module: adds the accretion-disk emission of the BHs that fall in this pixel to its fluxes (and spectra).
    Each BH is attenuated by the diffuse ISM along its own line of sight, with the same dust method and law as the
    star particles (no birth-cloud term). With the 'los' methods the column's optical depth becomes A_V through the
    same mixed-slab formula as for a star ('slab', default) or as a foreground screen, A_V = 1.086 tau_V ('screen').
    The dust-free outputs use the intrinsic disk (no torus, no galaxy dust); the dusty outputs use the torus-obscured
    spectrum (+ torus emission) attenuated by the galaxy dust. Also records the AGN-only fluxes, each BH's A_V, and the
    luminosity absorbed by galaxy dust (pixel_results['map_agn_L_abs'], erg/s) for the dust-emission energy budget.
    Host clearing (agn_params['host_clearing']): toward a cleared BH the column is lowered until A_V = av_max. Scattered light
    (agn_params['f_scatt']): for a type-2 BH (torus N_LOS >= 1 or host A_V > agn.AGN_TYPE2_AV) a grey copy f_scatt x the intrinsic
    disk skips the torus and is attenuated by the host dust at min(A_V, av_max) only (dusty outputs; the dust-free ones keep the intrinsic disk).
    agn_sources: list of (bh_index, los_dist [kpc], v_los [km/s], wave [A], L_lambda with torus [Lsun/A],
                 intrinsic L_lambda [Lsun/A], options) from agn.build_agn_pixel_sources; options = attenuation mode, or
                 (attenuation mode, A_V cap of a cleared BH or None, f_scatt, A_V cap of the scattered light or None, torus type 2).
    """
    n_f, n_w = len(_worker_filters), (len(_worker_output_obs_wave_grid) if output_pixel_spectra_flag else 0)
    flux_agn, flux_agn_dust, spec_n, spec_d = np.zeros(n_f), np.zeros(n_f), np.zeros(n_w), np.zeros(n_w)
    L_abs_pix, agn_info = 0.0, []
    for bh_index, los_dist, v_los, agn_wave, agn_L, agn_L_int, att_mode in agn_sources:
        # host clearing (agn_params['host_clearing']): cap on the host A_V; scattered light (agn_params['f_scatt'])
        att_mode, av_cap, f_sc, av_sc_cap, t2_torus = (att_mode, None, 0.0, None, False) if isinstance(att_mode, str) else att_mode
        tau_raw = np.nan
        spec = np.interp(ssp_wave, agn_wave, agn_L, left=0.0, right=0.0)               # with torus: input to the galaxy dust
        spec_int = np.interp(ssp_wave, agn_wave, agn_L_int, left=0.0, right=0.0)       # intrinsic disk: dust-free outputs
        if output_pixel_spectra_flag:
            w_d_s, s_d = doppler_shift_spectrum(ssp_wave, spec, v_los)
            spec = np.interp(ssp_wave, w_d_s, s_d, left=0.0, right=0.0)
            w_d_s, s_d = doppler_shift_spectrum(ssp_wave, spec_int, v_los)
            spec_int = np.interp(ssp_wave, w_d_s, s_d, left=0.0, right=0.0)

        d_AV = 0.0
        if _worker_dust_method == 'sfr_AV':
            if func_interp_av_sfrden is not None:
                with np.errstate(divide='ignore'):
                    d_AV = np.power(10.0, func_interp_av_sfrden(np.log10(pixel_results['map_sfr_inst'] / pix_area_kpc2)))
        else:
            # same line-of-sight column as for a star particle at the BH's depth
            idx_c = np.where((gas_los_dist < los_dist) & ((_worker_gas_sfr_inst[gas_ids] > 0.0) | (_worker_gas_log_temp[gas_ids] < 3.9)))[0]
            if idx_c.size > 0:
                g_m_s = np.nansum(_worker_gas_mass[gas_ids[idx_c]])
                if g_m_s > 0:
                    g_z = np.nansum(_worker_gas_mass[gas_ids[idx_c]]*_worker_gas_zmet[gas_ids[idx_c]]/_dust_z_sun)/g_m_s
                    nH = np.nansum(_worker_gas_mass_H[gas_ids[idx_c]])*1.247914e+14/pix_area_kpc2
                    tauV = np.clip(_worker_scale_dust_tau * g_z * nH / 2.1e+21, 1e-10, None)
                    tau_raw = float(tauV)
                    d_AV = -2.5*np.log10((1.0 - np.exp(-1.0*tauV))/tauV)
                    if _PHYS is not None:         # physical law: the BH as a star at its depth (slab) or behind the whole column (screen: A = 1.0857 tau kappa)
                        d_AV = (2.5/np.log(10.0)) * tauV if att_mode == 'screen' else float(physical_gamma(tauV, _PHYS))
                        tau_phys = tauV
                    if att_mode == 'screen':      # point source behind the whole column
                        d_AV = (2.5/np.log(10.0)) * tauV
        def _av_of(t):                                    # host A_V of the column with V-band optical depth t
            if att_mode == 'screen': return (2.5/np.log(10.0)) * t
            if _PHYS is not None: return float(physical_gamma(t, _PHYS))
            return -2.5*np.log10((1.0 - np.exp(-t))/t)
        def _tau_for_av(av):                              # column with A_V = av (av <= the raw A_V)
            lo_t, hi_t = 1e-10, tau_raw
            for _ in range(80):
                mid = np.sqrt(lo_t * hi_t)
                if _av_of(mid) > av: hi_t = mid
                else: lo_t = mid
            return lo_t
        av_raw = d_AV
        if av_cap is not None and d_AV > av_cap:          # host clearing: lower the column until the BH's A_V equals av_cap
            if np.isfinite(tau_raw):
                tauV = tau_phys = _tau_for_av(av_cap)
                d_AV = _av_of(tauV)
            else:                                           # sfr_AV method: no column, cap A_V directly
                d_AV = float(av_cap)
        if _PHYS is not None and d_AV > 0:
            al_agn = (2.5/np.log(10.0)) * tau_phys * _PHYS['kappa'] if att_mode == 'screen' else physical_gamma(tau_phys * _PHYS['kappa'], _PHYS)
        else:
            al_agn = dust_reddening_diffuse_ism(d_AV, ssp_wave, dust_law) if d_AV > 0 else None
        if al_agn is not None and _DE is not None and _DE['agn_ir_attenuation']:      # dust-emission module on: IR extinction beyond 2.2 um (continued past 3 um in _add_dust_emission_to_pixel)
            al_agn = dustem.agn_ir_join(ssp_wave, al_agn, d_AV)
        spec_dust = spec * 10.0**(-0.4*al_agn) if d_AV > 0 else spec.copy()
        L_abs = float(np.trapezoid(spec - spec_dust, ssp_wave)) * agn_L_SUN_ERG_S
        scatt_on = f_sc > 0 and (t2_torus or d_AV > AGN_TYPE2_AV)
        if scatt_on:          # scattered light: f_scatt x intrinsic disk, not through the torus, host A_V at the cleared level
            av_s = av_raw if av_sc_cap is None else min(av_raw, av_sc_cap)
            spec_sc = f_sc * spec_int
            if av_s > 0:
                if _PHYS is not None and np.isfinite(tau_raw):
                    t_s = tau_raw if av_s >= av_raw else _tau_for_av(av_s)
                    al_s = (2.5/np.log(10.0)) * t_s * _PHYS['kappa'] if att_mode == 'screen' else physical_gamma(t_s * _PHYS['kappa'], _PHYS)
                else:
                    al_s = dust_reddening_diffuse_ism(av_s, ssp_wave, dust_law)
                if _DE is not None and _DE['agn_ir_attenuation']:
                    al_s = dustem.agn_ir_join(ssp_wave, al_s, av_s)
                spec_sc_d = spec_sc * 10.0**(-0.4*al_s)
            else:
                spec_sc_d = spec_sc
            L_abs += float(np.trapezoid(spec_sc - spec_sc_d, ssp_wave)) * agn_L_SUN_ERG_S
            spec_dust = spec_dust + spec_sc_d

        w_o, f_o = cosmo_redshifting(ssp_wave, spec_int, snap_z, _worker_cosmo)
        _, f_o_d = cosmo_redshifting(ssp_wave, spec_dust, snap_z, _worker_cosmo)
        f_o_i, f_o_d_i = f_o * igm_trans, f_o_d * igm_trans
        flux_agn += np.array([filtering(w_o, f_o_i, _worker_filter_transmission[f]['wave'], _worker_filter_transmission[f]['trans']) for f in _worker_filters])
        flux_agn_dust += np.array([filtering(w_o, f_o_d_i, _worker_filter_transmission[f]['wave'], _worker_filter_transmission[f]['trans']) for f in _worker_filters])
        if n_w > 0:
            spec_n += np.interp(_worker_output_obs_wave_grid, w_o, f_o_i, left=0.0, right=0.0)
            spec_d += np.interp(_worker_output_obs_wave_grid, w_o, f_o_d_i, left=0.0, right=0.0)
        L_abs_pix += L_abs
        agn_info.append((bh_index, float(d_AV), L_abs, tau_raw, bool(scatt_on)))

    pixel_results['map_flux'] = np.asarray(pixel_results['map_flux'], dtype=float) + flux_agn
    pixel_results['map_flux_dust'] = np.asarray(pixel_results['map_flux_dust'], dtype=float) + flux_agn_dust
    if n_w > 0:
        pixel_results['obs_spectra_nodust_igm'] = pixel_results['obs_spectra_nodust_igm'] + spec_n
        pixel_results['obs_spectra_dust_igm'] = pixel_results['obs_spectra_dust_igm'] + spec_d
    pixel_results['map_flux_agn'], pixel_results['map_flux_agn_dust'] = flux_agn, flux_agn_dust
    pixel_results['map_agn_L_abs'], pixel_results['agn_info'] = L_abs_pix, agn_info

# ---------------------------------------------------------------------------------------------------------------------
# Dust emission (add_dust_emission=True; galsyn.dust_emission). Per working-grid spaxel, the light absorbed by the dust of
# the stars (birth clouds + diffuse ISM) and of the AGN (galaxy dust only; the torus re-emits its own share) is re-radiated with
# the Draine & Li (2007) models with the dust-heating law of _calibrated_dust_emission (energy kernel, <U> -> k0 <U>, two-component
# birth clouds), M_dust = dtm * sum(Z m) of the cold gas, q_PAH from the cold-gas metallicity. The IR is not re-attenuated.
# ---------------------------------------------------------------------------------------------------------------------
DUSTEM_MAP_KEYS = ('L_abs_diffuse', 'L_abs_bc', 'L_abs_agn', 'L_ir', 'M_dust', 'umin', 'gamma', 'qpah', 'U_mean', 'clipped', 'Z_cold', 'L_cmb', 'borrowed')


def _init_dust_emission_worker(params):
    """Per-worker setup: None (off) or the DL07 grid on its native wavelengths (1 um - 1 cm) and the options."""
    global _DE
    if params is None:
        _DE = None
        return
    grid = dustem.DL07Grid(extended=params['dl07_extended'])
    _DE = dict(grid=grid, wave=grid.wave, ir_mask=grid.wave > ssp_wave[-1], **params)
    _DE['_ucmb'] = float(dustem.u_cmb(snap_z)) if params['cmb_heating'] else 0.0


def _add_dust_emission_to_pixel(pixel_results, de_labs, gas_ids, agn_sources, ii=None, jj=None):
    """
    Dust-emission inputs of one working-grid spaxel: adds the AGN emission beyond the SSP wavelength grid (the torus IR, which the AGN
    module can only add up to the end of ssp_wave) to the dusty band fluxes and spectra, and stores the absorbed energies, dust mass and
    q_PAH (map_dustem, DUSTEM_MAP_KEYS) and the heated dust mass (dustem_heat); the DL07 emission is built in _calibrated_dust_emission.
    """
    p, grid = _DE, _DE['grid']
    L_diff, L_bc = float(de_labs[0]), float(de_labs[1])
    L_agn = float(pixel_results.get('map_agn_L_abs', 0.0)) / agn_L_SUN_ERG_S

    # AGN beyond the SSP grid (torus IR, disk power law), attenuated by the galaxy dust along each BH's sight line with the IR extinction
    # law (dustem.agn_ir_extinction, joined to the galaxy curve at 2.2 um as in _add_agn_to_pixel); the absorbed part heats the galaxy dust
    L_lam_agn = np.zeros(p['wave'].size)
    for src, info in zip(agn_sources or [], pixel_results.get('agn_info', [])):
        l_in = np.interp(p['wave'], src[3], src[4], left=0.0, right=0.0) * p['ir_mask']
        d_AV = info[1]
        if p['agn_ir_attenuation'] and d_AV > 0:
            A_join = float(np.interp(dustem.IR_EXT_JOIN_A, ssp_wave, dust_reddening_diffuse_ism(d_AV, ssp_wave, dust_law)))
            l_out = l_in * 10.0**(-0.4 * dustem.agn_ir_extinction(p['wave'], A_join, d_AV))
            L_agn += float(np.trapezoid(l_in - l_out, p['wave']))
        else:
            l_out = l_in
        L_lam_agn += l_out
    L_abs = L_diff + L_bc + L_agn

    cold = gas_ids[(_worker_gas_sfr_inst[gas_ids] > 0.0) | (_worker_gas_log_temp[gas_ids] < p['cold_gas_logT'])]
    m_c = np.nansum(_worker_gas_mass[cold]); mz_c = np.nansum(_worker_gas_mass[cold] * _worker_gas_zmet[cold])
    M_dust = p['dtm'] * mz_c
    M_heat, borrowed = M_dust, 0.0                                            # dust mass heated by L_abs (own, or borrowed from neighbours)
    if m_c > 0:
        Z_cold = mz_c / m_c
    elif p.get('_borrow') is not None and p['_borrow'][0][ii, jj] > 0:      # no cold gas: dust (and Z) of the nearest cold-gas spaxels
        M_heat, Z_cold, borrowed = p['dtm'] * p['_borrow'][0][ii, jj], p['_borrow'][1][ii, jj], 1.0
    else:                    # no cold gas: metallicity of all the gas in the spaxel (only sets q_PAH)
        m_a = np.nansum(_worker_gas_mass[gas_ids])
        Z_cold = np.nansum(_worker_gas_mass[gas_ids] * _worker_gas_zmet[gas_ids]) / m_a if m_a > 0 else 0.0
    qpah = float(dustem.qpah_from_metallicity(Z_cold, p['qpah'], p['qpah_zsun']))

    # the DL07 emission needs the whole map (energy kernel) and is built in _calibrated_dust_emission; here only the AGN light
    # beyond the SSP grid is added
    n_f = len(_worker_filters); flux_agn_ir = np.zeros(n_f)
    if L_lam_agn.any():
        w_o, f_oa = cosmo_redshifting(p['wave'], L_lam_agn, snap_z, _worker_cosmo)
        flux_agn_ir = np.array([dustem.filter_flux_full(w_o, f_oa, _worker_filter_transmission[f]['wave'], _worker_filter_transmission[f]['trans']) for f in _worker_filters])
        if output_pixel_spectra_flag and _worker_output_obs_wave_grid.size > 0:
            pixel_results['obs_spectra_dust_igm'] = pixel_results['obs_spectra_dust_igm'] + np.interp(_worker_output_obs_wave_grid, w_o, f_oa, left=0.0, right=0.0)
    pixel_results['map_flux_dust'] = np.asarray(pixel_results['map_flux_dust'], dtype=float) + flux_agn_ir
    if 'map_flux_agn_dust' in pixel_results:
        pixel_results['map_flux_agn_dust'] = pixel_results['map_flux_agn_dust'] + flux_agn_ir
    pixel_results['map_flux_dustem'] = np.zeros(n_f)
    pixel_results['map_dustem'] = np.array([L_diff, L_bc, L_agn, 0.0, M_dust, np.nan, np.nan, qpah, np.nan, 0.0, Z_cold, 0.0, borrowed])
    pixel_results['dustem_heat'] = M_heat


def _calibrated_dust_emission(results, dimy, dimx, p, working_pix_kpc, filters, f_t_g, cosmo, z, out_wave, w_map_flux_dust, w_map_spec_d):
    """
    Dust emission with the single dust-heating law (coefficients calibrated against SKIRT, dust_emission.RT_CALIBRATED_COEFFS).
    Per working spaxel, from the absorbed energies collected by the workers:
      * diffuse dust (heated mass M of the spaxel): the diffuse + AGN absorbed energy is first spread over the dust of nearby spaxels
        (dustem.redistribute_energy, Gaussian sigma = heat_kernel_kpc); it emits L_d = L_heat + a_bc L_abs,BC with the DL07 (U_min, gamma) of
        <U> -> k0 <U>, <U> = L_d / (P0 M), and power-law share f_PL = a_bc L_abs,BC / L_d (k0 < 1: the energy reaches more weakly heated dust);
      * cold birth-cloud dust: (1 - a_bc) L_abs,BC at U = u_bc (delta, gamma = 0), mass L / (P0 U_BC), with a_bc = bc_hot_fraction;
      * CMB heating and contrast per component (heated mass M / k0 and the BC mass).
    Adds the IR to w_map_flux_dust / w_map_spec_d in place; returns the working-grid maps (DUSTEM_MAP_KEYS: umin, gamma = diffuse component,
    U_mean = <U> after the kernel and before k0, L_ir and L_cmb = both components), the IR-only band fluxes and the extra maps
    {'L_heat_diffuse': diffuse + AGN energy heating each spaxel after the kernel, 'L_ir_bc': cold birth-cloud emission}.
    """
    grid = dustem.DL07Grid(extended=p['dl07_extended']); wave = grid.wave; c_l = 2.99792458e18 / wave**2
    k = {n: i for i, n in enumerate(DUSTEM_MAP_KEYS)}
    w_de = np.zeros((dimy, dimx, len(DUSTEM_MAP_KEYS))); w_de[:, :, 5:9] = np.nan; M = np.zeros((dimy, dimx))
    for ii, jj, pd in results:
        w_de[ii, jj], M[ii, jj] = pd['map_dustem'], pd['dustem_heat']
    L_diff, L_bc, L_agn, q = (w_de[:, :, k[n]] for n in ('L_abs_diffuse', 'L_abs_bc', 'L_abs_agn', 'qpah'))
    L_abs = L_diff + L_bc + L_agn
    ok, bad = (L_abs > 0) & (M > 0), (L_abs > 0) & ~(M > 0)
    a, k0, u_bc = float(np.clip(p['bc_hot_fraction'], 0.0, 1.0)), float(p['k0']), float(p['u_bc'])
    ucmb = float(dustem.u_cmb(z)) if p['cmb_heating'] else 0.0
    P0 = grid.p0(q)
    L_heat = dustem.redistribute_energy(np.where(ok, L_diff + L_agn, 0.0), np.where(ok, M, 0.0), p['heat_kernel_kpc'] / working_pix_kpc)
    L_d = np.where(ok, L_heat + a * L_bc, 0.0)
    okd = ok & (L_d > 0)
    U = np.full((dimy, dimx), np.nan); um = np.full((dimy, dimx), np.nan); ga = np.full((dimy, dimx), np.nan); cl = np.zeros((dimy, dimx))
    U[okd] = L_d[okd] / (P0[okd] * M[okd])
    if okd.any():
        u_, g_, c_ = dustem.solve_umin_gamma(k0 * U[okd], a * L_bc[okd] / L_d[okd], umin_range=(grid.umin[0], grid.umin[-1]), umax=grid.umax)
        um[okd], ga[okd], cl[okd] = u_, g_, c_
    # spaxels with absorption but no dust mass nearby: (U_min = 25, top of the DL07 tables, flagged as clipped), no kernel
    L_d = np.where(bad, L_diff + L_agn + a * L_bc, L_d)
    if bad.any():
        f_b = a * L_bc[bad] / L_d[bad]; um[bad] = grid.umin_native[-1]; cl[bad] = 1.0; U[bad] = np.inf
        ga[bad] = np.where(f_b >= 1.0, 1.0, f_b / (f_b + (1.0 - f_b) * dustem._g(grid.umin_native[-1], grid.umax)))
    L_c = np.where(L_abs > 0, (1.0 - a) * L_bc, 0.0)                     # cold birth-cloud component
    u_c = float(np.clip(u_bc, grid.umin[0], grid.umin[-1]))
    w_fl = np.zeros((dimy, dimx, len(filters))); L_ir = np.zeros((dimy, dimx)); L_cmb = np.zeros((dimy, dimx)); L_ir_bc = np.zeros((dimy, dimx))
    contrast = p['cmb_contrast'] and z > 0

    def comp(L, umin, gamma, qq, m_heat):          # (L_lam emitted, L_lam observed against the CMB, L_cmb) of one DL07 component [Lsun/A]
        lc = 0.0
        if ucmb > 0 and m_heat > 0:
            u2 = float(np.clip(umin + ucmb, grid.umin[0], grid.umin[-1]))
            lc = max(float(m_heat * (grid.specific_luminosity(u2, gamma, qq)[0] - grid.specific_luminosity(umin, gamma, qq)[0])), 0.0)
            umin = u2
        Le = L + lc
        if contrast:
            ld, lp = grid._lum(umin, qq); fd = float((1 - gamma) * ld[0] / ((1 - gamma) * ld[0] + gamma * lp[0]))
            s_d, s_p = grid.sed(1.0, umin, 0.0, qq), grid.sed(1.0, umin, 1.0, qq)
            return Le * (fd * s_d + (1 - fd) * s_p) * c_l, Le * (fd * s_d * dustem.cmb_contrast(wave, float(dustem.dust_temperature(umin)), z) + (1 - fd) * s_p) * c_l, lc
        s = grid.sed(Le, umin, gamma, qq) * c_l
        return s, s, lc

    for ii, jj in zip(*np.nonzero(L_abs > 0)):
        Ll, Lo, lc_t = np.zeros(wave.size), np.zeros(wave.size), 0.0
        if L_d[ii, jj] > 0:
            s, so, lc = comp(L_d[ii, jj], um[ii, jj], ga[ii, jj], q[ii, jj], M[ii, jj] / k0 if ok[ii, jj] else 0.0)
            Ll, Lo, lc_t = Ll + s, Lo + so, lc_t + lc
        if L_c[ii, jj] > 0:
            s, so, lc = comp(L_c[ii, jj], u_c, 0.0, q[ii, jj], L_c[ii, jj] / (P0[ii, jj] * u_c))
            Ll, Lo, lc_t = Ll + s, Lo + so, lc_t + lc
            L_ir_bc[ii, jj] = L_c[ii, jj] + lc
        L_ir[ii, jj], L_cmb[ii, jj] = float(np.trapezoid(Ll, wave)), lc_t
        w_o, f_o = cosmo_redshifting(wave, Lo, z, cosmo)
        w_fl[ii, jj] = [dustem.filter_flux_full(w_o, f_o, f_t_g[f]['wave'], f_t_g[f]['trans']) for f in filters]
        if w_map_spec_d is not None and out_wave.size > 0:
            w_map_spec_d[ii, jj] += np.interp(out_wave, w_o, f_o, left=0.0, right=0.0)
    w_map_flux_dust += w_fl
    w_de[:, :, k['L_ir']], w_de[:, :, k['umin']], w_de[:, :, k['gamma']] = L_ir, um, ga
    w_de[:, :, k['U_mean']], w_de[:, :, k['clipped']], w_de[:, :, k['L_cmb']] = U, cl, L_cmb
    return w_de, w_fl, dict(L_heat_diffuse=np.where(ok, L_heat, np.where(bad, L_diff + L_agn, 0.0)), L_ir_bc=L_ir_bc)


def _rebin_dust_emission(w_de, rebin_factor):
    """Rebins the working-grid maps to the output pixels: luminosities and dust mass are summed; U_min, gamma, q_PAH and <U> are
    L_IR-weighted; CLIPPED becomes the fraction of L_IR coming from working spaxels whose U_min hit the DL07 grid edge."""
    k = {n: i for i, n in enumerate(DUSTEM_MAP_KEYS)}
    out = {n: rebin_map(w_de[:, :, k[n]], rebin_factor, mode='sum') for n in ('L_abs_diffuse', 'L_abs_bc', 'L_abs_agn', 'L_ir', 'M_dust', 'L_cmb')}
    L = w_de[:, :, k['L_ir']]
    with np.errstate(invalid='ignore', divide='ignore'):
        for n in ('umin', 'gamma', 'qpah', 'U_mean', 'clipped', 'borrowed'):
            v = w_de[:, :, k[n]]
            num = rebin_map(np.where((L > 0) & np.isfinite(v), L * v, 0.0), rebin_factor, mode='sum')
            den = rebin_map(np.where((L > 0) & np.isfinite(v), L, 0.0), rebin_factor, mode='sum')
            out[n] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return out


def _append_dust_emission_hdus(hdul, filters, map_flux_dustem, maps, w_de, flux_unit, params, f_g_o_w_ir, extra=None):
    """FITS extensions of the dust-emission module: IR-only images (DUSTEM_<filter>) and the dust maps."""
    for i, f in enumerate(filters):
        h = fits.Header(); h['EXTNAME'] = 'DUSTEM_' + f.upper(); h['FILTER'] = f; h['BUNIT'] = flux_unit
        h['COMMENT'] = 'Galaxy dust emission only (DL07), included in DUST_' + f.upper()
        hdul.append(fits.ImageHDU(data=map_flux_dustem[:, :, i], header=h))
    units = dict(L_abs_diffuse='Lsun', L_abs_bc='Lsun', L_abs_agn='Lsun', L_ir='Lsun', M_dust='Msun', umin='', gamma='', qpah='percent',
                 U_mean='', clipped='')
    notes = dict(L_abs_diffuse='stellar light absorbed by the diffuse ISM', L_abs_bc='stellar light absorbed by the birth clouds',
                 L_abs_agn='AGN light absorbed by galaxy dust', L_ir='dust luminosity (= total L_abs)', M_dust='dtm x cold-gas metal mass',
                 umin='DL07 U_min (L_IR-weighted)', gamma='DL07 gamma (L_IR-weighted)', qpah='PAH mass fraction (L_IR-weighted)',
                 U_mean='<U> = L_abs/(P0 M_dust), L_IR-weighted, before clipping', clipped='fraction of L_IR from spaxels with U_min clipped')
    if params['cmb_heating']:
        units['L_cmb'], notes['L_cmb'] = 'Lsun', 'CMB energy re-emitted by the dust (da Cunha+13 heating); L_ir = L_abs + L_cmb'
    if dustem.borrow_enabled(params['borrow_radius_kpc']):
        units['borrowed'], notes['borrowed'] = '', 'fraction of L_IR from spaxels heating dust borrowed from neighbours'
    for n in units:
        h = fits.Header(); h['EXTNAME'] = 'DUSTEM_' + n.upper(); h['BUNIT'] = units[n]; h['COMMENT'] = notes[n]
        hdul.append(fits.ImageHDU(data=maps[n], header=h))
    if extra is not None:      # the two components of the dust-heating law
        for n, u, c in (('L_heat_diffuse', 'Lsun', 'diffuse + AGN absorbed energy heating the dust here, after the energy kernel'),
                        ('L_ir_bc', 'Lsun', 'cold birth-cloud dust emission (U = u_bc); included in L_ir')):
            h = fits.Header(); h['EXTNAME'] = 'DUSTEM_' + n.upper(); h['BUNIT'] = u; h['COMMENT'] = c
            hdul.append(fits.ImageHDU(data=extra[n], header=h))
    k = {n: i for i, n in enumerate(DUSTEM_MAP_KEYS)}
    L, cl = w_de[:, :, k['L_ir']], w_de[:, :, k['clipped']]
    pri = hdul[0].header
    pri['DE_K0'] = (float(params['k0']), 'diffuse dust: <U> -> k0 <U>')
    pri['DE_KERN'] = (float(params['heat_kernel_kpc']), 'energy kernel sigma [kpc]')
    pri['DE_ABC'] = (float(params['bc_hot_fraction']), 'BC energy share in the hot power law')
    pri['DE_UBC'] = (float(params['u_bc']), 'U of the cold birth-cloud dust')
    pri['DUSTEM'] = (True, 'dust emission (DL07) included in DUST_* and OBS_SPEC_DUST')
    pri['DE_DTM'] = (float(params['dtm']), 'dust-to-metal mass ratio')
    pri['DE_QPAH'] = (str(params['qpah']), 'q_PAH prescription')
    pri['DE_LABS'] = (float(np.nansum(w_de[:, :, :3])), 'total absorbed luminosity [Lsun]')
    pri['DE_LIR'] = (float(np.nansum(L)), 'total dust luminosity [Lsun]')
    pri['DE_NSPX'] = (int(np.sum(L > 0)), 'working spaxels with dust emission')
    pri['DE_NCLIP'] = (int(np.sum((L > 0) & (cl > 0))), 'of which U_min clipped to the DL07 grid')
    U = w_de[:, :, k['U_mean']]
    gi = dustem.DL07Grid(extended=params['dl07_extended'])
    pri['DE_GRID'] = ('DL07+ext' if gi.extended else 'DL07', 'U_min grid %g - %g' % (gi.umin[0], gi.umin[-1]))
    pri['DE_NCLHI'] = (int(np.sum((L > 0) & (cl > 0) & ~(U < 1.0))), 'clipped at the top of the U_min grid (incl. no cold gas)')
    pri['DE_NCLLO'] = (int(np.sum((L > 0) & (cl > 0) & (U < 1.0))), 'clipped at U_min = 0.1')
    pri['DE_FCLIP'] = (float(np.nansum(L * cl) / np.nansum(L)) if np.nansum(L) > 0 else 0.0, 'fraction of L_IR from clipped spaxels')
    if dustem.borrow_enabled(params['borrow_radius_kpc']):
        bo = w_de[:, :, k['borrowed']]
        pri['DE_BORR'] = ('unlimited' if params['borrow_radius_kpc'] is None else '%g' % params['borrow_radius_kpc'], 'radius for borrowing neighbour dust [kpc]')
        pri['DE_NBORR'] = (int(np.sum((L > 0) & (bo > 0))), 'spaxels heating borrowed dust')
        pri['DE_FBORR'] = (float(np.nansum(L * bo) / np.nansum(L)) if np.nansum(L) > 0 else 0.0, 'fraction of L_IR from them')
    if params['cmb_heating'] or params['cmb_contrast']:
        pri['DE_CMBH'] = (bool(params['cmb_heating']), 'da Cunha+13 CMB heating, U_CMB = %.3g' % dustem.u_cmb(pri.get('REDSHIFT', 0.0)))
        pri['DE_CMBC'] = (bool(params['cmb_contrast']), 'da Cunha+13 observed against the CMB')
        pri['DE_LCMB'] = (float(np.nansum(w_de[:, :, k['L_cmb']])), 'CMB energy re-emitted by dust [Lsun]')
    if f_g_o_w_ir is not None and f_g_o_w_ir.size > 0:
        for hdu in hdul:
            if hdu.name in ('OBS_SPEC_NODUST', 'OBS_SPEC_DUST'):
                hdu.header['WAVEGRID'] = ('lin+log', 'linear (CDELT1) to %.6g A, log-spaced beyond' % (f_g_o_w_ir[0] / 10**params['ir_dex_step']))
                hdu.header['COMMENT'] = 'Non-uniform wavelength grid: use the WAVELENGTH_GRID table.'


def generate_images(sim_file, z, filters, filter_transmission_path, smoothing_length=0.25, dim_kpc=None,
                    pix_arcsec=None, pix_kpc=0.1, flux_unit='MJy/sr', polar_angle_deg=0, azimuth_angle_deg=0,
                    name_out_img=None, n_jobs=-1, ssp_code='Bagpipes',
                    igm_type=1, dust_index_bc=-0.7, dust_index=0.0, t_esc=0.01, dust_eta=1.0, 
                    scale_dust_redshift="Vogelsberger20", cosmo_str='Planck18', dust_method='los_physical', 
                    av_sfrden_relation=None, dust_law=0, bump_amp=0.85, bump_dwave=0.035, salim_a0=-4.30, 
                    salim_a1=2.71, salim_a2= -0.191, salim_a3=0.0121, salim_RV=3.15, salim_B=1.57, 
                    initdim_kpc=200, initdim_mass_fraction=0.99, ssp_filepath=None, 
                    ssp_interpolation_method='nearest', output_pixel_spectra=False, rest_wave_min=500.0, 
                    rest_wave_max=30000.0, rest_delta_wave=5.0, max_dist_neb=0.5, log_xi_ion=25.39, epsilon=0.3,
                    bc_method='covering', bc_fcov=BC_COVERING_DEFAULT_FCOV, include_agn=False, agn_params=None,
                    add_dust_emission=False, dust_emission_params=None, physical_dust_params=None):
    """
    Generates astrophysical images from HDF5 simulation data with parallelized pixel calculations, for Bagpipes SSPs.
    The SSP spectra come from a pre-computed grid in an HDF5 file (see ssp_generator_bagpipes.generate_ssp_grid_bagpipes).
    Same code path as galsyn_run_fsps; differences: Z_sun of the grid (0.02) for the metallicities and the 'los' dust column
    (dust_method='los_physical' keeps the calibration's 0.019, CALIB_Z_SUN), and the argument defaults below.
    Optionally outputs observed-frame spectra (redshifted and IGM-transmitted) for each pixel.

    Parameters:
        sim_file (str): Path to the HDF5 simulation file.
        z (float): Redshift of the galaxy.
        filters (list): List of photometric filters.
        filter_transmission_path (dict): Dictionary of paths to text files containing the transmission function.
                                         Keys are filter names, values are file paths. Each text file has
                                         two columns: wavelength, transmission.
        dim_kpc (float, optional): Dimension of the image in kpc. If None, assigned automatically. Defaults to None.
        smoothing_length (float, optional): Smoothing length of the simulation in kpc. Defaults to 0.25 (the working pixel of the los_physical and sfr_AV calibrations).
        pix_arcsec (float, optional): Pixel size in arcseconds. Defaults to None. If pix_arcsec is provided, pix_kpc input will be ignored but converted from pix_arcsec (given z) instead.
        pix_kpc (float, optional): Pixel size in physical unit kpc. Defaults to 0.1.
        flux_unit (string, optional): Desired flux unit for the generated images. Options are: 'MJy/sr', 'nJy', 'AB magnitude', or 'erg/s/cm2/A'. Default to 'MJy/sr'.
        polar_angle_deg (float, optional): Polar angle for projection. Defaults to 0.
        azimuth_angle_deg (float, optional): Azimuth angle for projection. Defaults to 0.
        name_out_img (str, optional): Output file name for images. Defaults to None.
        n_jobs (int, optional): Number of CPU cores to use for parallel processing. Defaults to -1 (all available).
        ssp_code (str, optional): The SSP code to use. Defaults to 'Bagpipes'.
        igm_type (int, optional): IGM absorption model: 0 = Madau et al. (1995), 1 = Inoue et al. (2014). Defaults to 1.
        dust_index_bc (float, optional): Dust index for birth clouds. Defaults to -0.7.
        dust_index (float, optional): Dust index for diffuse ISM (if applicable). Defaults to 0.0.
        t_esc (float, optional): Escape time for young stars. Defaults to 0.01.
        dust_eta (float, optional): Ratio of the dust attenuation A_V in the birth clouds and the diffuse ISM. Defaults to 1.0.
        bc_method (str, optional): Birth-cloud model: 'power_law' (dust_eta * A_V,diffuse * (lambda/5500)^dust_index_bc) or 'covering' (default; covering screen calibrated against SKIRT/MAPPINGS-III, A_BC = -2.5 log10[1 - bc_fcov + bc_fcov T(lambda; Z_star)], independent of the diffuse A_V; dust_eta and dust_index_bc are ignored). Both act on stars younger than t_esc.
        bc_fcov (float, optional): Covering fraction for bc_method='covering'. Defaults to 0.26 (calibrated against SKIRT).
        scale_dust_redshift (str or dict, optional): Defines the dust_tau normalization vs redshift relation. 
                                                    Can be a string ("Vogelsberger20") or a dictionary with "z" and "tau_dust" keys (1D arrays). 
                                                    Defaults to "Vogelsberger20".
        cosmo_str (str, optional): Cosmology string. Defaults to 'Planck18'.

        dust_method (str, optional): The framework used to calculate diffuse ISM dust attenuation. Options: 
                                        
                                        - 'los': Integration of the optical depth along the line-of-sight for each star particle based on local gas column density and metallicity. 
                                        
                                        - 'sfr_AV': Calculates an effective A_V for the entire pixel/grid cell based on the instantaneous SFR surface density (Msun/yr/kpc^2).

                                        - 'los_physical' (default): line of sight with the physical per-star law calibrated against SKIRT
                                          (dust.PHYSICAL_CONTINUUM_V1): tau_V = tau_g(z) s, A_lambda = Gamma(tau_V kappa_lambda) with the calibrated geometry Gamma
                                          and a swappable grain curve kappa (default: Zubko+04 absorption cross section, normalised at V). Ignores
                                          scale_dust_redshift, dust_index, bump_amp, bump_dwave, dust_law; set dust_eta / bc_method separately.

        physical_dust_params (dict, optional): Overrides of dust.PHYSICAL_CONTINUUM_V1 for dust_method='los_physical', e.g. {'grain': 'my_grains.txt'}
                                        (file in galsyn/data or a path; columns wavelength [micron], k_ext, k_abs, k_sca) or {'grain': {'wave_um': ..., 'k_abs': ..., 'k_sca': ...}},
                                        {'eps': 0.985} (fraction of the scattering cross section removed), or new lt, beta_z, p, w. Defaults to None (calibrated values:
                                        dust.PHYSICAL_CONTINUUM_V2, with the viewing-angle term; {'inclination_term': False} -> PHYSICAL_CONTINUUM_V1). Ready-made grain names:
                                        'zubko04' (default), 'wd01_mw', 'wd01_lmc', 'wd01_smc', 'themis', 'draineli07'; {'fixed_dust_mass': True} keeps the dust mass for other grains.

        av_sfrden_relation (dict or str, optional): For dust_method='sfr_AV', the relation between the SFR surface density of a working pixel and its diffuse A_V. A dict {'log_AV': [values], 'log_SFR_density': [values]} (SFR density in Msun/yr/kpc^2, from the INSTANTANEOUS SFR of the gas in the pixel; extrapolated beyond the table) applies the pixel A_V to all its stars with dust_law; add 'curve': 'physical' to use the effective los_physical curve instead. None or 'los_physical'  uses the built-in relation that emerges from los_physical V2 for this redshift and working pixel (dust.sfr_av_builtin_relation; tables for z = 0-5 and 0.25-2 kpc) together with the los_physical effective curve (dust.sfr_av_curve_table); combine with bc_method='covering' for birth clouds. Defaults to None.
        dust_law (int, optional): Dust attenuation law type. Defaults to 0.
        bump_amp (float, optional): UV bump amplitude. Defaults to 0.85.
        bump_dwave (float, optional): Width (FWHM) of the dust attenuation bump in units of micron, as parameterized with the Drude profile. Defaults to 0.035 micron.
        salim_a0, salim_a1, salim_a2, salim_a3, salim_RV, salim_B (float, optional): Parameters for Salim+2018 dust law.
        initdim_kpc (float, optional): Initial guess for image dimension in kpc. Defaults to 100.
        initdim_mass_fraction (float, optional): Mass fraction to determine initial image dimension. Defaults to 0.99. 
        ssp_filepath (str): Path to the pre-computed SSP spectra HDF5 file (required).
        ssp_interpolation_method (str, optional): Method for interpolating SSPs.
                                                  Options: 'nearest', 'linear', 'cubic'. Defaults to 'nearest'.
        output_pixel_spectra (bool, optional): If True, output observed-frame spectra for each pixel. Defaults to False.
        rest_wave_min (float, optional): Minimum rest-frame wavelength for output spectra (Angstrom). Defaults to 1000.0.
        rest_wave_max (float, optional): Maximum rest-frame wavelength for output spectra (Angstrom). Defaults to 30000.0.
        rest_delta_wave (float, optional): Incremental wavelength in rest-frame for output spectra (Angstrom). Defaults to 5.0.
        max_dist_neb (float, optional): Max distance (kpc) to search for gas particles for nebular Doppler shifting. Default to 0.5.
        log_xi_ion (float, optional): Ionizing photon production efficiency log10(xi_ion [Hz/erg]) used for dynamic logU calculation. Default to 25.39.
        epsilon (float, optional): Filling factor used for dynamic logU calculation. Default to 0.3.
        include_agn (bool, optional): Add the AGN accretion-disk emission of the BH particles ('bh' group of the sim file;
                                      see galsyn.agn). Each BH is a point source in its pixel, attenuated along its line of sight.
                                      Adds AGN-only images, the absorbed AGN luminosity map (AGN_L_ABS) and a per-BH table
                                      (AGN_TABLE) to the FITS output. Defaults to False.
        agn_params (dict, optional): Options of the AGN model: 'eps_r', 'lambda_crit', 'adaf', 'lbol_min', 'disk_cutoff_lambda'
                                     (see agn.compute_agn_properties), 'emission_lines', 'thin_disk_corr' (see agn.agn_disk_sed), the torus
                                     options 'torus_*' (see agn.apply_torus; torus_cover default 'ricci17' = calibrated step), 'attenuation',
                                     'host_clearing' (default agn.HOST_CLEARING), 'f_scatt' (default agn.F_SCATT) and 'store_los_tau'
                                     (see agn.build_agn_pixel_sources). Old defaults: torus_cover=0.5, host_clearing=None, f_scatt=0.
        add_dust_emission (bool, optional): Re-radiate the light absorbed by dust in the IR with the Draine & Li (2007) models
                                     (galsyn.dust_emission), per working-grid spaxel, and add it to the dusty images and spectra.
                                     Energy balance: L_IR = L_abs (stars: birth clouds + diffuse ISM; AGN: galaxy dust). <U> = L_abs/(P0 M_dust)
                                     with M_dust = dtm x cold-gas metal mass, gamma from the birth-cloud share of L_abs, q_PAH from the
                                     cold-gas metallicity. In IFU mode the output wavelength grid is extended (log-spaced) to
                                     dust_emission_params['ir_rest_wave_max']. Adds DUSTEM_* images and maps. Defaults to False
                                     (outputs identical to the code without the module).
        dust_emission_params (dict, optional): Options of the dust-emission model ('dtm', 'qpah', 'qpah_zsun', 'cold_gas_logT',
                                     'ir_rest_wave_max', 'ir_dex_step'); see dust_emission.DUST_EMISSION_DEFAULTS.
    """ 
    if not ssp_filepath:
        raise ValueError("ssp_filepath is required: GalSyn reads the SSP spectra from a pre-computed grid (ssp_generator_bagpipes.generate_ssp_grid_bagpipes).")
    cosmo = define_cosmo(cosmo_str)
    print ('Processing '+sim_file)
    f_t_g, f_w_p_g = _load_filter_transmission_from_paths(filters, filter_transmission_path)
    snap_z, snap_a, snap_univ_age = z, 1.0/(1.0 + z), cosmo.age(z).value

    if pix_arcsec is not None:
        pix_kpc = angular_to_physical(snap_z, pix_arcsec, cosmo)
    else:
        if pix_kpc is None: 
            print ('Both pix_arcsec and pix_kpc cannot be None!')
            sys.exit()
        else:
            pix_arcsec = physical_to_angular(snap_z, pix_kpc, cosmo)  

    # Initial gridding based on smoothing length
    working_pix_kpc = smoothing_length
    pix_area_kpc2_working = working_pix_kpc**2
    rebin_factor = pix_kpc / smoothing_length

    with h5py.File(sim_file,'r') as f:
        s_im, s_fz, s_m, s_z, s_c, s_v = f['star/init_mass'][:], f['star/form_z'][:], f['star/mass'][:], f['star/zmet'][:], f['star/coords'][:], f['star/vel'][:]
        s_age = snap_univ_age - interp_age_univ_from_z(s_fz, cosmo)
        idx = np.where(s_age>=0)[0]
        s_im, s_m, s_z, s_age, s_c, s_v = s_im[idx], s_m[idx], s_z[idx], s_age[idx], s_c[idx,:], s_v[idx,:]
        g_m, g_z, g_sfr, g_lt, g_c, g_v, g_mh = f['gas/mass'][:], f['gas/zmet'][:], f['gas/sfr_inst'][:], np.log10(f['gas/temp'][:]), f['gas/coords'][:], f['gas/vel'][:], f['gas/mass_H'][:]

    if dim_kpc is None: 
        dim_kpc = determine_image_size(s_c, s_m, working_pix_kpc, (initdim_kpc, initdim_kpc), 
                                       polar_angle_deg, azimuth_angle_deg, g_c, g_m, 
                                       mass_percentage=initdim_mass_fraction, max_img_dim=initdim_kpc)
        
    print ('Set spatial dimension: %d x %d kpc' % (dim_kpc,dim_kpc))
    
    # Grid info for high-res working grid
    s_mem, _, _, g_inf, g_mem, _, s_v_los, g_v_los = get_2d_density_projection_no_los_binning(s_c, s_m, working_pix_kpc, 
                                                                                              (dim_kpc, dim_kpc), 
                                                                                              polar_angle_deg=polar_angle_deg, 
                                                                                              azimuth_angle_deg=azimuth_angle_deg, 
                                                                                              gas_coords=g_c, gas_masses=g_m, 
                                                                                              star_vels=s_v, gas_vels=g_v)
    dimx, dimy = g_inf['num_pixels_x'], g_inf['num_pixels_y']
    if include_agn:      # AGN module: AGN properties, disk SEDs and working-grid pixels of the BHs
        agn_px, agn_tab = agn_build_pixel_sources(sim_file, s_c, g_c, g_inf, polar_angle_deg, azimuth_angle_deg, agn_params)
    #print ('Cutout size: %d x %d pix or %d x %d kpc' % (dimx,dimy,dim_kpc,dim_kpc))

    # shared memory arrays for worker processes
    ssp_cache = _ssp_cache_dir(ssp_filepath) if _SSP_CACHE_ON else None
    if ssp_cache: os.makedirs(_SSP_CACHE_ROOT, exist_ok=True)
    ssp_mmap_dir = ssp_cache if (ssp_cache and os.path.exists(os.path.join(ssp_cache, 'complete'))) else tempfile.mkdtemp(dir=_SSP_CACHE_ROOT if ssp_cache else None)
    ssp_meta = {}
    
    with h5py.File(ssp_filepath, 'r') as f_ssp:
        ssp_meta['wave'] = f_ssp['wavelength'][:]
        ssp_meta['ages'] = f_ssp['ages_gyr'][:]
        ssp_meta['logzsol'] = f_ssp['logzsol'][:]
        ssp_meta['logu'] = f_ssp['logu_grid'][:]
        ssp_meta['z_sun'] = f_ssp.attrs.get('z_sun', BAGPIPES_Z_SUN)
        
        if ssp_mmap_dir != ssp_cache:       # no valid cache: read and dump (into the persistent cache when enabled)
            # Cast to float32 to save 50% memory [Option 2]
            # Dump to disk for shared memory access [Option 1]
            dump(f_ssp['stellar_continuum_spectra'][:].astype(np.float32), os.path.join(ssp_mmap_dir, 'cont.mmap'))
            dump(f_ssp['nebular_emission_spectra'][:].astype(np.float32), os.path.join(ssp_mmap_dir, 'neb.mmap'))
            dump(f_ssp['stellar_mass'][:].astype(np.float32), os.path.join(ssp_mmap_dir, 'mass.mmap'))
            gc.collect()
            if ssp_cache:
                ssp_mmap_dir = _ssp_cache_publish(ssp_mmap_dir, ssp_cache)

    # Dust normalization loading
    if isinstance(scale_dust_redshift, str):
        data = np.loadtxt(str(importlib.resources.files('galsyn.data').joinpath("Vogelsberger20_scale_dust.txt")))
        n_d_z, n_d_t = data[:,0], data[:,1]
    else: n_d_z, n_d_t = np.asarray(scale_dust_redshift["z"]), np.asarray(scale_dust_redshift["tau_dust"])
    s_d_t = tau_dust_given_z(snap_z, n_d_z, n_d_t)
    if dust_method == 'los_physical':
        # physical per-star law (dust.PHYSICAL_CONTINUUM_V1): tau normalisation tau_g(z); A_lambda = Gamma(tau_V kappa_lambda) in the workers
        user = dict(physical_dust_params or {})
        phys = dict(PHYSICAL_CONTINUUM_V2 if user.get('inclination_term', True) else PHYSICAL_CONTINUUM_V1); phys.update(user)
        if abs(working_pix_kpc - phys['working_pixel_kpc']) > 1e-6:
            print('Warning: dust_method=los_physical was calibrated with smoothing_length = %.3f kpc, not %.3f kpc.' % (phys['working_pixel_kpc'], working_pix_kpc))
        lsd = galaxy_log_sigma_dust(s_c, s_m, g_c, g_m, g_z, g_sfr, g_lt) if phys.get('beta_S', 0.0) != 0.0 else np.nan
        cos_i = np.nan
        if phys.get('inclination_term', False):      # viewing-angle term: angle between this line of sight and the stellar disk normal
            n_disk, order = galaxy_disk_normal(s_c, s_v, s_m)
            if np.all(np.isfinite(n_disk)): cos_i = view_cos_incl(n_disk, polar_angle_deg, azimuth_angle_deg)
            else: print('Warning: disk orientation undefined (fewer than 100 stars); los_physical viewing-angle term skipped.')
            print('los_physical: |cos i| to the stellar disk normal = %.3f (rotational order %.2f), beta_i(grains) = %.4f' % (cos_i, order, physical_beta_i(phys)))
        s_d_t = physical_tau_g(snap_z, lsd, phys, cos_incl=cos_i)
        phys['cos_incl'] = float(cos_i)
        av_sfrden_relation = phys
        print('los_physical: tau_g = %.3f, grain = %s, eps = %.3f, fixed_dust_mass = %s (lt shift %+.3f dex)' % (s_d_t, phys['grain'] if isinstance(phys['grain'], str) else 'user arrays',
              phys.get('eps', 1.0), bool(phys.get('fixed_dust_mass', False)), physical_lt_shift(phys)))

    if dust_method == 'sfr_AV' and (av_sfrden_relation is None or (isinstance(av_sfrden_relation, str) and av_sfrden_relation == 'los_physical')):
        # built-in relation that emerges from los_physical: diffuse A_V vs instantaneous Sigma_SFR for this z and working pixel
        av_sfrden_relation = sfr_av_builtin_relation(snap_z, working_pix_kpc)
        print('sfr_AV: built-in los_physical relation (z = %.3f, working pixel %.3f kpc) with the los_physical effective curve' % (snap_z, working_pix_kpc))
    elif dust_method == 'sfr_AV' and not isinstance(av_sfrden_relation, dict):
        raise ValueError("av_sfrden_relation must be a dict {'log_SFR_density', 'log_AV'}, None or 'los_physical'.")

    # Define the fixed observed-frame wavelength grid for output spectra
    f_g_o_w = np.arange(rest_wave_min*(1+z), (rest_wave_max+rest_delta_wave)*(1+z), rest_delta_wave*(1+z)) if output_pixel_spectra else np.array([])
    num_w = f_g_o_w.size
    de_params, f_g_o_w_ir = (dustem.dust_emission_params(dust_emission_params), None) if add_dust_emission else (None, None)
    if add_dust_emission and output_pixel_spectra:      # dust emission: extend the output grid into the IR, log-spaced beyond rest_wave_max
        f_g_o_w_ir = dustem.ir_wave_grid(f_g_o_w[-1] / (1+z), de_params['ir_rest_wave_max'], de_params['ir_dex_step']) * (1+z)
        f_g_o_w = np.concatenate([f_g_o_w, f_g_o_w_ir]); num_w = f_g_o_w.size
    if add_dust_emission and dustem.borrow_enabled(de_params['borrow_radius_kpc']):      # dust emission: neighbour dust for spaxels with stars but no cold gas
        cold_g = (g_sfr > 0.0) | (g_lt < de_params['cold_gas_logT'])
        mz_w, m_w, need = np.zeros((dimy, dimx)), np.zeros((dimy, dimx)), np.zeros((dimy, dimx), dtype=bool)
        for ii in range(dimy):
            for jj in range(dimx):
                gi_ = np.asarray([x[0] for x in g_mem[ii][jj]], dtype=int)
                gi_ = gi_[cold_g[gi_] & np.isfinite(g_m[gi_])] if gi_.size else gi_
                mz_w[ii, jj], m_w[ii, jj] = np.nansum(g_m[gi_] * g_z[gi_]), np.nansum(g_m[gi_])
                need[ii, jj] = len(s_mem[ii][jj]) > 0 and m_w[ii, jj] <= 0
        r_max = max(dimy, dimx) if de_params['borrow_radius_kpc'] is None else int(np.ceil(de_params['borrow_radius_kpc'] / working_pix_kpc))
        bmz, bz, _ = dustem.borrow_neighbour_dust(mz_w, m_w, need, r_max)
        de_params = dict(de_params, _borrow=(bmz, bz))

    # Allocation for working grid maps
    w_map_mw_age, w_map_stars_mw_zsol, w_map_stars_mass = np.zeros((dimy,dimx)), np.zeros((dimy,dimx)), np.zeros((dimy,dimx))
    w_map_sfr_100, w_map_sfr_30, w_map_sfr_10 = np.zeros((dimy,dimx)), np.zeros((dimy,dimx)), np.zeros((dimy,dimx))
    w_map_gas_mw_zsol, w_map_gas_mass, w_map_sfr_inst = np.zeros((dimy,dimx)), np.zeros((dimy,dimx)), np.zeros((dimy,dimx))
    w_map_effL, w_map_sum_dAV, w_map_n_stars = np.zeros((dimy,dimx,4)), np.zeros((dimy,dimx)), np.zeros((dimy,dimx))
    w_map_flux, w_map_flux_dust = np.zeros((dimy,dimx,len(filters))), np.zeros((dimy,dimx,len(filters)))
    w_map_flux_neb, w_map_flux_neb_dust = np.zeros((dimy,dimx,len(filters))), np.zeros((dimy,dimx,len(filters)))
    w_map_spec_n, w_map_spec_d = (np.zeros((dimy, dimx, num_w)), np.zeros((dimy, dimx, num_w))) if output_pixel_spectra else (None, None)
    w_map_lw = {k: np.full((dimy, dimx), np.nan) for k in ['age_n', 'age_d', 'z_n', 'z_d', 'v_n', 'v_d', 'v_neb', 'v_s_mw', 'v_g_mw', 'v_s_disp', 'v_g_disp']}
    w_map_gas_logu = np.full((dimy, dimx), np.nan)

    tasks = [(ii, jj, s_mem[ii][jj], g_mem[ii][jj]) for ii in range(dimy) for jj in range(dimx)]
    tasks.sort(key=lambda x: len(x[2]) + len(x[3]), reverse=True)
    if include_agn:
        tasks = [t + (agn_px.get((t[0], t[1])),) for t in tasks]

    try:
        _initargs = (ssp_code, snap_z, pix_area_kpc2_working, 
                                        filters, filter_transmission_path, 
                                        igm_type, dust_index_bc, dust_index, 
                                        t_esc, dust_eta, s_d_t, cosmo_str, 
                                        dust_law, bump_amp, bump_dwave, 
                                        salim_a0, salim_a1, salim_a2, salim_a3, 
                                        salim_RV, salim_B, 
                                        s_m, s_age, s_z, s_im, s_v_los, s_c, g_m, 
                                        g_sfr, g_z, g_lt, g_mh, g_v_los, g_c, 
                                        ssp_interpolation_method, 
                                        output_pixel_spectra, f_g_o_w.tolist(),
                                        dust_method, av_sfrden_relation,
                                        max_dist_neb, log_xi_ion, epsilon, 
                                        ssp_mmap_dir, ssp_meta, bc_method, bc_fcov, de_params)
        if n_jobs == 1:      # joblib (>= 1.5) does not run `initializer` for the sequential backend
            init_worker(*_initargs)
        with tqdm_joblib(total=len(tasks), desc="Processing pixels") as pb:
            results = Parallel(n_jobs=n_jobs, initializer=init_worker, initargs=_initargs)(delayed(_process_pixel_data)(*t) for t in tasks)

        dump_list = []
        for ii, jj, pd in results:
            if DUMP_PATH and 'dump' in pd: dump_list.append(pd['dump'])
            w_map_stars_mass[ii,jj], w_map_mw_age[ii,jj], w_map_stars_mw_zsol[ii,jj] = pd['map_stars_mass'], pd['map_mw_age'], pd['map_stars_mw_zsol']
            w_map_sfr_100[ii,jj], w_map_sfr_30[ii,jj], w_map_sfr_10[ii,jj] = pd['map_sfr_100'], pd['map_sfr_30'], pd['map_sfr_10']
            w_map_gas_mass[ii,jj], w_map_sfr_inst[ii,jj], w_map_gas_mw_zsol[ii,jj] = pd['map_gas_mass'], pd['map_sfr_inst'], pd['map_gas_mw_zsol']
            w_map_effL[ii,jj], w_map_sum_dAV[ii,jj], w_map_n_stars[ii,jj] = pd['map_effL'], pd['map_sum_dAV'], pd['map_n_stars']
            w_map_flux[ii,jj], w_map_flux_dust[ii,jj] = pd['map_flux'], pd['map_flux_dust']
            if _NEB_IMG: w_map_flux_neb[ii,jj], w_map_flux_neb_dust[ii,jj] = pd['map_flux_neb'], pd['map_flux_neb_dust']
            w_map_gas_logu[ii, jj] = pd['map_gas_logu']

            if output_pixel_spectra: 
                w_map_spec_n[ii,jj], w_map_spec_d[ii,jj] = pd['obs_spectra_nodust_igm'], pd['obs_spectra_dust_igm']
            
            w_map_lw['age_n'][ii,jj], w_map_lw['age_d'][ii,jj], w_map_lw['z_n'][ii,jj], w_map_lw['z_d'][ii,jj] = pd['map_lw_age_nodust'], pd['map_lw_age_dust'], pd['map_lw_zsol_nodust'], pd['map_lw_zsol_dust']
            w_map_lw['v_s_mw'][ii,jj], w_map_lw['v_g_mw'][ii,jj], w_map_lw['v_s_disp'][ii,jj], w_map_lw['v_g_disp'][ii,jj] = pd['map_stars_mw_vel_los'], pd['map_gas_mw_vel_los'], pd['map_stars_vel_disp_los'], pd['map_gas_vel_disp_los']
            w_map_lw['v_n'][ii,jj], w_map_lw['v_d'][ii,jj], w_map_lw['v_neb'][ii,jj] = pd['map_lw_vel_los_nodust'], pd['map_lw_vel_los_dust'], pd['map_lw_vel_los_nebular']

        if add_dust_emission:      # dust-emission maps and IR-only band fluxes (erg/s/cm2/A until the unit conversion below)
            # the dust-heating law (dust_emission.RT_CALIBRATED_COEFFS): built here, needs the whole map
            w_de, w_flux_dustem, de_extra = _calibrated_dust_emission(results, dimy, dimx, de_params, working_pix_kpc, filters, f_t_g, cosmo, snap_z,
                                                                      f_g_o_w, w_map_flux_dust, w_map_spec_d)
            de_extra = {n: rebin_map(v, rebin_factor, mode='sum') for n, v in de_extra.items()}
            de_maps, map_flux_dustem_summed = _rebin_dust_emission(w_de, rebin_factor), rebin_map(w_flux_dustem, rebin_factor, mode='sum')
            map_flux_dustem = np.stack([convert_flux_map(map_flux_dustem_summed[:,:,i], f_w_p_g[filters[i]], to_unit=flux_unit, pixel_scale_arcsec=pix_arcsec) for i in range(len(filters))], axis=2)

    finally:
        # Final cleanup of shared memory files [Option 1] (the persistent SSP cache is kept)
        if ssp_mmap_dir != ssp_cache:
            shutil.rmtree(ssp_mmap_dir)

    if include_agn:      # AGN module: AGN-only images and the absorbed AGN luminosity map (map_agn_L_abs, erg/s, for the dust-emission budget)
        w_map_flux_agn, w_map_flux_agn_dust, w_map_agn_L_abs = agn_collect_pixel_results(results, dimy, dimx, len(filters), agn_tab)
        map_agn_L_abs = rebin_map(w_map_agn_L_abs, rebin_factor, mode='sum')
        map_flux_agn_summed, map_flux_agn_dust_summed = rebin_map(w_map_flux_agn, rebin_factor, mode='sum'), rebin_map(w_map_flux_agn_dust, rebin_factor, mode='sum')
        map_flux_agn = np.stack([convert_flux_map(map_flux_agn_summed[:,:,i], f_w_p_g[filters[i]], to_unit=flux_unit, pixel_scale_arcsec=pix_arcsec) for i in range(len(filters))], axis=2)
        map_flux_agn_dust = np.stack([convert_flux_map(map_flux_agn_dust_summed[:,:,i], f_w_p_g[filters[i]], to_unit=flux_unit, pixel_scale_arcsec=pix_arcsec) for i in range(len(filters))], axis=2)

    # FLUX CONSERVING REBINNING TO USER PIXEL SIZE
    # The raw values in w_map_flux are in erg/s/cm2/A (linear flux density).
    # To conserve flux, we sum the sub-pixels within each target pixel.
    map_flux_summed = rebin_map(w_map_flux, rebin_factor, mode='sum')
    map_flux_dust_summed = rebin_map(w_map_flux_dust, rebin_factor, mode='sum')
    
    # Rebin properties using mean (physical quantities like age/metallicity)
    map_stars_mass = rebin_map(w_map_stars_mass, rebin_factor, mode='sum')
    map_mw_age = rebin_map(w_map_mw_age, rebin_factor, mode='mean')
    map_stars_mw_zsol = rebin_map(w_map_stars_mw_zsol, rebin_factor, mode='mean')
    map_sfr_100 = rebin_map(w_map_sfr_100, rebin_factor, mode='sum')
    map_sfr_30 = rebin_map(w_map_sfr_30, rebin_factor, mode='sum')
    map_sfr_10 = rebin_map(w_map_sfr_10, rebin_factor, mode='sum')
    map_gas_mass = rebin_map(w_map_gas_mass, rebin_factor, mode='sum')
    map_sfr_inst = rebin_map(w_map_sfr_inst, rebin_factor, mode='sum')
    map_gas_mw_zsol = rebin_map(w_map_gas_mw_zsol, rebin_factor, mode='mean')
    # effective attenuation: sum the luminosities (and counts) when rebinning, THEN take the ratio
    map_effL = rebin_map(w_map_effL, rebin_factor, mode='sum')
    map_sum_dAV = rebin_map(w_map_sum_dAV, rebin_factor, mode='sum')
    map_n_stars = rebin_map(w_map_n_stars, rebin_factor, mode='sum')
    with np.errstate(divide='ignore', invalid='ignore'):
        map_eff_A_V = -2.5*np.log10(np.where(map_effL[:, :, 0] > 0, map_effL[:, :, 1]/map_effL[:, :, 0], np.nan))
        map_eff_A_V_cont = -2.5*np.log10(np.where(map_effL[:, :, 2] > 0, map_effL[:, :, 3]/map_effL[:, :, 2], np.nan))
        map_dust_mean_AV_all = np.where(map_n_stars > 0, map_sum_dAV/map_n_stars, np.nan)
    map_gas_logu = rebin_map(w_map_gas_logu, rebin_factor, mode='mean')
    if DUMP_PATH:
        with h5py.File(DUMP_PATH, 'w') as fd:
            fd['i'] = np.concatenate([np.full(len(d[2]), d[0], dtype=np.int32) for d in dump_list])
            fd['j'] = np.concatenate([np.full(len(d[2]), d[1], dtype=np.int32) for d in dump_list])
            fd['age_gyr'] = np.concatenate([d[2] for d in dump_list]); fd['gz'] = np.concatenate([d[3] for d in dump_list])
            fd['nH_cm2'] = np.concatenate([d[4] for d in dump_list]); fd['L'] = np.concatenate([d[5] for d in dump_list])
            fd['wave_edges_A'] = STAR_DUMP_EDGES; fd['sfr_inst_map'] = w_map_sfr_inst; fd['gas_mass_map'] = w_map_gas_mass
            if _DUMP_SPLIT:
                fd['L_cont'] = np.concatenate([d[6] for d in dump_list]); fd['L_neb'] = np.concatenate([d[7] for d in dump_list])
                fd['zmet_star'] = np.concatenate([d[8] for d in dump_list]); fd['mass_star'] = np.concatenate([d[9][:, 0] for d in dump_list]); fd['init_mass_star'] = np.concatenate([d[9][:, 1] for d in dump_list])
                fd['gas_logu_map'] = w_map_gas_logu
                fd.attrs.update(dict(dump_split=1, nebular_in_L=int(not _NO_NEB)))
            fd.attrs.update(dict(z=snap_z, working_pix_kpc=working_pix_kpc, pix_kpc=pix_kpc, rebin_factor=rebin_factor, dim_kpc=dim_kpc,
                                 scale_dust_tau=s_d_t, t_esc=t_esc, dust_eta=dust_eta, dust_index_bc=dust_index_bc, dust_law=dust_law,
                                 polar=polar_angle_deg, azimuth=azimuth_angle_deg, N_H0=2.1e21, L_unit='Lsun/Angstrom, band-averaged'))

    map_lw_final = {k: rebin_map(v, rebin_factor, mode='mean') for k, v in w_map_lw.items()}
    
    if output_pixel_spectra:
        # Sum the spectra cubes to preserve total flux per pixel
        map_spec_nodust = rebin_map(w_map_spec_n, rebin_factor, mode='sum')
        map_spec_dust = rebin_map(w_map_spec_d, rebin_factor, mode='sum')

    # FINAL UNIT CONVERSION
    # Now convert the summed erg/s/cm2/A into the user's requested unit.
    # We use the FINAL pix_arcsec to handle MJy/sr correctly.
    map_flux = np.zeros((map_flux_summed.shape[0], map_flux_summed.shape[1], len(filters)))
    map_flux_dust = np.zeros_like(map_flux)

    for i in range(len(filters)): 
        map_flux[:,:,i] = convert_flux_map(map_flux_summed[:,:,i], f_w_p_g[filters[i]], to_unit=flux_unit, pixel_scale_arcsec=pix_arcsec)
        map_flux_dust[:,:,i] = convert_flux_map(map_flux_dust_summed[:,:,i], f_w_p_g[filters[i]], to_unit=flux_unit, pixel_scale_arcsec=pix_arcsec)

    # SAVE TO FITS
    if name_out_img is not None:
        try:
            hdul = fits.HDUList()
            final_dimy, final_dimx = map_flux.shape[0], map_flux.shape[1]

            # 1. Primary HDU & Multi-band Photometry
            if map_flux.shape[2] > 0:
                primary_data = map_flux[:, :, 0]
                prihdr = fits.Header()
                prihdr['COMMENT'] = 'Primary Image: First band (no dust)'
                prihdr['CRPIX1'] = final_dimx / 2.0 + 0.5
                prihdr['CRPIX2'] = final_dimy / 2.0 + 0.5
                prihdr['CDELT1'] = pix_kpc
                prihdr['CDELT2'] = pix_kpc
                prihdr['CUNIT1'] = 'kpc'
                prihdr['CUNIT2'] = 'kpc'
                prihdr['REDSHIFT'] = snap_z
                prihdr['POLAR'] = polar_angle_deg
                prihdr['AZIMUTH'] = azimuth_angle_deg
                prihdr['DIM_KPC'] = dim_kpc
                prihdr['PIX_KPC'] = pix_kpc
                prihdr['PIXSIZE'] = pix_arcsec
                prihdr['BUNIT'] = flux_unit
                prihdr['SSP_CODE'] = ssp_code
                prihdr['SM_LEN'] = smoothing_length
                prihdr['DUST_MET'] = dust_method
                if dust_method == 'los_physical':      # parameters of the physical law in the header
                    for k_, h_ in (('lt', 'PHYS_LT'), ('beta_z', 'PHYS_BZ'), ('beta_S', 'PHYS_BS'), ('p', 'PHYS_P'), ('w', 'PHYS_W'), ('eps', 'PHYS_EPS')):
                        prihdr[h_] = float(av_sfrden_relation.get(k_, 0.0))
                    prihdr['PHYS_TAU'] = float(s_d_t)
                    prihdr['PHYS_INC'] = bool(av_sfrden_relation.get('inclination_term', False))
                    if prihdr['PHYS_INC']:
                        c_ = float(av_sfrden_relation['cos_incl'])    # NaN when the disk orientation is undefined (< 100 stars; term skipped): FITS headers cannot hold NaN
                        prihdr['PHYS_COS'] = (c_, '|cos i| to the stellar disk normal') if np.isfinite(c_) else (-1.0, 'undefined (< 100 stars): viewing-angle term skipped')
                        prihdr['PHYS_BIE'] = physical_beta_i(av_sfrden_relation)
                    prihdr['PHYS_GRN'] = str(av_sfrden_relation['grain'])[:60] if isinstance(av_sfrden_relation['grain'], str) else 'user arrays'
                    prihdr['PHYS_FDM'] = (bool(av_sfrden_relation.get('fixed_dust_mass', False)), 'fixed_dust_mass: lt shifted by the grain kappa_V')
                elif dust_method == 'sfr_AV' and av_sfrden_relation.get('source') == 'los_physical':
                    prihdr['SFRAV_RL'] = ('los_physical', 'built-in sfr_AV relation')
                    prihdr['SFRAV_CV'] = ('physical', 'los_physical effective curve')
                elif dust_method in ('los', 'sfr_AV'):     # parameters of the original diffuse recipes
                    prihdr['DUST_LAW'] = (int(dust_law), 'diffuse dust law (0 = modified Calzetti, ...)')
                    if np.ndim(dust_index) == 0: prihdr['DUST_IDX'] = (float(dust_index), 'diffuse power-law index')
                    if np.ndim(bump_amp) == 0: prihdr['BUMP_AMP'] = (float(bump_amp), '2175 A bump amplitude')
                    prihdr['DUST_ZSC'] = (str(scale_dust_redshift)[:60], 'scale_dust_redshift')
                # birth clouds, nebular / dust emission, IGM and the input galaxy
                prihdr['BC_METH'] = (str(bc_method), 'birth-cloud model')
                prihdr['BC_TESC'] = (float(t_esc), 'age limit of birth-cloud stars [Gyr]')
                if bc_method == 'covering':
                    from .dust import _BC_TABLE_FILE
                    prihdr['BC_FCOV'] = (float(bc_fcov), 'birth-cloud covering fraction')
                    prihdr['BC_TABL'] = (os.path.splitext(os.path.basename(_BC_TABLE_FILE))[0][:60], 'birth-cloud transmission table')
                else:
                    prihdr['BC_ETA'] = (float(dust_eta), 'dust_eta: A_BC / A_V,diffuse')
                    prihdr['BC_INDX'] = (float(dust_index_bc), 'dust_index_bc: birth-cloud power-law index')
                prihdr['NEBULAR'] = (not _NO_NEB, 'nebular emission included')
                prihdr['DUSTEMIS'] = (bool(add_dust_emission), 'dust emission included')
                prihdr['IGM_TYPE'] = (int(igm_type), 'IGM attenuation model')
                prihdr['SIM_FILE'] = (os.path.basename(str(sim_file))[:60], 'input simulation file')
                primary_hdu = fits.PrimaryHDU(data=primary_data, header=prihdr)
                hdul.append(primary_hdu)

                for i_band in range(len(filters)):
                    ext_hdr = fits.Header()
                    ext_hdr['EXTNAME'] = 'NODUST_'+filters[i_band].upper() 
                    ext_hdr['FILTER'] = filters[i_band] 
                    ext_hdr['COMMENT'] = f'Flux for filter: {filters[i_band]}' 
                    ext_hdr['BUNIT'] = flux_unit
                    hdul.append(fits.ImageHDU(data=map_flux[:, :, i_band], header=ext_hdr))

                for i_band in range(len(filters)):
                    ext_hdr = fits.Header()
                    ext_hdr['EXTNAME'] = 'DUST_'+filters[i_band].upper() 
                    ext_hdr['FILTER'] = filters[i_band] 
                    ext_hdr['COMMENT'] = f'Flux (with dust) for filter: {filters[i_band]}' 
                    ext_hdr['BUNIT'] = flux_unit
                    hdul.append(fits.ImageHDU(data=map_flux_dust[:, :, i_band], header=ext_hdr))
                if _NEB_IMG:                     # nebular-only images (dust-free and attenuated)
                    for i_band in range(len(filters)):
                        if not _neb_sel(filters[i_band]): continue
                        for tag, wm in (('NEB_', w_map_flux_neb), ('NEBDUST_', w_map_flux_neb_dust)):
                            summed = rebin_map(wm[:, :, i_band], rebin_factor, mode='sum')
                            ext_hdr = fits.Header(); ext_hdr['EXTNAME'] = tag + filters[i_band].upper(); ext_hdr['FILTER'] = filters[i_band]
                            ext_hdr['COMMENT'] = f'Nebular emission only ({"with" if tag == "NEBDUST_" else "no"} dust) for filter: {filters[i_band]}'
                            ext_hdr['BUNIT'] = flux_unit
                            hdul.append(fits.ImageHDU(data=convert_flux_map(summed, f_w_p_g[filters[i_band]], to_unit=flux_unit, pixel_scale_arcsec=pix_arcsec), header=ext_hdr))
            else:
                hdul.append(fits.PrimaryHDU())

            # 2. Property Maps (Mass, Age, Z, Velocity)
            # Map the rebinned data to their original naming convention
            map_data_to_save = {
                'STARS_MASS': map_stars_mass,
                'MW_AGE': map_mw_age,
                'STARS_MW_ZSOL': map_stars_mw_zsol,
                'SFR_100MYR': map_sfr_100,
                'SFR_30MYR': map_sfr_30,
                'SFR_10MYR': map_sfr_10,
                'GAS_MASS': map_gas_mass,
                'SFR_INST': map_sfr_inst,
                'GAS_MW_ZSOL': map_gas_mw_zsol,
                'DUST_MEAN_AV_ALLSTARS': map_dust_mean_AV_all,
                'EFF_A_REST_V': map_eff_A_V,
                'EFF_A_REST_V_CONT': map_eff_A_V_cont,
                'GAS_LOGU': map_gas_logu,
                'LW_AGE_NODUST': map_lw_final['age_n'],
                'LW_AGE_DUST': map_lw_final['age_d'],
                'LW_ZSOL_NODUST': map_lw_final['z_n'],
                'LW_ZSOL_DUST': map_lw_final['z_d'],
                'STARS_MW_VEL_LOS': map_lw_final['v_s_mw'],
                'GAS_MW_VEL_LOS': map_lw_final['v_g_mw'],
                'STARS_VEL_DISP_LOS': map_lw_final['v_s_disp'],
                'GAS_VEL_DISP_LOS': map_lw_final['v_g_disp'],
                'LW_VEL_LOS_NODUST': map_lw_final['v_n'],
                'LW_VEL_LOS_DUST': map_lw_final['v_d'],
                'LW_VEL_LOS_NEBULAR': map_lw_final['v_neb']
            }

            for map_name, data_array in map_data_to_save.items():
                if data_array is not None:
                    ext_hdr = fits.Header()
                    ext_hdr['EXTNAME'] = map_name
                    ext_hdr['COMMENT'] = f'Map of {map_name.replace("_", " ").title()}'
                    if map_name.startswith(('EFF_A_REST', 'DUST_MEAN_AV_ALLSTARS')):
                        ext_hdr['BUNIT'] = 'mag'
                    elif 'AGE' in map_name:
                        ext_hdr['BUNIT'] = 'Gyr'
                    elif 'ZSOL' in map_name: 
                        ext_hdr['BUNIT'] = 'Z/Zsun'
                    elif 'VEL' in map_name: 
                        ext_hdr['BUNIT'] = 'km/s'
                    elif 'MASS' in map_name: 
                        ext_hdr['BUNIT'] = 'Msun'
                    elif 'SFR' in map_name: 
                        ext_hdr['BUNIT'] = 'Msun/yr'
                    
                    hdul.append(fits.ImageHDU(data=data_array, header=ext_hdr))

            # 3. Spectral Cubes
            if output_pixel_spectra:
                # Transpose the rebinned data cube from (y, x, wave) to (wave, y, x)
                trans_nodust = map_spec_nodust.transpose((2, 0, 1))
                trans_dust = map_spec_dust.transpose((2, 0, 1))

                for ext_name, data_cube in [('OBS_SPEC_NODUST', trans_nodust), 
                                            ('OBS_SPEC_DUST', trans_dust)]:
                    h = fits.Header()
                    h['EXTNAME'] = ext_name
                    h['COMMENT'] = 'Observed-frame spectra'
                    h['CRPIX1'] = 1.0
                    h['CRVAL1'] = f_g_o_w[0] if f_g_o_w.size > 0 else 0.0
                    h['CDELT1'] = (f_g_o_w[1] - f_g_o_w[0]) if f_g_o_w.size > 1 else 0.0
                    h['CUNIT1'] = 'Angstrom'
                    h['CRPIX2'] = final_dimy / 2.0 + 0.5
                    h['CDELT2'] = pix_kpc
                    h['CUNIT2'] = 'kpc'
                    h['CRPIX3'] = final_dimx / 2.0 + 0.5
                    h['CDELT3'] = pix_kpc
                    h['CUNIT3'] = 'kpc'
                    h['BUNIT'] = 'erg/s/cm2/Angstrom'
                    hdul.append(fits.ImageHDU(data=data_cube, header=h))
                
                # Wavelength Binary Table
                if f_g_o_w.size > 0:
                    col = fits.Column(name='WAVELENGTH', format='D', array=f_g_o_w)
                    hdul.append(fits.BinTableHDU.from_columns([col], name='WAVELENGTH_GRID'))

            if include_agn:      # AGN module: AGN-only images, AGN_L_ABS map and per-BH table
                agn_append_hdus(hdul, filters, map_flux_agn, map_flux_agn_dust, map_agn_L_abs, agn_tab, flux_unit, rebin_factor)
            if add_dust_emission:      # dust-emission module: IR-only images, dust maps and header summary
                _append_dust_emission_hdus(hdul, filters, map_flux_dustem, de_maps, w_de, flux_unit, de_params, f_g_o_w_ir, de_extra)

            # Write to file
            output_dir = os.path.dirname(name_out_img)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)

            hdul.writeto(name_out_img, overwrite=True, output_verify='fix')
            print(f"Galaxy image synthesis completed successfully and results saved to FITS file: {name_out_img}")

        except Exception as e:
            print(f"Error saving FITS file {name_out_img}: {e}")