import sys, os
import numpy as np
from galsyn import config
import importlib.resources 

wave_V = 0.5500      # in micron

def tau_dust_given_z(z, norm_dust_z, norm_dust_tau):
    """
    Calculates the dust optical depth normalization at a given redshift.

    This function interpolates a given relation between redshift and dust tau,
    often based on simulation results like Vogelsberger+2020.

    Args:
        z (float): The target redshift.
        norm_dust_z (array-like): The array of redshifts for the normalization relation.
        norm_dust_tau (array-like): The array of corresponding tau values.

    Returns:
        float: The interpolated dust optical depth normalization at the given redshift.
    """
    norm_dust_z = np.asarray(norm_dust_z)
    norm_dust_tau = np.asarray(norm_dust_tau)
    
    from scipy.interpolate import interp1d
    
    # based on Vogelsberger+2020 (Table 3)
    f = interp1d(norm_dust_z, norm_dust_tau, fill_value="extrapolate")
    return f(z)

def drude_profile(Bump_strength, wave_um, dwave=0.035):
    """
    Calculates the Drude profile for the 2175 Angstrom UV bump.

    Args:
        Bump_strength (float): The amplitude or strength of the UV bump feature.
        wave_um (array-like): Wavelength in units of microns.
        dwave (float): The FWHM of the bump in microns. Default to 0.035.

    Returns:
        np.ndarray: The Drude profile D(lambda) corresponding to the input wavelengths.
    """
    wave0 = 0.2175
    part1 = wave_um * wave_um * dwave * dwave
    part2 = np.square((wave_um*wave_um) - (wave0*wave0))  

    D_lambda = Bump_strength * part1 / (part2 + part1)
    return D_lambda

def bump_amp_from_dust_index(dust_index):
    """
    Derives the UV bump amplitude from the dust index.
    This relationship is based on the findings of Kriek & Conroy (2013).

    Args:
        dust_index (float): The power-law slope modifier for the dust curve.

    Returns:
        float: The calculated UV bump amplitude.
    """
    # Based on Kriek & Conroy (2013)
    return 0.85 - 1.9*dust_index

def unresolved_dust_birth_cloud_Alambda_per_AV(wave_ang, dust_index_bc=-0.7):
    """
    Calculates a simple power-law attenuation for stellar birth clouds.

    Args:
        wave_ang (array-like): Wavelength in Angstroms.
        dust_index_bc (float, optional): The power-law slope for the birth cloud
                                         component. Defaults to -0.7.

    Returns:
        np.ndarray: The normalized attenuation curve A(lambda)/A(V).
    """
    wave_V_ang = wave_V * 1e+4
    Alambda_per_AV = np.power(wave_ang/wave_V_ang, dust_index_bc)
    return Alambda_per_AV

def calzetti_dust_klambda(wave_ang):
    """
    Calculates the k(lambda) reddening curve for the Calzetti+00 law.
    This is a helper function that implements the piecewise function for the
    Calzetti starburst attenuation law.

    Args:
        wave_ang (array-like): Wavelength in Angstroms.

    Returns:
        np.ndarray: The reddening curve k(lambda).
    """
    # Each branch is evaluated element-wise and kept in the input order. The previous version concatenated the
    # <= 0.63 um and > 0.63 um branches, which was only correct for ascending input and failed for scalars
    # (values for ascending input are unchanged).
    wave_um = np.asarray(wave_ang, dtype=float)/1e+4     # in micron
    blue = wave_um <= 0.63
    k_lambda = np.empty(wave_um.shape)
    w1 = wave_um[blue]
    k_lambda[blue] = 4.05 + (2.659*(-2.156 + (1.509/w1) - (0.198/w1/w1) + (0.011/w1/w1/w1)))
    w2 = wave_um[~blue]
    k_lambda[~blue] = 4.05 + (2.659*(-1.857 + (1.040/w2)))

    return k_lambda

def calzetti_dust_Alambda_per_AV(wave_ang):
    """
    Calculates the normalized Calzetti+00 starburst attenuation law.

    Args:
        wave_ang (array-like): Wavelength in Angstroms.

    Returns:
        np.ndarray: The normalized attenuation curve A(lambda)/A(V).
    """
    k_lambda = calzetti_dust_klambda(wave_ang)
    Alambda_per_AV = k_lambda/4.05
    return Alambda_per_AV

def modified_calzetti_dust_Alambda_per_AV(wave_ang, dust_index=0.0, bump_amp=None, bump_dwave=0.035):
    """
    Calculates a modified Calzetti law with a UV bump and power-law tilt.

    Args:
        wave_ang (array-like): Wavelength in Angstroms.
        dust_index (float, optional): The power-law slope modifier. Defaults to 0.0.
        bump_amp (float, optional): The UV bump amplitude. If None, it is derived
                                    from `dust_index`. Defaults to None.
        bump_dwave (float, optional): The width of the 2175 Bump in microns. Default to 0.035. 

    Returns:
        np.ndarray: The normalized modified Calzetti attenuation curve.
    """
    k_lambda = calzetti_dust_klambda(wave_ang)

    if bump_amp is None:
        bump_amp = bump_amp_from_dust_index(dust_index)

    wave_um = wave_ang/1e+4
    D_lambda = drude_profile(bump_amp, wave_um, dwave=bump_dwave)
    Alambda_per_AV = (k_lambda + D_lambda)*np.power(wave_um/wave_V, dust_index)/4.05
    return Alambda_per_AV

def salim18_dust_Alambda_per_AV(wave_ang, salim_a0, salim_a1, salim_a2, salim_a3, salim_B, salim_RV):
    """
    Calculates the Salim+18 dust attenuation law.

    Args:
        wave_ang (array-like): Wavelength in Angstroms.
        salim_a0, a1, a2, a3 (float): Polynomial coefficients for the curve.
        salim_B (float): The strength of the UV bump.
        salim_RV (float): The ratio of total to selective extinction, R(V).

    Returns:
        np.ndarray: The normalized Salim+18 attenuation curve A(lambda)/A(V).
    """
    wave_um = wave_ang/1e+4      # in micron

    D_lambda = drude_profile(salim_B, wave_um)
    k_lambda = salim_a0 + (salim_a1/wave_um) + (salim_a2/wave_um/wave_um) + (salim_a3/wave_um/wave_um/wave_um) + D_lambda + salim_RV

    Alambda_per_AV = k_lambda / salim_RV
    return Alambda_per_AV

def _load_and_interpolate_dust_law(wave_ang, data_file_name):
    """Internal helper to load and interpolate a tabulated dust law."""
    from scipy.interpolate import interp1d
    
    try:
        data_path = str(importlib.resources.files('galsyn.data').joinpath(data_file_name))
        data = np.loadtxt(data_path)
        f = interp1d(data[:, 0], data[:, 1], fill_value="extrapolate")
        return f(wave_ang)
    except Exception as e:
        print(f"Error loading dust data from {data_file_name}: {e}")
        sys.exit(1)

def fitzpatrick99_dust_Alambda_per_AV(wave_ang):
    """
    Loads and interpolates the Fitzpatrick (1999) Milky Way extinction law.

    Args:
        wave_ang (array-like): Wavelength in Angstroms.

    Returns:
        np.ndarray: The interpolated, normalized extinction curve A(lambda)/A(V).
    """
    return _load_and_interpolate_dust_law(wave_ang, "fitzpatrick99.txt")

def ccm89_dust_Alambda_per_AV(wave_ang):
    """
    Loads and interpolates the Cardelli, Clayton, & Mathis (1989) MW extinction law.

    Args:
        wave_ang (array-like): Wavelength in Angstroms.

    Returns:
        np.ndarray: The interpolated, normalized extinction curve A(lambda)/A(V).
    """
    return _load_and_interpolate_dust_law(wave_ang, "ccm89.txt")

def lmc_gordon2003_dust_Alambda_per_AV(wave_ang):
    """
    Loads and interpolates the Gordon+03 extinction law for the LMC.

    Args:
        wave_ang (array-like): Wavelength in Angstroms.

    Returns:
        np.ndarray: The interpolated, normalized extinction curve A(lambda)/A(V).
    """
    return _load_and_interpolate_dust_law(wave_ang, "lmc_gordon2003.txt")

def smc_gordon2003_dust_Alambda_per_AV(wave_ang):
    """
    Loads and interpolates the Gordon+03 extinction law for the SMC.

    Args:
        wave_ang (array-like): Wavelength in Angstroms.

    Returns:
        np.ndarray: The interpolated, normalized extinction curve A(lambda)/A(V).
    """
    return _load_and_interpolate_dust_law(wave_ang, "smc_gordon2003.txt")

def relation_AVslope(model_name="salim18"):
    """
    Returns a dictionary mapping AV to dust_index for predefined empirical relations.
    
    Args:
        model_name (str): 'salim18', 'nagaraj22', or 'battisti19'.
        
    Returns:
        dict: {'AV': np.array, 'dust_index': np.array}
    """
    try:
        # Load the data from the packaged data directory
        data_path = str(importlib.resources.files('galsyn.data').joinpath(f"{model_name}_AV_dust_index.txt"))
        data = np.loadtxt(data_path)
        return {"AV": data[:, 0], "dust_index": data[:, 1]}
    except Exception as e:
        print(f"Error loading relation {model_name}: {e}")
        return None

def scale_dust_redshift_Vogelsberger20():
    data = np.loadtxt(str(importlib.resources.files('galsyn.data').joinpath("Vogelsberger20_scale_dust.txt")))
    return {"z": data[:,0], "tau_dust": data[:,1]}


# ---------------------------------------------------------------------------------------------------------------------
# Galaxy-level helpers of the physical law below: stellar centre, half-mass radius and dust-column proxy.
# logSigma_dust is the galaxy-level dust column proxy: log10[ 0.3 sum(Z_g m_g) / (pi (2 R_half,star)^2) ] [Msun/pc^2] over cold gas (SFR>0 or T<8000 K)
# within 2 R_half,star of the stellar mass centre.
# ---------------------------------------------------------------------------------------------------------------------
def _shrinking_sphere_centre(x, m):
    c = np.average(x, axis=0, weights=m)
    for R in (100.0, 50.0, 25.0, 12.0, 6.0, 3.0, 3.0, 3.0):
        s = np.linalg.norm(x - c, axis=1) < R
        if s.sum() < 50: break
        c = np.average(x[s], axis=0, weights=m[s])
    return c


def _half_mass_radius(r, m):
    o = np.argsort(r); cum = np.cumsum(m[o])
    return float(r[o][np.searchsorted(cum, cum[-1] / 2)])


def galaxy_log_sigma_dust(star_coords, star_mass, gas_coords, gas_mass, gas_zmet, gas_sfr_inst, gas_log_temp):
    """Galaxy-level dust-column proxy log10 Sigma_dust [Msun/pc^2] (beta_S term of the physical law; physical kpc, Msun; see above).
    Returns nan if undefined (no cold gas inside the aperture)."""
    ok_s, ok_g = star_mass > 0, gas_mass > 0
    xs, ms = star_coords[ok_s], star_mass[ok_s].astype(float)
    mg, zg, sfr, lt, xg = gas_mass[ok_g].astype(float), gas_zmet[ok_g], gas_sfr_inst[ok_g], gas_log_temp[ok_g], gas_coords[ok_g]
    cold = (sfr > 0) | (lt < np.log10(8000.0))
    if len(ms) < 20 or not cold.any(): return np.nan
    c = _shrinking_sphere_centre(xs, ms); rh = _half_mass_radius(np.linalg.norm(xs - c, axis=1), ms); ap = 2.0 * rh
    inc = np.linalg.norm(xg[cold] - c, axis=1) < ap
    mz = 0.3 * (zg[cold][inc] * mg[cold][inc]).sum()
    return float(np.log10(mz / (np.pi * (ap * 1e3) ** 2))) if mz > 0 else np.nan


# ---------------------------------------------------------------------------------------------------------------------
# Physical per-star diffuse-dust law (continuum; calibrated against SKIRT radiative transfer on TNG50)
# dust_method = 'los_physical'.  Posterior median of the calibration (4-parameter version; 166 calibration entries).
#   tau_V(star) = tau_g * (Z_g/Zsun) * N_H / 2.1e21,  log10 tau_g = lt + beta_z (log10(1+z) - MEAN_Z) + beta_S (logSigma_dust + 0.5 - MEAN_S)   [beta_S = 0]
#   (lt = posterior median - 0.0006 dex: the calibration normalised kappa at V on the 64 export bins, GalSyn exactly at 5500 A)
#   A_lambda(star) = Gamma(tau_V * kappa_lambda)       (the same star-dust geometry acts at every wavelength, as in radiative transfer)
#   Gamma(x) = (1-w) A_mixedslab(x') + w * 1.0857 x',   x' = tau_ref (x/tau_ref)^p
#   kappa_lambda = [k_abs + (1-eps) k_sca](lambda) / [same at 5500 A]  of a grain model (default: the Zubko+04 BARE-GR-S mix of the SKIRT runs;
#                  eps = 1: absorption cross section only; the calibration prefers eps ~ 0.985, fixed to 1 in the 4-parameter law)
# The curve shape, the 2175 A bump and their change with A_V follow from the saturation of Gamma; the grain model is swappable
# (params['grain'] = file name in galsyn/data, a path, or a dict {'wave_um', 'k_abs', 'k_sca'}), the geometry (p, w) and lt come from the calibration.
# Tied to the working-pixel size of the calibration (0.25 kpc).
# ---------------------------------------------------------------------------------------------------------------------
PHYSICAL_CONTINUUM_V1 = dict(
    lt=-0.28011, beta_z=0.08952, beta_S=0.0, MEAN_Z=0.4071915726466975, MEAN_S=0.12070323279314432,
    p=1.30394, w=0.22271, tau_ref=0.3, eps=1.0, grain='grain_zubko04_bare_gr_s.txt',
    working_pixel_kpc=0.25, fixed_dust_mass=False, kV_ref=1.553669e+04)
# Version 2: the same law plus a viewing-angle term in the normalisation,
#   log10 tau_g += beta_i * S(albedo) * (cos i - MEAN_COSI),  i = angle between the line of sight and the stellar disk normal (galaxy_disk_normal),
# posterior median of the calibration (166 MW entries; lt again shifted by -0.0006 dex for the exact V normalisation); S = albedo scaling of beta_i for
# other grains relative to the calibration grains (albedo_ref = albedo at V of the Zubko table), chosen from SMC and LMC SKIRT runs:
# 'ratio' (w/w_ref) gives the best A_V accuracy at fixed dust mass (within 10%: SMC 86%, LMC 93%); free fits want 1.7-2.2 x (between 'ratio' and 'odds').
# This is the default parameter set of dust_method='los_physical'; physical_dust_params={'inclination_term': False} gives version 1.
PHYSICAL_CONTINUUM_V2 = dict(PHYSICAL_CONTINUUM_V1, lt=-0.25517, beta_z=0.10152, p=1.31730, w=0.16605,
                             inclination_term=True, beta_i=-0.12665, MEAN_COSI=0.56228, beta_i_albedo_scaling='ratio', albedo_ref=0.52758)   # shrinking-sphere disk normal
# kV_ref: k_abs at 5500 A [cm^2 per g of dust] of the calibration grains. fixed_dust_mass=True shifts lt by log10(kappa_V(grain) / kV_ref) with
# kappa_V = k_abs + (1-eps) k_sca of the chosen grain table, i.e. the same dust mass (0.3 x metals, as in SKIRT) with other grains; validated
# against SKIRT with the WD01 SMC mix (free lt within 0.014-0.034 dex of this shift). Needs per-dust-mass coefficients in the table.

# ready-made grain tables (galsyn/data; SKIRT 9 OpticalMaterialPropertiesProbe, 0.01-1000 micron); usable as physical_dust_params={'grain': name}
GRAIN_TABLES = dict(zubko04='grain_zubko04_bare_gr_s.txt', wd01_mw='grain_wd01_mw.txt', wd01_lmc='grain_wd01_lmc.txt',
                    wd01_smc='grain_wd01_smc.txt', themis='grain_themis_jones17.txt', draineli07='grain_draineli07.txt')


def load_grain_table(grain=None):
    """Grain optical properties -> (wave_um, k_abs, k_sca) arrays. grain: file name in galsyn/data, a path to a text file with columns
    wavelength [micron], k_ext, k_abs, k_sca (any per-mass or per-H units; only ratios matter), or a dict with keys 'wave_um', 'k_abs', 'k_sca'."""
    grain = PHYSICAL_CONTINUUM_V1['grain'] if grain is None else grain
    if isinstance(grain, str) and grain in GRAIN_TABLES: grain = GRAIN_TABLES[grain]
    if isinstance(grain, dict):
        return (np.asarray(grain['wave_um'], dtype=float), np.asarray(grain['k_abs'], dtype=float), np.asarray(grain['k_sca'], dtype=float))
    path = grain if os.path.exists(str(grain)) else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', str(grain))
    d = np.loadtxt(path)
    return d[:, 0], d[:, 2], d[:, 3]


def physical_kappa(wave_ang, params=PHYSICAL_CONTINUUM_V1, grain=None):
    """kappa(lambda) = [k_abs + (1-eps) k_sca] / (same at 5500 A) on wave_ang [A]. Interpolated in log-log; beyond the table the
    curve is continued as a power law fitted to the last decade (long wavelengths) or held at its edge value (short wavelengths)."""
    wu, ka, ks = load_grain_table(params.get('grain') if grain is None else grain)
    k = ka + (1.0 - float(params.get('eps', 1.0))) * ks
    lw, lk = np.log(wu), np.log(k)
    x = np.log(np.asarray(wave_ang, dtype=float) / 1e4)
    out = np.interp(x, lw, lk)
    hi = x > lw[-1]
    if np.any(hi):
        sel = lw > lw[-1] - np.log(10.0)
        slope = np.polyfit(lw[sel], lk[sel], 1)[0]
        out[hi] = lk[-1] + slope * (x[hi] - lw[-1])
    kv = np.exp(np.interp(np.log(0.55), lw, lk))
    return np.exp(out) / kv


def physical_gamma(x, params=PHYSICAL_CONTINUUM_V1):
    """Attenuation [mag] of a star behind/inside dust of optical depth x (any shape): Gamma(x) = (1-w) mixed slab(x') + w 1.0857 x',
    x' = tau_ref (x/tau_ref)^p, with x' limited to [tau_ref 1e-30, tau_ref 1e3] as in the calibration (A > ~75 mag saturates).
    Gamma(tau_V) is the per-star A_V; Gamma(tau_V kappa_lambda) is A_lambda."""
    x = np.maximum(np.asarray(x, dtype=float), 1e-30)
    tp = params['tau_ref'] * 10.0 ** np.clip(params['p'] * np.log10(x / params['tau_ref']), -30.0, 3.0)
    return (1.0 - params['w']) * (-2.5 * np.log10(-np.expm1(-tp) / tp)) + params['w'] * (2.5 / np.log(10.0)) * tp


def physical_Alambda(tau_V, kappa, params=PHYSICAL_CONTINUUM_V1):
    """Per-star A_lambda [mag] for V-band optical depth tau_V (scalar -> (n_wave,), array -> (n, n_wave)) and kappa from physical_kappa."""
    t = np.asarray(tau_V, dtype=float)
    return physical_gamma(t[..., None] * kappa if t.ndim else t * kappa, params)


def galaxy_disk_normal(star_coords, star_vels, star_mass, centre='shrinking_sphere'):
    """Unit vector of the stellar angular momentum (disk normal) and the rotational order |sum j| / sum |j|: stars within
    max(2 R_half, 2 kpc) of the galaxy centre (R_half = 3-D stellar half-mass radius about the same centre, as the catalogue's Rhalf_star);
    positions relative to the centre and velocities relative to the mass-weighted mean velocity of the selected stars. Coordinates in kpc.
    centre: 'shrinking_sphere' (default; robust against satellites in the cutout) or 'mass_weighted' (the
    original V2 calibration: aperture and positions about the mass-weighted centre of all stars, R_half about the shrinking-sphere centre).
    Returns (nan vector, nan) if fewer than 100 stars. The orientation is ill-defined for galaxies without ordered rotation (order < ~0.3)."""
    m = np.asarray(star_mass, dtype=float); c = np.asarray(star_coords, dtype=float); v = np.asarray(star_vels, dtype=float)
    ok = np.isfinite(m) & (m > 0) & np.isfinite(c).all(1) & np.isfinite(v).all(1); c, v, m = c[ok], v[ok], m[ok]
    if m.size < 100: return np.full(3, np.nan), np.nan
    c_ss = _shrinking_sphere_centre(c, m); rh = _half_mass_radius(np.linalg.norm(c - c_ss, axis=1), m)
    if centre == 'shrinking_sphere':
        sel = np.linalg.norm(c - c_ss, axis=1) < max(2.0 * rh, 2.0); c, v, m = c[sel], v[sel], m[sel]
        if m.size < 100: return np.full(3, np.nan), np.nan
        c = c - c_ss
    elif centre == 'mass_weighted':
        r = np.linalg.norm(c - np.average(c, axis=0, weights=m), axis=1); sel = r < max(2.0 * rh, 2.0); c, v, m = c[sel], v[sel], m[sel]
        if m.size < 100: return np.full(3, np.nan), np.nan
        c = c - np.average(c, axis=0, weights=m)
    else: raise ValueError("centre must be 'shrinking_sphere' or 'mass_weighted'")
    v = v - np.average(v, axis=0, weights=m); jj = np.cross(c, v); J = np.sum(m[:, None] * jj, axis=0)
    return J / np.linalg.norm(J), float(np.linalg.norm(J) / np.sum(m * np.linalg.norm(jj, axis=1)))


def view_cos_incl(n_disk, polar_angle_deg, azimuth_angle_deg):
    """|cos i| between GalSyn's line of sight n = (sin p cos a, sin p sin a, cos p) and the disk normal (0 = edge-on, 1 = face-on)."""
    p, a = np.radians(polar_angle_deg), np.radians(azimuth_angle_deg)
    n = np.array([np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), np.cos(p)])
    return float(abs(n @ np.asarray(n_disk, dtype=float)))


def grain_albedo_V(params=PHYSICAL_CONTINUUM_V1):
    """Albedo at 5500 A of the grain table in params (k_sca / (k_abs + k_sca))."""
    wu, ka, ks = load_grain_table(params.get('grain'))
    i = lambda a: np.exp(np.interp(np.log(0.55), np.log(wu), np.log(a)))
    return float(i(ks) / (i(ka) + i(ks)))


def physical_beta_i(params):
    """Strength of the viewing-angle term for the grains in params: beta_i x albedo scaling relative to the calibration grains
    ('odds': [w/(1-w)] / [w_ref/(1-w_ref)], 'ratio': w / w_ref, 'none': 1); 0 if the term is off."""
    if not params.get('inclination_term', False): return 0.0
    sc = params.get('beta_i_albedo_scaling', 'none'); om, om0 = grain_albedo_V(params), params['albedo_ref']
    f = {'odds': (om / (1 - om)) / (om0 / (1 - om0)), 'ratio': om / om0, 'none': 1.0}[sc]
    return float(params['beta_i'] * f)


def physical_lt_shift(params=PHYSICAL_CONTINUUM_V1):
    """log10 normalisation shift for params['fixed_dust_mass'] = True: log10(kappa_V of the chosen grains / kV_ref of the calibration grains),
    kappa_V = k_abs + (1-eps) k_sca at 5500 A (per dust mass). 0 when fixed_dust_mass is False."""
    if not params.get('fixed_dust_mass', False): return 0.0
    wu, ka, ks = load_grain_table(params.get('grain'))
    kv = np.exp(np.interp(np.log(0.55), np.log(wu), np.log(ka + (1.0 - float(params.get('eps', 1.0))) * ks)))
    return float(np.log10(kv / params.get('kV_ref', PHYSICAL_CONTINUUM_V1['kV_ref'])))


def physical_tau_g(z, log_sigma_dust=np.nan, params=PHYSICAL_CONTINUUM_V1, cos_incl=np.nan):
    """Normalisation tau_g of the per-star optical depth (beta_S = 0: no Sigma_dust needed); includes the grain shift of physical_lt_shift
    when params['fixed_dust_mass'] is True and the viewing-angle term beta_i (cos i - MEAN_COSI) when params['inclination_term'] is True
    (cos_incl = |cos| of the angle between line of sight and disk normal; nan -> term skipped)."""
    lt = params['lt'] + params['beta_z'] * (np.log10(1.0 + z) - params['MEAN_Z']) + physical_lt_shift(params)
    if params.get('inclination_term', False) and np.isfinite(cos_incl): lt = lt + physical_beta_i(params) * (cos_incl - params['MEAN_COSI'])
    if params.get('beta_S', 0.0) != 0.0: lt = lt + params['beta_S'] * (log_sigma_dust + 0.5 - params['MEAN_S'])
    return 10.0 ** lt


# ---------------------------------------------------------------------------------------------------------------------
# Birth clouds as a covering screen (calibration).
# SKIRT/GalaxyGenius model each star particle younger than 10 Myr as a MAPPINGS-III region (Groves+08) whose spectrum is
# L = (1-f) L_HII + f L_PDR exactly (f = PDR covering factor). Calibrated against SKIRT, a constant effective covering
# fraction f for ALL stars younger than t_esc reproduces SKIRT's birth-cloud attenuation (15 galaxies / 37 views: f = 0.258,
# 68% 0.251-0.266; no dependence on Z_young, Sigma_SFR or z; galaxy scatter f = 0.21-0.31; unweighted per-view median 0.275;
# integrated BC-increment rms ~0.01 mag for f = 0.26-0.29):
#     A_BC(lambda) = -2.5 log10[1 - f + f T(lambda; Z_star)]
# with T = L_PDR/L_HII of a fully covered region (log C = 5, log P/k = 5; line points masked) tabulated for the 5 MAPPINGS
# metallicities in data/mappings3_bc_transmission.npz and interpolated in log Z (clamped to 0.00061-0.0244, as SKIRT does).
# It is independent of the diffuse A_V and applied to stellar continuum and nebular emission alike.
# ---------------------------------------------------------------------------------------------------------------------
BC_COVERING_DEFAULT_FCOV = 0.26          # posterior median of the calibration (alternative: 0.275 = unweighted per-view median)
_BC_TABLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'mappings3_bc_transmission.npz')


def bc_transmission_table(wave_ang):
    """T(lambda; Z) of a fully covered MAPPINGS-III region on the wavelength grid `wave_ang` [A] -> (Z_grid (5,), T (5, n_wave)).
    Outside 500 A - 3 micron the edge values are used."""
    d = np.load(_BC_TABLE_FILE)
    lw = np.log(np.asarray(wave_ang, dtype=float))
    T = np.array([np.interp(lw, np.log(d['lam_A']), t) for t in d['T']])
    return d['Z'].astype(float), np.clip(T, 0.0, 1.0)


def bc_covering_Alambda(T_table, Z_grid, zmet, fcov=BC_COVERING_DEFAULT_FCOV):
    """Birth-cloud attenuation A(lambda) [mag] of a star with absolute metallicity `zmet` (scalar -> (n_wave,); array -> (n, n_wave)).
    T_table, Z_grid from `bc_transmission_table`; fcov = covering fraction (0..1)."""
    z = np.atleast_1d(np.asarray(zmet, dtype=float))
    g = np.log10(Z_grid); lz = np.log10(np.clip(z, Z_grid[0], Z_grid[-1]))
    i = np.clip(np.searchsorted(g, lz) - 1, 0, g.size - 2); t = ((lz - g[i]) / (g[i + 1] - g[i]))[:, None]
    T = (1.0 - t) * T_table[i] + t * T_table[i + 1]
    A = -2.5 * np.log10(1.0 - fcov + fcov * T)
    return A[0] if np.ndim(zmet) == 0 else A


# ---------------------------------------------------------------------------------------------------------------------
# Built-in relation for dust_method='sfr_AV' (tables derived from the 166 calibration + 56 hold-out views): the pixel relation between the instantaneous SFR
# surface density and the effective diffuse-ISM A_V that emerges from los_physical V2, so that sfr_AV without a user table reproduces
# los_physical on average (birth clouds stay a separate component, e.g. bc_method='covering').
#   log_AV[pix, z, log Sigma_SFR]: flux-weighted A_V = -2.5 log10(sum L_V,att / sum L_V,int) of all pixels in a cell (0.25 dex in Sigma_SFR,
#     Gaussian kernel sigma = 0.05 in log(1+z) around z = 0..5), for working pixels of 0.25, 0.5, 1, 2 kpc; extended beyond the data with the
#     shape of the closed form below. Held-out (2-fold by galaxy) galaxy-integrated A_V: median ratio 0.96-1.02, 66-88% within 20%, rms
#     0.09-0.14 mag at 0.25-0.5 kpc; biased low by ~11-15% at 1-2 kpc.
#   curve_k[pix, log_AV, wave]: A_lambda / A_V of the flux-summed (Sigma_SFR, z) cells against their A_V, i.e. the attenuation curve that preserves
#     each cell's light at every wavelength when all its pixels get the cell's A_V (0.25 and 1 kpc). With the table A_V it gives the right bump
#     and UV slope (galaxy curve rms 0.10 mag vs 0.14 for the modified Calzetti default).
# Closed form (approximation of the table, rms 0.18 dex over the cells): A_V = A_sat / [1 + (Sigma_0(z) / Sigma_SFR)^b],
#   Sigma_0(z) = Sigma_0 [(1+z)/3]^gamma (pix / 0.25 kpc)^delta.
# ---------------------------------------------------------------------------------------------------------------------
SFR_AV_TABLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'sfr_av_los_physical.npz')
SFR_AV_CLOSED_FORM = dict(log_Asat=0.31980, log_Sigma0=-0.72934, b=1.09781, gamma=1.02385, delta=-0.00301)


def sfr_av_closed_form(sfr_density, z, pix_kpc=0.25, params=SFR_AV_CLOSED_FORM):
    """A_V [mag] of the closed-form approximation of the built-in sfr_AV relation (sfr_density in Msun/yr/kpc^2, instantaneous SFR)."""
    q = params; ls = q['log_Sigma0'] + q['gamma'] * np.log10((1.0 + z) / 3.0) + q['delta'] * np.log10(pix_kpc / 0.25)
    x = np.log10(np.maximum(np.asarray(sfr_density, dtype=float), 1e-30))
    return 10.0 ** (q['log_Asat'] - np.log10(1.0 + 10.0 ** (q['b'] * (ls - x))))


def sfr_av_builtin_relation(z, pix_kpc):
    """Built-in av_sfrden_relation for redshift z and working pixel pix_kpc: dict {'log_SFR_density', 'log_AV', 'curve': 'physical',
    'pix_kpc', 'clamp': True, 'source': 'los_physical'}, interpolated linearly in log(1+z) and log(pixel size); clamped outside z = 0-5 and
    0.25-2 kpc (a warning is printed)."""
    d = np.load(SFR_AV_TABLE_FILE)
    zn, pn, T = d['z'], d['pix_kpc'], d['log_AV']
    if not (zn[0] <= z <= zn[-1]): print('Warning: built-in sfr_AV relation covers z = %g-%g; using z = %g.' % (zn[0], zn[-1], np.clip(z, zn[0], zn[-1])))
    if not (pn[0] - 1e-9 <= pix_kpc <= pn[-1] + 1e-9): print('Warning: built-in sfr_AV relation covers working pixels of %g-%g kpc; using %g kpc.' % (pn[0], pn[-1], np.clip(pix_kpc, pn[0], pn[-1])))
    def lin(grid, v):
        g = np.log10(grid); x = np.clip(np.log10(v), g[0], g[-1]); i = int(np.clip(np.searchsorted(g, x) - 1, 0, g.size - 2)); return i, (x - g[i]) / (g[i + 1] - g[i])
    iz, tz = lin(1.0 + zn, 1.0 + z); ip, tp = lin(pn, pix_kpc)
    rows = [(1 - tp) * T[ip, j] + tp * T[ip + 1, j] for j in (iz, iz + 1)]
    return {'log_SFR_density': d['log_SFR_density'].copy(), 'log_AV': (1 - tz) * rows[0] + tz * rows[1], 'curve': 'physical',
            'pix_kpc': float(pix_kpc), 'clamp': True, 'source': 'los_physical'}


def sfr_av_curve_table(wave_ang, pix_kpc=0.25):
    """Effective los_physical curve for sfr_AV on wave_ang [A] -> (log_AV grid (n,), k (n, n_wave) = A_lambda / A_V), interpolated in log pixel
    size between the 0.25 and 1 kpc tables (clamped) and in log wavelength between the band centres (1030-29200 A). Outside that range the
    curve is continued with the shape of the los_physical per-star curve Gamma(tau kappa) at the same A_V (matched at the edge bins)."""
    d = np.load(SFR_AV_TABLE_FILE)
    pg, K = d['curve_pix_kpc'], d['curve_k']; t = float(np.clip((np.log10(pix_kpc) - np.log10(pg[0])) / (np.log10(pg[1]) - np.log10(pg[0])), 0.0, 1.0))
    k = (1 - t) * K[0] + t * K[1]; lav = d['curve_log_AV']; wc = d['curve_wave_A']
    w = np.asarray(wave_ang, dtype=float); lw = np.log(w)
    out = np.array([np.interp(lw, np.log(wc), r) for r in k])
    lo, hi = w < wc[0], w > wc[-1]
    if lo.any() or hi.any():
        ph = PHYSICAL_CONTINUUM_V2; kap = physical_kappa(np.concatenate([w, wc[[0, -1]]]), ph)
        av = 10.0 ** lav
        tau = np.array([_physical_tau_for_AV(a, ph) for a in av])
        star = physical_gamma(tau[:, None] * kap[None, :], ph) / av[:, None]          # per-star A_lambda / A_V on [w, edges]
        s_w, s_lo, s_hi = star[:, :w.size], star[:, -2], star[:, -1]
        if lo.any(): out[:, lo] = k[:, [0]] * s_w[:, lo] / s_lo[:, None]
        if hi.any(): out[:, hi] = k[:, [-1]] * s_w[:, hi] / s_hi[:, None]
    return lav, out


def _physical_tau_for_AV(av, params):
    """tau_V with Gamma(tau_V) = av (bisection in log tau)."""
    lo, hi = -12.0, 4.0
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if float(physical_gamma(10.0 ** m, params)) < av: lo = m
        else: hi = m
    return 10.0 ** (0.5 * (lo + hi))
