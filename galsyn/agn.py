"""
AGN emission module: black hole accretion -> AGN luminosity.

This part is simulation-agnostic. It works on the standardized 'bh' group written by
`create_hdf5_file` (mass [Msun], mdot and mdot_edd [Msun/yr], coords [kpc], ...),
with the simulation's radiative efficiency stored as the group attribute
'radiative_efficiency'.

Accretion regimes (Churazov et al. 2005; Hirschmann et al. 2014; Habouzit et al. 2019, 2022):
    lambda >= lambda_crit : radiatively efficient thin disk,  L_bol = eps_r * Mdot * c^2
    lambda <  lambda_crit : radiatively inefficient (ADAF),    L_bol = eps_r * Mdot * c^2 * (lambda / lambda_crit)
The ADAF branch gives L_bol = (lambda^2 / lambda_crit) * L_Edd and is continuous at lambda_crit.

Accretion-disk SED (rest-frame UV to NIR): empirical quasar template from qsogen
(Temple, Hewett & Banerji 2021), pre-computed on a grid of lambda*L_lambda(3000 A) with hot dust,
host galaxy, reddening and Lyman forest switched off (data/agn_disk_qsogen_thb21.hdf5). L3000 follows
from L_bol through the Netzer (2019) bolometric correction (k_3000 >= 3.96). Ionizing emission (< 912 A) is not modeled.
An optional thin-disk (Shakura & Sunyaev 1973) correction makes the continuum shape depend on M_BH
and Mdot through the disk temperature.

Dusty torus: clumpy torus with a Gaussian cloud distribution (Nenkova et al. 2008), N_LOS(beta) = N0 exp(-beta^2/sigma^2)
(beta = latitude above the torus equator), with sigma set by the covering factor C_T (fraction of sight lines with N_LOS >= 1).
Obscuration of the disk on each sight line: P_esc(lambda) = exp(-N_LOS [1 - exp(-tau_cl(lambda))]) (Natta & Panagia 1984),
always applied when include_agn is on. IR emission: FSPS Nenkova+08 template (Y=10, N0=10, q=2), normalized to
L_torus from torus_ir_luminosity: by default ('empirical') set by the observed nuL_nu(6 um)-L_bol relation (Stern 2015 + Duras+20), capped at
f_abs L_bol (the solid-angle-averaged absorbed fraction; 'covering' = f_abs L_bol), only added when `torus_emission` is True
(i.e. with dust emission on). Covering factor: Eddington-ratio dependent step ('ricci17', default: 0.85 below and 0.25
above log L_bol/L_Edd = -1.25, calibrated), the original Ricci+17 step ('ricci17_orig'), or constant
(e.g. 0.5). No torus for L_bol < 1e42 erg/s (torus_lbol_min).

Host clearing (agn_params['host_clearing'], default {'log_edd': -2.0, 'av_max': 0.1}; None = off): above log L_bol/L_Edd = log_edd the host
column toward the BH is lowered until its A_V is at most av_max (AGN feedback clears the nuclear gas). Scattered light (agn_params['f_scatt'],
default 0.01; 0 = off): for type-2 BHs (torus N_LOS >= 1 or host A_V > AGN_TYPE2_AV) a grey copy f_scatt L_disk of the intrinsic disk escapes
the torus and is attenuated by the host dust at min(A_V, av_max) only; it does not change the type-2 classification. Both calibrated with the
torus covering factor. Uncalibrated behaviour: torus_cover=0.5, host_clearing=None, f_scatt=0.
"""

import os
import numpy as np

# Physical constants (cgs)
C_CGS = 2.99792458e+10
MSUN_G = 1.98892e+33
YR_S = 3.15576e+7
# Eddington luminosity per solar mass, 4 pi G m_p c / sigma_T  [erg/s/Msun]
L_EDD_PER_MSUN = 1.2572e+38
# Rest-mass energy rate of an accretion rate of 1 Msun/yr  [erg/s]
MSUN_PER_YR_C2 = MSUN_G * C_CGS**2 / YR_S

# Defaults
LAMBDA_CRIT = 0.1          # thin disk / ADAF transition in Eddington ratio
LBOL_MIN = 1e+40           # BHs fainter than this [erg/s] are switched off (seeds, quiescent BHs)
DISK_CUTOFF_LAMBDA = None  # optional: suppress the accretion-disk (UV-NIR) emission below this Eddington ratio

def eddington_luminosity(m_bh):
    """Eddington luminosity [erg/s] for black hole mass `m_bh` [Msun]."""
    return L_EDD_PER_MSUN * np.asarray(m_bh, dtype=float)

def eddington_accretion_rate(m_bh, eps_r):
    """Eddington accretion rate [Msun/yr], defined as L_Edd / (eps_r c^2)."""
    return eddington_luminosity(m_bh) / (eps_r * MSUN_PER_YR_C2)

def eddington_ratio(mdot, m_bh=None, mdot_edd=None, eps_r=0.2):
    """
    Eddington ratio lambda = Mdot / Mdot_Edd.

    Uses the simulation's own `mdot_edd` when given (keeps lambda consistent with the
    sub-grid feedback-mode switch); otherwise it is computed from `m_bh` and `eps_r`.
    """
    mdot = np.asarray(mdot, dtype=float)
    if mdot_edd is None:
        if m_bh is None:
            raise ValueError("Either mdot_edd or m_bh must be given.")
        mdot_edd = eddington_accretion_rate(m_bh, eps_r)
    mdot_edd = np.asarray(mdot_edd, dtype=float)
    lam = np.zeros_like(mdot)
    ok = mdot_edd > 0
    lam[ok] = mdot[ok] / mdot_edd[ok]
    return lam

def agn_bolometric_luminosity(mdot, lam, eps_r=0.2, lambda_crit=LAMBDA_CRIT, adaf=True):
    """
    Bolometric AGN luminosity [erg/s] from the accretion rate `mdot` [Msun/yr] and Eddington ratio `lam`.

    Args:
        mdot (array): Accretion rate onto the black hole [Msun/yr].
        lam (array): Eddington ratio.
        eps_r (float): Radiative efficiency of the thin disk.
        lambda_crit (float): Eddington ratio below which the flow is radiatively inefficient.
        adaf (bool): If False, the thin-disk efficiency is used at all Eddington ratios.

    Returns:
        tuple: (L_bol [erg/s], is_thin_disk [bool array])
    """
    mdot = np.asarray(mdot, dtype=float)
    lam = np.asarray(lam, dtype=float)
    lbol = eps_r * mdot * MSUN_PER_YR_C2
    thin = lam >= lambda_crit
    if adaf:
        lbol = np.where(thin, lbol, lbol * lam / lambda_crit)
    return lbol, thin

_LEGACY_BH_KEYS = {'bh_mass': 'mass', 'bh_mdot': 'mdot', 'bh_mdot_edd': 'mdot_edd', 'bh_hsml': 'hsml', 'ids': 'id'}

def load_bh_particles(sim_file):
    """
    Reads the standardized 'bh' group of a GalSyn simulation file.

    Returns:
        dict or None: Arrays of the group plus its attributes under 'attrs'.
                      None if the file has no black holes.
    """
    import h5py
    with h5py.File(sim_file, 'r') as f:
        if 'bh' not in f:
            return None
        bh = {key: f['bh'][key][:] for key in f['bh']}
        bh['attrs'] = dict(f['bh'].attrs)
        # 'bh' groups appended with GalSyn 0.1.9 (append_tng_particles) used other names and Msun/Gyr rates
        for old_key, key in _LEGACY_BH_KEYS.items():
            if old_key in bh and key not in bh:
                val = bh.pop(old_key)
                if f['bh'][old_key].attrs.get('units', '') == 'Msun/Gyr':
                    val = val / 1.0e+9
                bh[key] = val
    return bh

def compute_agn_properties(bh, eps_r=None, lambda_crit=LAMBDA_CRIT, adaf=True, lbol_min=LBOL_MIN,
                           disk_cutoff_lambda=DISK_CUTOFF_LAMBDA):
    """
    Computes the AGN luminosity properties of every black hole particle.

    Args:
        bh (dict or str): Output of `load_bh_particles`, or a path to a GalSyn simulation file.
        eps_r (float, optional): Radiative efficiency. Default: the simulation's value stored
                                 in the 'bh' group attributes (0.2 for TNG), else 0.1.
        lambda_crit (float): Thin disk / ADAF transition Eddington ratio.
        adaf (bool): Apply the radiatively inefficient scaling below `lambda_crit`.
        lbol_min (float): BHs with L_bol below this [erg/s] are flagged inactive.
        disk_cutoff_lambda (float, optional): If set, the accretion-disk (UV-NIR) emission is
                                 flagged off below this Eddington ratio (the SED is otherwise only
                                 scaled down with L_bol).

    Returns:
        dict: Per-BH arrays 'mass', 'mdot', 'lambda_edd', 'L_edd', 'L_bol' [erg/s], 'thin_disk',
              'active', 'disk_on', 'coords', 'vel', plus the scalars 'eps_r' and 'lambda_crit'.
              None if there are no black holes.
    """
    if isinstance(bh, str) or hasattr(bh, '__fspath__'):
        bh = load_bh_particles(bh)
    if bh is None:
        return None

    if eps_r is None:
        eps_r = float(bh.get('attrs', {}).get('radiative_efficiency', 0.1))

    m_bh = np.asarray(bh['mass'], dtype=float)
    mdot = np.clip(np.asarray(bh['mdot'], dtype=float), 0.0, None)
    lam = eddington_ratio(mdot, m_bh=m_bh, mdot_edd=bh.get('mdot_edd'), eps_r=eps_r)
    lbol, thin = agn_bolometric_luminosity(mdot, lam, eps_r=eps_r, lambda_crit=lambda_crit, adaf=adaf)

    active = lbol >= lbol_min
    disk_on = active.copy()
    if disk_cutoff_lambda is not None:
        disk_on &= lam >= disk_cutoff_lambda

    return {
        'mass': m_bh, 'mdot': mdot, 'lambda_edd': lam,
        'L_edd': eddington_luminosity(m_bh), 'L_bol': lbol,
        'thin_disk': thin, 'active': active, 'disk_on': disk_on,
        'coords': bh.get('coords'), 'vel': bh.get('vel'),
        'eps_r': eps_r, 'lambda_crit': lambda_crit,
    }


# ---------------------------------------------------------------------------------------------
# Accretion-disk SED
# ---------------------------------------------------------------------------------------------

G_CGS = 6.674e-8
SIGMA_SB = 5.6704e-5
H_CGS = 6.62607e-27
K_B = 1.380649e-16
C_AA = 2.99792458e+18   # [Angstrom/s]

DISK_GRID_FILE = os.path.join(os.path.dirname(__file__), 'data', 'agn_disk_qsogen_thb21.hdf5')
LYMAN_LIMIT = 912.0     # no disk emission below this rest wavelength [Angstrom]

# Reference quasar of the empirical template, used by the optional thin-disk correction:
# luminous z~2 SDSS quasars (M_i ~ -27) typically have M_BH ~ 1e9 Msun and lambda ~ 0.2
# (observational convention eps_r = 0.1).
THIN_DISK_REF_MASS = 1e+9
THIN_DISK_REF_LAMBDA = 0.2
THIN_DISK_REF_EPS = 0.1

# Minimum bolometric correction at 3000 A: Netzer's k_3000 at L3000 = 1e46 erg/s. At higher luminosity the
# extrapolated relation would make the template emit more than L_bol between 912 A and 3 micron.
K3000_MIN = 25.0 * (1e+46 / 1e+42)**-0.2

def l3000_from_lbol(lbol, k3000_min=K3000_MIN):
    """
    lambda*L_lambda(3000 A) [erg/s] from L_bol [erg/s], inverting the Netzer (2019) bolometric
    correction k_3000 = 25 (L3000 / 1e42)^-0.2, i.e. L_bol = 25 * 1e42^0.2 * L3000^0.8,
    with k_3000 >= k3000_min (energy safeguard for the most luminous AGN).
    """
    lbol = np.asarray(lbol, dtype=float)
    return np.minimum((lbol / (25.0 * 1e+42**0.2))**1.25, lbol / k3000_min)

def lbol_from_l3000(l3000, k3000_min=K3000_MIN):
    """Inverse of `l3000_from_lbol`."""
    l3000 = np.asarray(l3000, dtype=float)
    return np.maximum(25.0 * 1e+42**0.2 * l3000**0.8, k3000_min * l3000)

_disk_grid = None

def load_disk_template_grid(grid_file=DISK_GRID_FILE):
    """Loads (once) the pre-computed qsogen template grid."""
    global _disk_grid
    if _disk_grid is None or _disk_grid['file'] != grid_file:
        import h5py
        with h5py.File(grid_file, 'r') as f:
            _disk_grid = {'file': grid_file, 'wave': f['wavelength'][:], 'log_l3000': f['log_l3000'][:],
                          'continuum': f['continuum'][:].astype(float), 'emlines': f['emlines'][:].astype(float),
                          'red_slope': float(f.attrs['L_lambda_red_slope'])}
    return _disk_grid

def _interp_grid(grid, key, log_l3000):
    """Linear interpolation of a template component in log L3000 (clipped to the grid range)."""
    logl = grid['log_l3000']
    x = np.clip(log_l3000, logl[0], logl[-1])
    k = np.clip(np.searchsorted(logl, x) - 1, 0, len(logl) - 2)
    w = (x - logl[k]) / (logl[k+1] - logl[k])
    return (1.0 - w) * grid[key][k] + w * grid[key][k+1]

_ss_shape = None

def _thin_disk_shape():
    """
    Universal Shakura-Sunyaev multi-colour disk shape. With T(r) = T0 * y^-3/4 (1 - y^-1/2)^1/4,
    y = r / r_in, the spectrum is L_lambda / L_disk = (k T0 / h c) * phi(u), u = lambda k T0 / (h c).
    Returns (log10 u grid, phi).
    """
    global _ss_shape
    if _ss_shape is None:
        y = np.logspace(1e-4, 5, 3000)
        tau = y**-0.75 * (1.0 - y**-0.5)**0.25
        logu = np.linspace(-3, 6, 1500)
        u = 10**logu
        # B_lambda in dimensionless form: u^-5 / (exp(1/(u tau)) - 1)
        arg = 1.0 / (u[:, None] * tau[None, :])
        integrand = np.where(arg < 700, u[:, None]**-5 / np.expm1(np.minimum(arg, 700)), 0.0) * y[None, :]
        lam_spec = np.trapezoid(integrand, y, axis=1)
        phi = lam_spec / np.trapezoid(lam_spec, u)
        _ss_shape = (logu, phi)
    return _ss_shape

def thin_disk_temperature(m_bh, mdot):
    """T0 = [3 G M Mdot / (8 pi sigma r_in^3)]^1/4 [K], r_in = 6 G M / c^2; m_bh [Msun], mdot [Msun/yr]."""
    m = np.asarray(m_bh, dtype=float) * MSUN_G
    md = np.asarray(mdot, dtype=float) * MSUN_G / YR_S
    r_in = 6.0 * G_CGS * m / C_CGS**2
    return (3.0 * G_CGS * m * md / (8.0 * np.pi * SIGMA_SB * r_in**3))**0.25

def thin_disk_correction(wave, m_bh, mdot):
    """
    Ratio of the thin-disk spectral shape of a BH (m_bh [Msun], mdot [Msun/yr]) to that of the template's
    reference quasar, at rest wavelengths `wave` [Angstrom]. A hotter disk (higher Mdot / M^2) is bluer.
    """
    logu, phi = _thin_disk_shape()
    mdot_ref = THIN_DISK_REF_LAMBDA * eddington_accretion_rate(THIN_DISK_REF_MASS, THIN_DISK_REF_EPS)
    t_ref = thin_disk_temperature(THIN_DISK_REF_MASS, mdot_ref)
    t0 = thin_disk_temperature(m_bh, mdot)
    def shape(t):
        lu = np.log10(np.asarray(wave, dtype=float) * K_B * t / (H_CGS * C_AA))
        return t * np.interp(lu, logu, phi, left=0.0, right=0.0)
    ref = shape(t_ref)
    out = np.zeros_like(ref)
    ok = ref > 0
    out[ok] = shape(t0)[ok] / ref[ok]
    return out

def agn_disk_sed(wave, lbol, m_bh=None, mdot=None, emission_lines=True, thin_disk_corr=False,
                 grid_file=DISK_GRID_FILE):
    """
    Rest-frame accretion-disk SED of one AGN, L_lambda [erg/s/Angstrom].

    Args:
        wave (array): Rest-frame wavelengths [Angstrom].
        lbol (float): AGN bolometric luminosity [erg/s].
        m_bh, mdot (float): BH mass [Msun] and accretion rate [Msun/yr]; only used with `thin_disk_corr`.
        emission_lines (bool): Include the template's emission lines (with the empirical deviations from the
                               power-law continuum). False gives the pure power-law continuum.
        thin_disk_corr (bool): Multiply the continuum by the thin-disk shape ratio (`thin_disk_correction`),
                               renormalized so the continuum luminosity on the template range is unchanged.
        grid_file (str): Pre-computed template grid.

    Notes:
        L3000 = l3000_from_lbol(lbol). Below 912 A the SED is zero; beyond the template's red end
        (3.02 micron) the continuum is extended with its own power law and no lines are added.
    """
    grid = load_disk_template_grid(grid_file)
    wave = np.asarray(wave, dtype=float)
    l3000 = float(l3000_from_lbol(lbol))
    if l3000 <= 0:
        return np.zeros_like(wave)
    log_l3000 = np.log10(l3000)
    gw = grid['wave']

    cont_g = _interp_grid(grid, 'continuum', log_l3000)
    if thin_disk_corr:
        if m_bh is None or mdot is None:
            raise ValueError("thin_disk_corr requires m_bh and mdot.")
        corr = thin_disk_correction(gw, m_bh, mdot)
        norm = np.trapezoid(cont_g * corr, gw)
        cont_g = cont_g * corr * (np.trapezoid(cont_g, gw) / norm if norm > 0 else 0.0)
        red_end = cont_g[-1]
    else:
        red_end = cont_g[-1]

    sed = np.interp(wave, gw, cont_g, left=0.0, right=0.0)
    red = wave > gw[-1]
    sed[red] = red_end * (wave[red] / gw[-1])**grid['red_slope']
    if emission_lines:
        # line component = empirical template minus power-law continuum (can be negative); clip the total
        sed = np.clip(sed + np.interp(wave, gw, _interp_grid(grid, 'emlines', log_l3000), left=0.0, right=0.0), 0.0, None)
    sed[wave < LYMAN_LIMIT] = 0.0
    return sed * l3000

def compute_agn_disk_seds(agn_props, wave, emission_lines=True, thin_disk_corr=False, grid_file=DISK_GRID_FILE):
    """
    Accretion-disk SEDs of all BHs from `compute_agn_properties` output.

    Returns:
        np.ndarray: (N_bh, N_wave) rest-frame L_lambda [erg/s/Angstrom]; rows of BHs with
                    `disk_on` False are zero.
    """
    wave = np.asarray(wave, dtype=float)
    seds = np.zeros((len(agn_props['L_bol']), len(wave)))
    for i in np.where(agn_props['disk_on'])[0]:
        seds[i] = agn_disk_sed(wave, agn_props['L_bol'][i], m_bh=agn_props['mass'][i], mdot=agn_props['mdot'][i],
                               emission_lines=emission_lines, thin_disk_corr=thin_disk_corr, grid_file=grid_file)
    return seds


# ---------------------------------------------------------------------------------------------
# Image synthesis: BHs as point sources (used by galsyn_run_fsps.generate_images, include_agn=True)
# ---------------------------------------------------------------------------------------------

L_SUN_ERG_S = 3.828e+33     # IAU nominal solar luminosity, as astropy's L_sun used in utils.cosmo_redshifting

# Wavelength grid on which each BH's disk SED is handed to the pixel workers [Angstrom, rest frame]
def agn_sed_wave_grid(grid_file=DISK_GRID_FILE):
    gw = load_disk_template_grid(grid_file)['wave']
    return np.concatenate([[100.0, LYMAN_LIMIT - 1e-3, LYMAN_LIMIT], gw[gw > LYMAN_LIMIT],
                           np.logspace(np.log10(gw[-1] * 1.001), 6.0, 300)])

# Keyword arguments accepted in `agn_params`
AGN_PROPERTY_KEYS = ('eps_r', 'lambda_crit', 'adaf', 'lbol_min', 'disk_cutoff_lambda')
AGN_SED_KEYS = ('emission_lines', 'thin_disk_corr')
AGN_ATTENUATION_MODES = ('slab', 'screen')    # agn_params['attenuation']: galaxy-dust A_V toward the BH (default 'slab')
AGN_TORUS_KEYS = ('torus_obscuration', 'torus_emission', 'torus_cover', 'torus_n0', 'torus_tau', 'torus_axis', 'torus_seed',
                  'torus_spin_radius', 'torus_lbol_min', 'torus_norm')
# Calibrated defaults (fitted with torus_cover='ricci17'):
HOST_CLEARING = {'log_edd': -2.0, 'av_max': 0.1}   # agn_params['host_clearing']: above log L_bol/L_Edd = log_edd, host A_V toward the BH <= av_max [mag]
F_SCATT = 0.01            # agn_params['f_scatt']: scattered fraction of the intrinsic disk in type-2 views (grey, outside the torus)
AGN_TYPE2_AV = 5.0        # host A_V [mag] above which a BH counts as type 2 (no broad lines) for the scattered light, as in the calibration

def projection_rotation_matrix(polar_angle_deg, azimuth_angle_deg):
    """Rotation to the camera frame, identical to utils.get_2d_density_projection_no_los_binning (rows: x', y', z' = towards observer)."""
    polar, azim = np.deg2rad(polar_angle_deg), np.deg2rad(azimuth_angle_deg)
    z_new = np.array([np.sin(polar) * np.cos(azim), np.sin(polar) * np.sin(azim), np.cos(polar)])
    z_new = z_new / np.linalg.norm(z_new)
    up = np.array([0.0, 0.0, 1.0])
    if np.allclose(np.abs(np.dot(z_new, up)), 1.0):
        up = np.array([0.0, 1.0, 0.0])
    x_new = np.cross(up, z_new)
    x_new = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(x_new) < 1e-9 else x_new / np.linalg.norm(x_new)
    y_new = np.cross(z_new, x_new)
    return np.array([x_new, y_new / np.linalg.norm(y_new), z_new])

def project_bh_particles(bh_coords, bh_vel, star_coords, gas_coords, grid_info, polar_angle_deg, azimuth_angle_deg):
    """
    Places BHs on the working grid made by utils.get_2d_density_projection_no_los_binning for the same stars and gas.

    Returns:
        tuple: (ix, iy, los_dist, v_los, in_fov). `los_dist` uses the same normalization as the stars and gas
               (0 = particle closest to the observer); `v_los` > 0 is receding.
    """
    rot = projection_rotation_matrix(polar_angle_deg, azimuth_angle_deg)
    rb = np.dot(np.atleast_2d(bh_coords), rot.T)
    depth_all = -np.dot(star_coords, rot.T)[:, 2]
    if gas_coords is not None and len(gas_coords) > 0:
        depth_all = np.concatenate((depth_all, -np.dot(gas_coords, rot.T)[:, 2]))
    los_dist = -rb[:, 2] - np.min(depth_all)
    pix = grid_info['effective_pixel_size_x']
    ix = np.floor((rb[:, 0] - grid_info['min_x_proj']) / pix).astype(int)
    iy = np.floor((rb[:, 1] - grid_info['min_y_proj']) / pix).astype(int)
    in_fov = (ix >= 0) & (ix < grid_info['num_pixels_x']) & (iy >= 0) & (iy < grid_info['num_pixels_y'])
    v_los = -np.dot(np.atleast_2d(bh_vel), rot.T)[:, 2] if bh_vel is not None else np.zeros(len(rb))
    return ix, iy, los_dist, v_los, in_fov

def build_agn_pixel_sources(sim_file, star_coords, gas_coords, grid_info, polar_angle_deg, azimuth_angle_deg, agn_params=None):
    """
    Computes the AGN properties and disk SEDs of the BHs in `sim_file` and assigns them to working-grid pixels.

    Returns:
        tuple: (sources, table). `sources` maps (iy, ix) -> list of (bh_index, los_dist [kpc], v_los [km/s],
               wave [A], L_lambda with torus [Lsun/A], intrinsic L_lambda [Lsun/A], attenuation mode) for active BHs
               inside the field of view; `table` is a dict of per-BH arrays
               (None if the file has no BHs).
    """
    agn_params = dict(agn_params or {})
    unknown = set(agn_params) - set(AGN_PROPERTY_KEYS) - set(AGN_SED_KEYS) - set(AGN_TORUS_KEYS) - {'attenuation', 'host_clearing', 'f_scatt', 'store_los_tau'}
    if unknown:
        raise ValueError(f"Unknown agn_params keys: {sorted(unknown)}")
    att_mode = agn_params.get('attenuation', 'slab')
    if att_mode not in AGN_ATTENUATION_MODES:
        raise ValueError(f"agn_params['attenuation'] must be one of {AGN_ATTENUATION_MODES}.")
    clearing = agn_params.get('host_clearing', HOST_CLEARING)
    if clearing is not None:
        if not (isinstance(clearing, dict) and set(clearing) == {'log_edd', 'av_max'} and float(clearing['av_max']) >= 0):
            raise ValueError("agn_params['host_clearing'] must be None or {'log_edd': float, 'av_max': float >= 0}.")
        clearing = {'log_edd': float(clearing['log_edd']), 'av_max': float(clearing['av_max'])}
    f_scatt = float(agn_params.get('f_scatt', F_SCATT) or 0.0)
    if not 0.0 <= f_scatt < 1.0:
        raise ValueError("agn_params['f_scatt'] must be a number with 0 <= f_scatt < 1.")
    bh = load_bh_particles(sim_file)
    if bh is None:
        print('AGN: the simulation file has no black holes; no AGN emission added.')
        return {}, None
    props = compute_agn_properties(bh, **{k: agn_params[k] for k in AGN_PROPERTY_KEYS if k in agn_params})
    ix, iy, los, vlos, in_fov = project_bh_particles(bh['coords'], bh.get('vel'), star_coords, gas_coords, grid_info,
                                                     polar_angle_deg, azimuth_angle_deg)
    wave = agn_sed_wave_grid()
    seds = compute_agn_disk_seds(props, wave, **{k: agn_params[k] for k in AGN_SED_KEYS if k in agn_params})
    seds_int = seds.copy()          # intrinsic disk: used for the dust-free outputs (no torus, no galaxy dust)
    tor = apply_torus(seds, wave, props, bh, polar_angle_deg, azimuth_angle_deg, sim_file=sim_file,
                      **{k[6:]: agn_params[k] for k in AGN_TORUS_KEYS if k in agn_params})
    seds = tor.pop('seds')
    with np.errstate(divide='ignore', invalid='ignore'):
        cleared = (np.log10(np.asarray(props['L_bol'], dtype=float) / np.asarray(props['L_edd'], dtype=float)) > clearing['log_edd']) \
            if clearing is not None else np.zeros(len(props['mass']), dtype=bool)
    t2_torus = np.asarray(tor['torus_type2'], dtype=bool) & bool(agn_params.get('torus_obscuration', True))
    av_sc_cap = clearing['av_max'] if clearing is not None else None
    sources = {}
    for i in np.where(props['disk_on'] & in_fov)[0]:
        opts = (att_mode, clearing['av_max'] if cleared[i] else None, f_scatt, av_sc_cap, bool(t2_torus[i]))
        sources.setdefault((int(iy[i]), int(ix[i])), []).append((int(i), float(los[i]), float(vlos[i]), wave, seds[i] / L_SUN_ERG_S,
                                                                 seds_int[i] / L_SUN_ERG_S, opts))
    n_out = int(np.sum(props['disk_on'] & ~in_fov))
    print(f"AGN: {len(props['mass'])} BHs, {int(np.sum(props['disk_on']))} emitting, {int(np.sum(props['disk_on'] & in_fov))} in the field of view"
          + (f" ({n_out} emitting BHs outside it are skipped)" if n_out else ''))
    table = {'id': bh.get('id', np.arange(len(props['mass']))), 'mass': props['mass'], 'mdot': props['mdot'],
             'lambda_edd': props['lambda_edd'], 'L_bol': props['L_bol'], 'L3000': np.where(props['disk_on'], l3000_from_lbol(props['L_bol']), 0.0),
             'thin_disk': props['thin_disk'], 'active': props['active'], 'disk_on': props['disk_on'], 'in_fov': in_fov,
             'ix_work': ix, 'iy_work': iy, 'los_dist': los, 'v_los': vlos,
             'A_V': np.full(len(props['mass']), np.nan), 'L_abs': np.zeros(len(props['mass'])), **tor, 'attenuation': att_mode,
             'tau_V_los': np.full(len(props['mass']), np.nan), 'host_clearing': clearing, 'host_cleared': cleared,
             'store_los_tau': bool(agn_params.get('store_los_tau', False)), 'f_scatt': f_scatt,
             'scatt_on': np.zeros(len(props['mass']), dtype=bool)}
    return sources, table

def collect_agn_pixel_results(results, dimy, dimx, n_filters, table):
    """Gathers the AGN outputs of the pixel workers into working-grid maps and fills A_V and L_abs in `table`."""
    flux, flux_dust = np.zeros((dimy, dimx, n_filters)), np.zeros((dimy, dimx, n_filters))
    l_abs = np.zeros((dimy, dimx))
    for ii, jj, pd in results:
        if 'map_flux_agn' in pd:
            flux[ii, jj], flux_dust[ii, jj], l_abs[ii, jj] = pd['map_flux_agn'], pd['map_flux_agn_dust'], pd['map_agn_L_abs']
            for info in pd['agn_info']:
                bh_index, d_av, la = info[:3]
                table['A_V'][bh_index], table['L_abs'][bh_index] = d_av, la
                if len(info) > 4 and 'tau_V_los' in table:
                    table['tau_V_los'][bh_index], table['scatt_on'][bh_index] = info[3], info[4]
    return flux, flux_dust, l_abs

def append_agn_hdus(hdul, filters, map_flux_agn, map_flux_agn_dust, map_agn_L_abs, table, flux_unit, rebin_factor):
    """Adds the AGN-only images, the absorbed AGN luminosity map and the per-BH table to the output FITS."""
    from astropy.io import fits
    hdul[0].header['AGN'] = (True, 'AGN accretion-disk emission included (galsyn.agn)')
    hdul[0].header['AGN_ATT'] = (str(table.get('attenuation', 'slab')) if table is not None else 'slab', 'galaxy-dust A_V toward the BHs: slab or screen')
    for tag, cube, what in (('AGN_NODUST_', map_flux_agn, 'AGN-only flux, intrinsic disk (no torus, no dust)'),
                            ('AGN_DUST_', map_flux_agn_dust, 'AGN-only flux (torus + galaxy dust)')):
        for i_band, f in enumerate(filters):
            h = fits.Header(); h['EXTNAME'] = tag + f.upper(); h['FILTER'] = f; h['COMMENT'] = f'{what} for filter: {f}'; h['BUNIT'] = flux_unit
            hdul.append(fits.ImageHDU(data=cube[:, :, i_band], header=h))
    h = fits.Header(); h['EXTNAME'] = 'AGN_L_ABS'; h['BUNIT'] = 'erg/s'
    h['COMMENT'] = 'AGN disk luminosity absorbed by dust along the line of sight (rest frame, over the SSP wavelength range)'
    hdul.append(fits.ImageHDU(data=map_agn_L_abs, header=h))
    if table is not None:
        x_fin = (table['ix_work'] + 0.5) / rebin_factor - 0.5
        y_fin = (table['iy_work'] + 0.5) / rebin_factor - 0.5
        cols = [fits.Column(name='BH_ID', format='K', array=np.asarray(table['id'], dtype=np.int64)),
                fits.Column(name='M_BH', format='D', unit='Msun', array=table['mass']),
                fits.Column(name='MDOT', format='D', unit='Msun/yr', array=table['mdot']),
                fits.Column(name='LAMBDA_EDD', format='D', array=table['lambda_edd']),
                fits.Column(name='L_BOL', format='D', unit='erg/s', array=table['L_bol']),
                fits.Column(name='L3000', format='D', unit='erg/s', array=table['L3000']),
                fits.Column(name='THIN_DISK', format='L', array=table['thin_disk']),
                fits.Column(name='ACTIVE', format='L', array=table['active']),
                fits.Column(name='DISK_ON', format='L', array=table['disk_on']),
                fits.Column(name='IN_FOV', format='L', array=table['in_fov']),
                fits.Column(name='X_PIX', format='D', unit='pixel', array=x_fin),
                fits.Column(name='Y_PIX', format='D', unit='pixel', array=y_fin),
                fits.Column(name='LOS_DIST', format='D', unit='kpc', array=table['los_dist']),
                fits.Column(name='V_LOS', format='D', unit='km/s', array=table['v_los']),
                fits.Column(name='A_V', format='D', unit='mag', array=table['A_V']),
                fits.Column(name='L_ABS', format='D', unit='erg/s', array=table['L_abs']),
                fits.Column(name='TORUS_ON', format='L', array=table['torus_on']),
                fits.Column(name='TORUS_COVER', format='D', array=table['torus_cover']),
                fits.Column(name='TORUS_COS_I', format='D', array=table['torus_cos_i']),
                fits.Column(name='TORUS_TYPE2', format='L', array=table['torus_type2']),
                fits.Column(name='TORUS_N_LOS', format='D', array=table['torus_n_los']),
                fits.Column(name='TORUS_T_V', format='D', array=table['torus_trans_v']),
                fits.Column(name='L_TORUS', format='D', unit='erg/s', array=table['L_torus'])]
        if table.get('store_los_tau', False):      # raw V-band optical depth of the host column toward each BH (before any clearing)
            cols.append(fits.Column(name='TAU_V_LOS', format='D', array=table['tau_V_los']))
        if table.get('host_clearing') is not None:
            cols.append(fits.Column(name='HOST_CLEARED', format='L', array=np.asarray(table['host_cleared'], dtype=bool)))
        if table.get('f_scatt', 0.0) > 0:          # scattered disk light added (type-2 BHs)
            cols.append(fits.Column(name='SCATT_ON', format='L', array=np.asarray(table['scatt_on'], dtype=bool)))
        hdul.append(fits.BinTableHDU.from_columns(cols, name='AGN_TABLE'))
        hdul[-1].header['TORUS_EM'] = (bool(np.any(table['torus_emission_on'])), 'torus IR emission included')
        if np.any(table['torus_emission_on']) and table.get('torus_norm', 'covering') != 'covering':
            hdul[-1].header['TORUS_NM'] = (str(table['torus_norm']), 'torus IR normalisation (empirical: Stern15+Duras20)')
        if table.get('torus_cover_opt', 'constant') != 'constant':
            hdul[-1].header['TORUS_CV'] = (str(table['torus_cover_opt']), 'torus covering-factor option')
        if table.get('host_clearing') is not None:
            hdul[-1].header['CLR_LEDD'] = (float(table['host_clearing']['log_edd']), 'host clearing above this log L_bol/L_Edd')
            hdul[-1].header['CLR_AVMX'] = (float(table['host_clearing']['av_max']), 'host A_V cap toward cleared BHs [mag]')
        if table.get('f_scatt', 0.0) > 0:
            hdul[-1].header['F_SCATT'] = (float(table['f_scatt']), 'scattered disk light fraction (type 2)')


# ---------------------------------------------------------------------------------------------
# Dusty torus: obscuration of the disk and IR emission
# ---------------------------------------------------------------------------------------------

TORUS_TEMPLATE_FILE = os.path.join(os.path.dirname(__file__), 'data', 'agn_torus_nenkova08_fsps.dat')
TORUS_COVER = 0.5         # covering factor: fraction of sight lines with N_LOS >= 1 (type-2 fraction)
TORUS_N0 = 10.0           # mean number of clouds on an equatorial sight line (as in the FSPS template)
TORUS_TAU = 10.0          # optical depth of one cloud at V (FSPS agn_tau default; template grid 5-150)
TORUS_MIN_WAVE = 1.5e+4   # below this the template holds scattered disk light: replaced by the Wien tail of the hottest dust [Angstrom]
TORUS_T_SUB = 1500.0      # dust sublimation temperature for that Wien tail [K]
TORUS_LBOL_MIN = 1e+42    # no torus below this L_bol [erg/s]: it is expected to vanish in faint AGN (Elitzur & Shlosman 2006)
TORUS_NORM = 'empirical'  # torus IR luminosity: 'empirical' (default; torus_ir_luminosity) or 'covering' (L_torus = f_abs L_bol)

# Empirical mid-IR normalisation (torus_norm='empirical'). The expected rest-frame nuL_nu(6 um) of an AGN of
# given L_bol follows from the hard X-ray bolometric correction of Duras et al. 2020 (A&A 636, A73, arXiv:2001.09984, Eq. 2, Table 1 'general':
# K_X = L_bol / L(2-10 keV) = a [1 + (log(L_bol/Lsun)/b)^c], a = 10.96, b = 11.93, c = 17.79) and the X-ray to 6 um relation of Stern 2015
# (ApJ 807, 129, arXiv:1506.00162, Sec. III.2: log L(2-10 keV) = 40.981 + 1.024 x - 0.047 x^2, x = log(nuL_nu(6um) / 1e41 erg/s)).
DURAS20_KX_GENERAL = (10.96, 11.93, 17.79)
STERN15_LX_6UM = (40.981, 1.024, -0.047)

# Eddington-ratio dependent covering factor (torus_cover='ricci17_orig'), Ricci et al. 2017, Nature 549, 488 (arXiv:1709.09651):
# total covering factor of obscuring material (N_H >= 1e22 cm^-2, Compton-thin + Compton-thick) ~85% (64+-5% thin, 23+-6% thick) for
# 1e-4 <= lambda_Edd < 10^-1.5 and ~40% (19+-4% thin, 22+-7% thick) above, where radiation pressure on dusty gas clears the
# Compton-thin material (the Compton-thick fraction stays flat). lambda_Edd = L_bol/L_Edd with L_bol = 20 L(2-10 keV).
# Their tentative drop at lambda_Edd <= 1e-4 is not included. Smoothed here with a tanh of half-width 0.1 dex.
TORUS_COVER_RICCI17_ORIG = {'log_edd_break': -1.5, 'cover_low': 0.85, 'cover_high': 0.40, 'width_dex': 0.1}
# Calibrated step (torus_cover='ricci17', default): same form, high-lambda floor and break refitted together with the host
# clearing (HOST_CLEARING) to the type-2 fractions vs L_X, lambda_Edd and z and the broad-line colours of COSMOS/BASS/DR16Q
#.
TORUS_COVER_RICCI17 = {'log_edd_break': -1.25, 'cover_low': 0.85, 'cover_high': 0.25, 'width_dex': 0.1}
TORUS_COVER_DEFAULT = 'ricci17'   # torus_cover of apply_torus (TORUS_COVER = 0.5 stays the constant default of the single-cover helpers)

_torus_tpl = None

def load_torus_templates(template_file=TORUS_TEMPLATE_FILE):
    """FSPS Nenkova+08 torus templates: (wave [A], tau grid, f_nu [n_wave, n_tau]) with integral f_nu dnu = 1."""
    global _torus_tpl
    if _torus_tpl is None:
        d = np.loadtxt(template_file, skiprows=4)
        _torus_tpl = (d[:, 0], np.array([5., 10., 20., 30., 40., 60., 80., 100., 150.]), d[:, 1:])
    return _torus_tpl

def _torus_shape(wave, tau, min_wave, t_sub):
    """Unnormalized torus L_lambda: template (log-log interpolation) above `min_wave`, blackbody Wien tail of `t_sub` below it."""
    tw, ttau, tfnu = load_torus_templates()
    t = np.clip(tau, ttau[0], ttau[-1])
    k = int(np.clip(np.searchsorted(ttau, t) - 1, 0, len(ttau) - 2))
    w = (t - ttau[k]) / (ttau[k+1] - ttau[k])
    fnu = (1 - w) * tfnu[:, k] + w * tfnu[:, k+1]
    l_lam = fnu * C_AA / tw**2
    sel = l_lam > 0
    lw, ll = np.log10(tw[sel]), np.log10(l_lam[sel])
    wave = np.asarray(wave, dtype=float)
    out = np.zeros_like(wave)
    hi = (wave >= min_wave) & (wave <= tw[sel][-1])
    out[hi] = 10**np.interp(np.log10(wave[hi]), lw, ll)
    lo = (wave < min_wave) & (wave > 0)
    planck = lambda x: x**-5 / np.expm1(np.minimum(1.4387769e8 / (x * t_sub), 700.0))     # B_lambda shape, x in Angstrom
    out[lo] = 10**np.interp(np.log10(min_wave), lw, ll) * planck(wave[lo]) / planck(min_wave)
    return out

def torus_sed(wave, l_torus, tau=TORUS_TAU, min_wave=TORUS_MIN_WAVE, t_sub=TORUS_T_SUB):
    """
    Torus IR emission L_lambda [erg/s/A] at rest wavelengths `wave` [A], with total luminosity `l_torus` [erg/s].
    FSPS Nenkova+08 template (cloud tau_V interpolated linearly, as in FSPS) above `min_wave`; below it the template
    holds scattered disk light, which is replaced by the Wien tail of the hottest (sublimating) dust at `t_sub`.
    """
    tw = load_torus_templates()[0]
    fine = np.logspace(np.log10(3000.0), np.log10(tw[-1]), 6000)
    return _torus_shape(wave, tau, min_wave, t_sub) * l_torus / np.trapezoid(_torus_shape(fine, tau, min_wave, t_sub), fine)

def torus_sigma(cover=TORUS_COVER, n0=TORUS_N0):
    """Angular width sigma [rad] of the Gaussian cloud distribution such that N_LOS >= 1 on a fraction `cover` of sight lines."""
    if not 0.0 < cover < 1.0:
        raise ValueError("torus_cover must be between 0 and 1.")
    return np.arcsin(cover) / np.sqrt(np.log(n0))

def torus_n_los(cos_i, cover=TORUS_COVER, n0=TORUS_N0):
    """Mean number of clouds on a sight line at angle i from the torus axis (|cos i| = 1 face-on, 0 edge-on)."""
    beta = np.arcsin(np.clip(np.abs(np.asarray(cos_i, dtype=float)), 0.0, 1.0))     # elevation above the torus equator = 90 deg - i
    return n0 * np.exp(-beta**2 / torus_sigma(cover, n0)**2)

def _cloud_tau(wave, tau_v):
    """Cloud optical depth tau_V * A_lambda/A_V (CCM89 Milky Way curve; power law lambda^-1.75 beyond 5 micron)."""
    from .dust import ccm89_dust_Alambda_per_AV
    wave = np.asarray(wave, dtype=float)
    k = np.zeros_like(wave)
    inr = (wave >= 912.0) & (wave <= 5e4)
    k[inr] = ccm89_dust_Alambda_per_AV(wave[inr])
    k[wave < 912.0] = ccm89_dust_Alambda_per_AV(np.array([912.0]))[0]
    red = wave > 5e4
    k[red] = ccm89_dust_Alambda_per_AV(np.array([5e4]))[0] * (wave[red] / 5e4)**-1.75
    return tau_v * k

def torus_transmission(wave, cos_i, cover=TORUS_COVER, n0=TORUS_N0, tau=TORUS_TAU):
    """Escape probability of disk photons through the clumpy torus, P = exp(-N_LOS [1 - exp(-tau_cl(lambda))])."""
    return np.exp(-torus_n_los(cos_i, cover, n0) * (1.0 - np.exp(-_cloud_tau(wave, tau))))

def empirical_nuL6_fraction(l_bol):
    """Expected nuL_nu(6 um, rest) / L_bol for AGN of bolometric luminosity `l_bol` [erg/s]: Duras+20 K_X(L_bol), then the Stern 2015 relation inverted
    on its rising branch (0.10 at 1e43, 0.12 at 1e44, 0.17 at 1e45 and 1e46 erg/s)."""
    l_bol = np.asarray(l_bol, dtype=float)
    a, b, c = DURAS20_KX_GENERAL
    with np.errstate(divide='ignore', invalid='ignore'):
        l_x = l_bol / (a * (1.0 + (np.log10(l_bol / L_SUN_ERG_S) / b) ** c))
        c0, c1, c2 = STERN15_LX_6UM
        x = (-c1 + np.sqrt(c1 * c1 - 4.0 * c2 * (c0 - np.log10(l_x)))) / (2.0 * c2)
        return np.where(l_bol > 0, 1e41 * 10.0 ** x / l_bol, 0.0)

def torus_nuL6_per_luminosity(tau=TORUS_TAU):
    """nuL_nu(6 um, rest) / L_torus of the torus template (torus_sed)."""
    return float(6.0e4 * torus_sed(np.array([6.0e4]), 1.0, tau)[0])

def torus_ir_luminosity(l_bol, f_abs, norm=TORUS_NORM, tau=TORUS_TAU):
    """
    Torus IR luminosity [erg/s]. 'covering': L_torus = f_abs L_bol (all the disk light the clouds absorb is re-emitted with the template).
    'empirical': L_torus such that the template's nuL_nu(6 um) equals the observed AGN relation, empirical_nuL6_fraction(L_bol) L_bol, capped at
    f_abs L_bol (it never exceeds the absorbed disk light). The obscuration of the disk (covering factor, type-2 fraction) is the same for both;
    with torus_cover='ricci17' the covering factor only enters 'empirical' through the cap.
    """
    l_bol, f_abs = np.asarray(l_bol, dtype=float), np.asarray(f_abs, dtype=float)
    if norm == 'covering':
        return f_abs * l_bol
    if norm == 'empirical':
        return np.minimum(empirical_nuL6_fraction(l_bol) / torus_nuL6_per_luminosity(tau), f_abs) * l_bol
    raise ValueError("torus_norm must be 'empirical' or 'covering'.")

def torus_absorbed_fraction(cover=TORUS_COVER, n0=TORUS_N0):
    """Solid-angle average of 1 - exp(-N_LOS) (opaque clouds): fraction of L_bol reprocessed by the torus."""
    mu = np.linspace(0.0, 1.0, 2001)          # |cos i|, uniform in solid angle
    return float(np.trapezoid(1.0 - np.exp(-torus_n_los(mu, cover, n0)), mu))

def torus_axes(bh, axis='random', seed=0, sim_file=None, spin_radius=1.0):
    """
    Unit vectors of the torus axes (simulation frame), one per BH.
    axis: 'random' (isotropic, reproducible from `seed` and the BH ID), 'gas_spin' (angular momentum of the gas within
          `spin_radius` kpc of the BH), or an (N, 3) / (3,) array.
    """
    n = len(bh['mass'])
    if isinstance(axis, str) and axis == 'random':
        ids = np.asarray(bh.get('id', np.arange(n)), dtype=np.int64)
        out = np.zeros((n, 3))
        for i in range(n):
            v = np.random.default_rng([int(seed), int(ids[i]) % (2**63)]).normal(size=3)
            out[i] = v / np.linalg.norm(v)
        return out
    if isinstance(axis, str) and axis == 'gas_spin':
        import h5py
        with h5py.File(sim_file, 'r') as f:
            gc, gv, gm = f['gas/coords'][:], f['gas/vel'][:], f['gas/mass'][:]
        out = np.zeros((n, 3))
        for i in range(n):
            r = gc - bh['coords'][i]
            sel = np.einsum('ij,ij->i', r, r) < spin_radius**2
            lvec = np.sum(gm[sel, None] * np.cross(r[sel], gv[sel] - bh['vel'][i]), axis=0) if sel.sum() > 0 else np.zeros(3)
            out[i] = lvec / np.linalg.norm(lvec) if np.linalg.norm(lvec) > 0 else np.array([0.0, 0.0, 1.0])
        return out
    arr = np.atleast_2d(np.asarray(axis, dtype=float))
    arr = np.repeat(arr, n, axis=0) if arr.shape[0] == 1 else arr
    return arr / np.linalg.norm(arr, axis=1)[:, None]

def torus_cover_values(props, cover=TORUS_COVER):
    """
    Covering factor of each BH. `cover`: a number (constant); 'ricci17' (calibrated Eddington-ratio step, TORUS_COVER_RICCI17, using the
    radiative Eddington ratio L_bol / L_Edd); 'ricci17_orig' (Ricci+17 values, TORUS_COVER_RICCI17_ORIG); a dict with any of the keys
    'cover_low', 'cover_high', 'log_edd_break', 'width_dex' (the same step, missing keys from TORUS_COVER_RICCI17); or a dict
    {'log_edd': [...], 'cover': [...]} interpolated in log(L_bol/L_Edd).
    """
    n = len(props['L_bol'])
    with np.errstate(divide='ignore'):
        log_edd = np.log10(np.asarray(props['L_bol']) / np.asarray(props['L_edd']))
    step = None
    if isinstance(cover, str):
        if cover not in ('ricci17', 'ricci17_orig'):
            raise ValueError("torus_cover must be a number, 'ricci17', 'ricci17_orig', a dict of TORUS_COVER_RICCI17 keys, or a dict {'log_edd': [...], 'cover': [...]}.")
        step = TORUS_COVER_RICCI17 if cover == 'ricci17' else TORUS_COVER_RICCI17_ORIG
    elif isinstance(cover, dict) and set(cover) and set(cover) <= set(TORUS_COVER_RICCI17):
        step = {**TORUS_COVER_RICCI17, **{k: float(v) for k, v in cover.items()}}
    if step is not None:
        r = step
        x = np.tanh((log_edd - r['log_edd_break']) / r['width_dex'])
        out = r['cover_low'] + (r['cover_high'] - r['cover_low']) * 0.5 * (1.0 + np.nan_to_num(x, nan=-1.0, neginf=-1.0))
    elif isinstance(cover, dict):
        out = np.interp(np.nan_to_num(log_edd, neginf=-99.0), np.asarray(cover['log_edd'], dtype=float), np.asarray(cover['cover'], dtype=float))
    else:
        out = np.full(n, float(cover))
    return np.clip(out, 1e-3, 0.999)

def apply_torus(seds, wave, props, bh, polar_angle_deg, azimuth_angle_deg, sim_file=None, obscuration=True, emission=False,
                cover=TORUS_COVER_DEFAULT, n0=TORUS_N0, tau=TORUS_TAU, axis='random', seed=0, spin_radius=1.0, lbol_min=TORUS_LBOL_MIN, norm=TORUS_NORM):
    """
    Torus obscuration of the disk SEDs (rest-frame L_lambda rows of `seds`) along the camera's line of sight, and,
    if `emission`, the torus IR emission (luminosity from torus_ir_luminosity, `norm`) for every BH with `disk_on`.

    Returns:
        dict: 'seds' (modified copy) and per-BH 'torus_cos_i', 'torus_type2', 'torus_n_los', 'torus_trans_v', 'L_torus',
              plus 'torus_emission_on'.
    """
    n = len(props['mass'])
    observer = projection_rotation_matrix(polar_angle_deg, azimuth_angle_deg)[2]      # unit vector towards the observer
    cos_i = np.abs(torus_axes(bh, axis, seed, sim_file, spin_radius) @ observer)
    covers = torus_cover_values(props, cover)
    has_torus = np.asarray(props['disk_on']) & (np.asarray(props['L_bol']) >= (lbol_min or 0.0))
    n_los = np.where(has_torus, [float(torus_n_los(cos_i[i], covers[i], n0)) for i in range(n)], 0.0)
    out = np.array(seds, dtype=float, copy=True)
    if obscuration:
        for i in np.where(has_torus)[0]:
            out[i] *= torus_transmission(wave, cos_i[i], covers[i], n0, tau)
    f_abs = np.array([torus_absorbed_fraction(c, n0) for c in covers])
    l_torus = np.where(has_torus, torus_ir_luminosity(props['L_bol'], f_abs, norm, tau), 0.0) if emission else np.zeros(n)
    if emission:
        for i in np.where(l_torus > 0)[0]:
            out[i] += torus_sed(wave, l_torus[i], tau)
    return {'seds': out, 'torus_on': has_torus, 'torus_cover': np.where(has_torus, covers, 0.0), 'torus_cos_i': cos_i,
            'torus_type2': n_los >= 1.0, 'torus_n_los': n_los,
            'torus_trans_v': np.exp(-n_los * (1.0 - np.exp(-tau))) if obscuration else np.ones(n), 'L_torus': l_torus,
            'torus_emission_on': np.full(n, bool(emission)), 'torus_norm': norm,
            'torus_cover_opt': cover if isinstance(cover, str) else ('step' if isinstance(cover, dict) and 'log_edd' not in cover
                                                                     else ('table' if isinstance(cover, dict) else 'constant'))}
