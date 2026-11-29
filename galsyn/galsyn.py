import os, sys
import numpy as np
from . import config
from . import galsyn_run_fsps
from . import galsyn_run_bagpipes
import importlib.resources

class GalaxySynthesizer:
    """
    A class to synthesize multi-wavelength galaxy images from simulation data.

    This class orchestrates the process of taking particle data from a
    cosmological simulation, applying a stellar population synthesis (SSP) model
    (like FSPS or Bagpipes), accounting for dust attenuation and cosmological
    effects, and projecting the resulting light onto a 2D grid to create a
    synthetic astronomical image in specified filters.

    Args:
        sim_file (str, optional): Path to the HDF5 simulation file. Defaults to None.
        z (float, optional): Redshift of the galaxy. Defaults to 0.01.
        filters (list, optional): List of filter names for which to generate images. e.g., ['FUV', 'NUV']. Defaults to [].
        filter_transmission_path (dict, optional): Dictionary mapping custom filter names to their transmission curve file paths. Defaults to {}.

    """

    def __init__(self, sim_file=None, z=0.01, filters=[], filter_transmission_path={}):
        """
        Initializes the GalaxySynthesizer with core settings.

        Args:
            sim_file (str, optional): Path to the HDF5 simulation file. Defaults to None.
            z (float, optional): Redshift of the galaxy. Defaults to 0.01.
            filters (list, optional): List of filter names for which to generate images.
                                      e.g., ['jwst_f200w', 'jwst_f356w']. Defaults to [].
            filter_transmission_path (dict, optional): Dictionary mapping custom filter
                                                       names to their transmission curve
                                                       file paths. Defaults to {}.
        """
        self._sim_file = sim_file
        self._z = z
        self._filters = filters
        self._filter_transmission_path = filter_transmission_path
        self._load_config_defaults()
        self._dust_method = 'los_physical'
        self._av_sfrden_relation = None
        self._dim_kpc = None
        self._smoothing_length = 0.25
        self._pix_arcsec = None
        self._pix_kpc = 0.1
        self._flux_unit = 'MJy/sr'
        self._polar_angle_deg = 0
        self._azimuth_angle_deg = 0
        self._ncpu = 4
        self._initdim_kpc = 100
        self._initdim_mass_fraction = 0.99
        self._name_out_img = None
        self._ssp_filepath = None
        self._ssp_interpolation_method = 'nearest'
        self._output_pixel_spectra = False
        self._rest_wave_min = 500.0
        self._rest_wave_max = 30000.0
        self._rest_delta_wave = 5.0
        self._ssp_code = 'FSPS'
        self._max_dist_neb = 0.5   # Max distance (kpc) to search for gas particles for nebular Doppler shifting
        self._log_xi_ion = 25.39
        self._epsilon = 0.3

    def _load_config_defaults(self):
        """
        Loads default parameter values from the config.py module.
        """
        # Cosmology
        self._cosmo_str = getattr(config, 'COSMO', "Planck18")

        # Nebular emission
        self._log_xi_ion = getattr(config, 'LOG_XI_ION', 25.39)
        self._epsilon = getattr(config, 'EPSILON', 0.3)

        # IGM absorption
        self._igm_type = getattr(config, 'IGM_TYPE', 1)

        # Dust attenuation tau normalization as function of redshift
        self._scale_dust_redshift = getattr(config, 'SCALE_DUST_REDSHIFT', "Vogelsberger20")

        # Dust attenuation setup
        self._dust_law = getattr(config, 'DUST_LAW', 0)
        self._dust_index = getattr(config, 'DUST_INDEX', 0.0)
        self._bump_amp = getattr(config, 'BUMP_AMP', 0.85)
        self._bump_dwave = getattr(config, 'BUMP_DWAVE', 0.035)      # in micron
        self._dust_index_bc = getattr(config, 'DUST_INDEX_BC', -0.7)
        self._t_esc = getattr(config, 'T_ESC', 0.01)
        self._dust_eta = getattr(config, 'DUST_ETA', 1.0)
        self._bc_method = 'covering'         # 'covering' or 'power_law'
        self._bc_fcov = 0.26                 # calibrated against SKIRT/MAPPINGS-III
        self._physical_dust_params = None    # overrides of dust.PHYSICAL_CONTINUUM_V1 for dust_method='los_physical'
        self._include_agn = False            # AGN module (galsyn.agn): BH accretion-disk emission
        self._agn_params = {}
        self._add_dust_emission = False      # dust-emission module (galsyn.dust_emission): DL07 re-radiation of the absorbed light
        self._dust_emission_params = {}
        self._salim_a0 = getattr(config, 'SALIM_A0', -4.30)
        self._salim_a1 = getattr(config, 'SALIM_A1', 2.71)
        self._salim_a2 = getattr(config, 'SALIM_A2', -0.191)
        self._salim_a3 = getattr(config, 'SALIM_A3', 0.0121)
        self._salim_RV = getattr(config, 'SALIM_RV', 3.15)
        self._salim_B = getattr(config, 'SALIM_B', 1.57)

    @property
    def sim_file(self):
        """str: Path to the input HDF5 simulation data file."""
        return self._sim_file

    @sim_file.setter
    def sim_file(self, value):
        if not isinstance(value, str):
            raise ValueError("sim_file must be string.")
        self._sim_file = value

    @property
    def z(self):
        """float: The redshift of the galaxy being synthesized."""
        return self._z

    @z.setter
    def z(self, value):
        if not isinstance(value, (int, float)) or value < 0:
            raise ValueError("z must be a non-negative number.")
        self._z = value

    @property
    def filters(self):
        """list: A list of filter names for which to generate photometric images."""
        return self._filters

    @filters.setter
    def filters(self, value):
        if not isinstance(value, list):
            raise ValueError("filters must be a list.")
        for i, item in enumerate(value):
            if not isinstance(item, str):
                raise ValueError(f"filters list must contain only strings. Item at index {i} is not a string ({type(item).__name__}).")
        self._filters = value[:]

    @property
    def filter_transmission_path(self):
        """dict: Maps custom filter names to their transmission file paths."""
        return self._filter_transmission_path

    @filter_transmission_path.setter
    def filter_transmission_path(self, value):
        if not isinstance(value, dict):
            raise ValueError("filter_transmission_path must be a dictionary.")
        for key, path in value.items():
            if not isinstance(key, str) or not isinstance(path, str):
                raise ValueError("Keys and values in filter_transmission_path must be strings.")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Filter transmission file not found at: {path}")
        self._filter_transmission_path = value

    @property
    def dim_kpc(self):
        """float or None: The physical side length of the output image in kiloparsecs."""
        return self._dim_kpc

    @dim_kpc.setter
    def dim_kpc(self, value):
        if value is not None:
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError("dim_kpc must be a positive number or None.")
        self._dim_kpc = value

    @property
    def smoothing_length(self):
        """float: The intrinsic resolution scale (kpc) used for initial gridding."""
        return self._smoothing_length

    @smoothing_length.setter
    def smoothing_length(self, value):
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError("smoothing_length must be a positive number.")
        self._smoothing_length = float(value)

    @property
    def pix_arcsec(self):
        """float or None: The side length of each square pixel in arcseconds."""
        return self._pix_arcsec

    @pix_arcsec.setter
    def pix_arcsec(self, value):
        if value is not None: 
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError("pix_arcsec must be a positive number.")
        self._pix_arcsec = value

    @property
    def pix_kpc(self):
        """float or None: The physical side length of each square pixel in kpc."""
        return self._pix_kpc

    @pix_kpc.setter
    def pix_kpc(self, value):
        if value is not None:
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError("pix_kpc must be a positive number or None.")
        self._pix_kpc = value

    @property
    def flux_unit(self):
        """str: The unit for the output flux in the FITS image."""
        return self._flux_unit

    @flux_unit.setter
    def flux_unit(self, value):
        accepted_units = ['MJy/sr', 'nJy', 'AB magnitude', 'erg/s/cm2/A']
        if not isinstance(value, str) or value not in accepted_units:
            raise ValueError(f"flux_unit must be one of {accepted_units}.")
        self._flux_unit = value

    @property
    def polar_angle_deg(self):
        """float: The polar (inclination) angle for 2D projection in degrees."""
        return self._polar_angle_deg

    @polar_angle_deg.setter
    def polar_angle_deg(self, value):
        if not isinstance(value, (int, float)):
            raise ValueError("polar_angle_deg must be a number.")
        self._polar_angle_deg = value

    @property
    def azimuth_angle_deg(self):
        """float: The azimuthal (rotation) angle for 2D projection in degrees."""
        return self._azimuth_angle_deg

    @azimuth_angle_deg.setter
    def azimuth_angle_deg(self, value):
        if not isinstance(value, (int, float)):
            raise ValueError("azimuth_angle_deg must be a number.")
        self._azimuth_angle_deg = value

    @property
    def ncpu(self):
        """int: The number of CPU cores to use for parallel processing."""
        return self._ncpu

    @ncpu.setter
    def ncpu(self, value):
        if not isinstance(value, int) or value <= 0:
            raise ValueError("ncpu must be a positive integer.")
        self._ncpu = value

    @property
    def initdim_kpc(self):
        """float: Initial search dimension (kpc) for automatic image sizing."""
        return self._initdim_kpc

    @initdim_kpc.setter
    def initdim_kpc(self, value):
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError("initdim_kpc must be a positive number.")
        self._initdim_kpc = value

    @property
    def initdim_mass_fraction(self):
        """float: Mass fraction to enclose for automatic image sizing."""
        return self._initdim_mass_fraction

    @initdim_mass_fraction.setter
    def initdim_mass_fraction(self, value):
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError("initdim_mass_fraction must be a positive number.")
        self._initdim_mass_fraction = value

    @property
    def name_out_img(self):
        """str or None: The path and filename for the output FITS image."""
        return self._name_out_img

    @name_out_img.setter
    def name_out_img(self, value):
        if value is not None and not isinstance(value, str):
            raise ValueError("name_out_img must be a string or None.")
        self._name_out_img = value

    @property
    def ssp_code(self):
        """str: The stellar population synthesis code to use ('FSPS' or 'BAGPIPES')."""
        return self._ssp_code

    @ssp_code.setter
    def ssp_code(self, value):
        if not isinstance(value, str) or value.upper() not in ['FSPS', 'BAGPIPES']:
            raise ValueError("ssp_code must be 'FSPS' or 'Bagpipes'.")
        self._ssp_code = value.upper()

    @property
    def igm_type(self):
        """IGM absorption model type. Options are: 0 for Madau et al. 1995 and 1 for Inoue et al. 2014. Defaults to 1 (Inoue+14). """
        return self._igm_type

    @igm_type.setter
    def igm_type(self, value):
        if not isinstance(value, int):
            raise ValueError("igm_type must be an integer.")
        self._igm_type = value

    @property
    def dust_method(self):
        """str: Framework for diffuse ISM dust: 'los_physical' (default), 'los' or 'sfr_AV'."""
        return self._dust_method

    @dust_method.setter
    def dust_method(self, value):
        """Dust modeling method for diffuse ISM. Options are: 'los', 'sfr_AV' or 'los_physical' (line-of-sight with the physical per-star law calibrated against SKIRT, dust.PHYSICAL_CONTINUUM_V1: tau_V = tau_g(z) s and A_lambda = Gamma(tau_V kappa_lambda), i.e. the calibrated star-dust geometry acting at every wavelength on a swappable grain curve kappa (default Zubko+04 absorption); see physical_dust_params; ignores scale_dust_redshift, dust_index, bump_amp, bump_dwave, dust_law). sfr_AV gives every working pixel one diffuse A_V from the log(AV)-log(SFR density) relation av_sfrden_relation, with the SFR density from the INSTANTANEOUS SFR of the gas in the pixel; without a relation the built-in relation that emerges from los_physical is used, with the los_physical effective curve."""
        if value not in ['los', 'sfr_AV', 'los_physical']:
            raise ValueError("dust_method must be 'los', 'sfr_AV' or 'los_physical'.")
        self._dust_method = value

    @property
    def av_sfrden_relation(self):
        """dict: Mapping {'log_AV': [], 'log_SFR_density': []}."""
        return self._av_sfrden_relation

    @av_sfrden_relation.setter
    def av_sfrden_relation(self, value):
        self._av_sfrden_relation = value

    @property
    def dust_index_bc(self):
        """Dust index for birth clouds. Defaults to -0.7."""
        return self._dust_index_bc

    @dust_index_bc.setter
    def dust_index_bc(self, value):
        if not isinstance(value, (int, float)):
            raise ValueError("dust_index_bc must be a number.")
        self._dust_index_bc = value

    @property
    def dust_index(self):
        """float or dict: Constant slope or {'AV': [], 'dust_index': []} dictionary."""
        return self._dust_index

    @dust_index.setter
    def dust_index(self, value):
        if not isinstance(value, (int, float, dict)):
            raise ValueError("dust_index must be a number or a dictionary.")
        self._dust_index = value

    @property
    def bc_method(self):
        """str: Birth-cloud model for stars younger than t_esc: 'power_law' (dust_eta and dust_index_bc) or 'covering', the default
        (covering screen calibrated against SKIRT with MAPPINGS-III star-forming regions: A_BC = -2.5 log10[1 - bc_fcov + bc_fcov T(lambda; Z)],
        independent of the diffuse A_V, applied to continuum and nebular emission)."""
        return self._bc_method

    @bc_method.setter
    def bc_method(self, value):
        if value not in ('power_law', 'covering'):
            raise ValueError("bc_method must be 'power_law' or 'covering'.")
        self._bc_method = value

    @property
    def include_agn(self):
        """bool: Add the AGN accretion-disk emission of the BH particles (needs a 'bh' group in the sim file). Defaults to False."""
        return self._include_agn

    @include_agn.setter
    def include_agn(self, value):
        if not isinstance(value, bool):
            raise ValueError("include_agn must be True or False.")
        self._include_agn = value

    @property
    def agn_params(self):
        """dict: Options of the AGN model, e.g. {'lambda_crit': 0.1, 'lbol_min': 1e40, 'disk_cutoff_lambda': None, 'emission_lines': True,
        'thin_disk_corr': False, 'eps_r': None, 'adaf': True, 'torus_cover': 'ricci17', 'host_clearing': {'log_edd': -2.0, 'av_max': 0.1},
        'f_scatt': 0.01, 'store_los_tau': False}. Missing keys take the defaults of galsyn.agn (calibrated; the uncalibrated
        behaviour is torus_cover=0.5, host_clearing=None, f_scatt=0)."""
        return self._agn_params

    @agn_params.setter
    def agn_params(self, value):
        if not isinstance(value, dict):
            raise ValueError("agn_params must be a dictionary.")
        self._agn_params = dict(value)

    @property
    def add_dust_emission(self):
        """bool: Re-radiate the light absorbed by dust in the IR (Draine & Li 2007 models, energy balance per spaxel) and add it to the
        dusty images and spectra; also switches on the AGN torus IR when include_agn is on. Defaults to False
        (FUV-to-NIR synthesis, outputs unchanged)."""
        return self._add_dust_emission

    @add_dust_emission.setter
    def add_dust_emission(self, value):
        if not isinstance(value, bool):
            raise ValueError("add_dust_emission must be True or False.")
        self._add_dust_emission = value

    @property
    def dust_emission_params(self):
        """dict: Options of the dust-emission model, e.g. {'dtm': 0.3, 'qpah': 'draine07', 'ir_rest_wave_max': 1e7}. Missing keys take the
        defaults of galsyn.dust_emission.DUST_EMISSION_DEFAULTS."""
        return self._dust_emission_params

    @dust_emission_params.setter
    def dust_emission_params(self, value):
        if not isinstance(value, dict):
            raise ValueError("dust_emission_params must be a dictionary.")
        self._dust_emission_params = dict(value)

    @property
    def physical_dust_params(self):
        """dict or None: Overrides of dust.PHYSICAL_CONTINUUM_V1 for dust_method='los_physical'. Keys: 'grain'
        (a ready-made name: 'zubko04' (default), 'wd01_mw', 'wd01_lmc', 'wd01_smc', 'themis', 'draineli07'; a file name in galsyn/data or a path to a
        table with columns wavelength [micron], k_ext, k_abs, k_sca per dust mass; or a dict {'wave_um', 'k_abs', 'k_sca'}),
        'inclination_term' (default True: parameter set dust.PHYSICAL_CONTINUUM_V2 with the viewing-angle term beta_i (cos i - <cos i>),
        cos i from the stellar disk normal and the viewing angles, beta_i scaled by the grain albedo; False: PHYSICAL_CONTINUUM_V1 without it),
        'fixed_dust_mass' (True: shift the calibrated normalisation lt by log10 of the grains' kappa_V relative to the calibration grains, i.e. the
        same dust mass with other grains; validated against SKIRT with SMC grains),
        'eps' (fraction of the scattering cross section removed: kappa = k_abs + (1-eps) k_sca, normalised at 5500 A; default 1 = absorption only),
        and the calibrated 'lt', 'beta_z', 'p', 'w'. Defaults to None (the calibrated law with the Zubko+04 grains of the SKIRT runs)."""
        return self._physical_dust_params

    @physical_dust_params.setter
    def physical_dust_params(self, value):
        if value is not None and not isinstance(value, dict):
            raise ValueError("physical_dust_params must be a dictionary or None.")
        self._physical_dust_params = None if value is None else dict(value)

    @property
    def bc_fcov(self):
        """float: Covering fraction of the birth clouds for bc_method='covering'. Defaults to 0.26 (posterior median of the calibration against SKIRT with MAPPINGS-III regions; 68%: 0.251-0.266; galaxy-to-galaxy range 0.21-0.31)."""
        return self._bc_fcov

    @bc_fcov.setter
    def bc_fcov(self, value):
        if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise ValueError("bc_fcov must be a number between 0 and 1.")
        self._bc_fcov = float(value)

    @property
    def t_esc(self):
        """Escape time for young stars in Gyr. Defaults to 0.01."""
        return self._t_esc

    @t_esc.setter
    def t_esc(self, value):
        if not isinstance(value, (int, float)) or value < 0:
            raise ValueError("t_esc must be a non-negative number.")
        self._t_esc = value

    @property
    def dust_eta(self):
        """Ratio of the dust attenuation A_V in the birth clouds and the diffuse ISM. Defaults to 1.0."""
        return self._dust_eta

    @dust_eta.setter
    def dust_eta(self, value):
        if not isinstance(value, (int, float)) or value < 0:
            raise ValueError("dust_eta must be a non-negative number.")
        self._dust_eta = value

    @property
    def scale_dust_redshift(self):
        """
        str or dict: Redshift scaling/normalization for dust optical depth.
        Defaults to "Vogelsberger20". Otherwise, provide a dictionary type input with keys of 'z' and 'tau_dust'.
        """
        return self._scale_dust_redshift

    @scale_dust_redshift.setter
    def scale_dust_redshift(self, value):
        if isinstance(value, str):
            if value not in ["Vogelsberger20"]:
                raise ValueError("scale_dust_redshift string must be 'Vogelsberger20'.")
        elif isinstance(value, dict):
            if "z" not in value or "tau_dust" not in value:
                raise ValueError("scale_dust_redshift dictionary must contain 'z' and 'tau_dust' keys.")
            if not isinstance(value["z"], (list, np.ndarray)) or not isinstance(value["tau_dust"], (list, np.ndarray)):
                raise ValueError("Both 'z' and 'tau_dust' in scale_dust_redshift dictionary must be lists or numpy arrays.")
            if len(value["z"]) != len(value["tau_dust"]):
                raise ValueError("'z' and 'tau_dust' arrays in scale_dust_redshift must have the same length.")
            try:
                np.asarray(value["z"], dtype=float)
                np.asarray(value["tau_dust"], dtype=float)
            except ValueError:
                raise ValueError("All elements in 'z' and 'tau_dust' arrays must be numeric.")
        else:
            raise ValueError("scale_dust_redshift must be a string ('Vogelsberger20') or a dictionary with 'z' and 'tau_dust' keys.")
        self._scale_dust_redshift = value

    @property
    def cosmo_str(self):
        """
        str: The name of the cosmology model to be used. Valid options are: "planck18", "planck15", "planck13",
        "wmap5", "wmap7", or "wmap9". The check is case-insensitive.
        """

        return self._cosmo_str

    @cosmo_str.setter
    def cosmo_str(self, value):
        accepted_cosmo_models = ["planck18", "planck15", "planck13", "wmap5", "wmap7", "wmap9"]
        if not isinstance(value, str) or value.lower() not in accepted_cosmo_models:
            raise ValueError(f"cosmo_str must be one of {accepted_cosmo_models}.")
        self._cosmo_str = value.lower()

    @property
    def dust_law(self):
        """
        int: The dust attenuation law to apply.
        Options:
            0: Modified Calzetti+2000 with variable slope and bump.
            1: Salim+18 attenuation law.
            2: The original Calzetti+2000 starburst attenuation law.
            3: Small Magellanic Cloud (SMC) extinction law from Gordon+2003.
            4: Large Magellanic Cloud (LMC) extinction law from Gordon+2003.
            5: Milky Way (MW) extinction law from Cardelli, Clayton, & Mathis (1989).
            6: Milky Way (MW) extinction law from Fitzpatrick (1999).
        """
        return self._dust_law

    @dust_law.setter
    def dust_law(self, value):
        if not isinstance(value, int) or value not in [0, 1, 2, 3, 4, 5, 6]:
            raise ValueError("dust_law must be integer in the range of 0 to 6!")
        self._dust_law = value

    @property
    def bump_amp(self):
        """float or dict: UV bump amplitude B or {'AV': [], 'bump_amp': []}."""
        return self._bump_amp

    @bump_amp.setter
    def bump_amp(self, value):
        if not isinstance(value, (int, float, dict)):
            raise ValueError("bump_amp must be a number or a dictionary.")
        self._bump_amp = value

    @property
    def bump_dwave(self):
        """float or dict: UV bump width (micron) or {'AV': [], 'bump_dwave': []}."""
        return self._bump_dwave

    @bump_dwave.setter
    def bump_dwave(self, value):
        if not isinstance(value, (int, float, dict)):
            raise ValueError("bump_dwave must be a number or a dictionary.")
        self._bump_dwave = value

    @property
    def salim_a0(self):
        """Parameters for Salim et al. (2018) dust law."""
        return self._salim_a0

    @salim_a0.setter
    def salim_a0(self, value):
        if not isinstance(value, (int, float)):
            raise ValueError("salim_a0 must be a number.")
        self._salim_a0 = value

    @property
    def salim_a1(self):
        """Parameters for Salim et al. (2018) dust law."""
        return self._salim_a1

    @salim_a1.setter
    def salim_a1(self, value):
        if not isinstance(value, (int, float)):
            raise ValueError("salim_a1 must be a number.")
        self._salim_a1 = value

    @property
    def salim_a2(self):
        """Parameters for Salim et al. (2018) dust law."""
        return self._salim_a2

    @salim_a2.setter
    def salim_a2(self, value):
        if not isinstance(value, (int, float)):
            raise ValueError("salim_a2 must be a number.")
        self._salim_a2 = value

    @property
    def salim_a3(self):
        """Parameters for Salim et al. (2018) dust law."""
        return self._salim_a3

    @salim_a3.setter
    def salim_a3(self, value):
        if not isinstance(value, (int, float)):
            raise ValueError("salim_a3 must be a number.")
        self._salim_a3 = value

    @property
    def salim_RV(self):
        """Parameters for Salim et al. (2018) dust law."""
        return self._salim_RV

    @salim_RV.setter
    def salim_RV(self, value):
        if not isinstance(value, (int, float)):
            raise ValueError("salim_RV must be a number.")
        self._salim_RV = value

    @property
    def salim_B(self):
        """Parameters for Salim et al. (2018) dust law."""
        return self._salim_B

    @salim_B.setter
    def salim_B(self, value):
        if not isinstance(value, (int, float)):
            raise ValueError("salim_B must be a number.")
        self._salim_B = value
    
    @property
    def ssp_filepath(self):
        """str or None: Path to the pre-computed SSP grid HDF5 file (required; see ssp_generator_fsps / ssp_generator_bagpipes)."""
        return self._ssp_filepath

    @ssp_filepath.setter
    def ssp_filepath(self, value):
        if value is not None and not isinstance(value, str):
            raise ValueError("ssp_filepath must be a string or None.")
        self._ssp_filepath = value

    @property
    def ssp_interpolation_method(self):
        """str: Interpolation method for the SSP grid ('nearest', 'linear', 'cubic')."""
        return self._ssp_interpolation_method

    @ssp_interpolation_method.setter
    def ssp_interpolation_method(self, value):
        if not isinstance(value, str) or value.lower() not in ['nearest', 'linear', 'cubic']:
            raise ValueError("ssp_interpolation_method must one of these options: 'nearest', 'linear', 'cubic'.")
        self._ssp_interpolation_method = value.lower()

    @property
    def output_pixel_spectra(self):
        """bool: If True, output a 3D spectral cube in addition to filter images."""
        return self._output_pixel_spectra

    @output_pixel_spectra.setter
    def output_pixel_spectra(self, value):
        if not isinstance(value, bool):
            raise ValueError("output_pixel_spectra must be a boolean (True/False).")
        self._output_pixel_spectra = value

    @property
    def rest_wave_min(self):
        """float: Minimum rest-frame wavelength (Angstroms) for the spectral cube."""
        return self._rest_wave_min

    @rest_wave_min.setter
    def rest_wave_min(self, value):
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError("rest_wave_min must be a positive number.")
        self._rest_wave_min = float(value)

    @property
    def rest_wave_max(self):
        """float: Maximum rest-frame wavelength (Angstroms) for the spectral cube."""
        return self._rest_wave_max

    @rest_wave_max.setter
    def rest_wave_max(self, value):
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError("rest_wave_max must be a positive number.")
        self._rest_wave_max = float(value)
        if self._rest_wave_max <= self._rest_wave_min:
            raise ValueError("rest_wave_max must be greater than rest_wave_min.")
        
    @property
    def rest_delta_wave(self):
        """float: Wavelength step (Angstroms) for the spectral cube."""
        return self._rest_delta_wave
    
    @rest_delta_wave.setter
    def rest_delta_wave(self, value):
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError("rest_delta_wave must be a positive number.")
        self._rest_delta_wave = float(value)
        
    @property
    def max_dist_neb(self):
        """float: Max distance (kpc) to search for gas particles for nebular Doppler shifting."""
        return self._max_dist_neb

    @max_dist_neb.setter
    def max_dist_neb(self, value):
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError("max_dist_neb must be a positive number.")
        self._max_dist_neb = float(value)

    @property
    def log_xi_ion(self):
        """float: Ionizing photon production efficiency log10(xi_ion [Hz/erg])."""
        return self._log_xi_ion

    @log_xi_ion.setter
    def log_xi_ion(self, value):
        self._log_xi_ion = float(value)

    @property
    def epsilon(self):
        """float: Volume filling factor of the H II region."""
        return self._epsilon

    @epsilon.setter
    def epsilon(self, value):
        self._epsilon = float(value)

    # Convenience method for setting multiple parameters
    def set_params(self, **kwargs):
        """
        Sets multiple parameters at once using keyword arguments.

        This provides a convenient way to update the synthesizer's configuration.
        Any invalid parameter names will be ignored with a warning.

        Args:
            **kwargs: Keyword arguments where keys match attribute names
                      (e.g., dim_kpc=50, ssp_code='BAGPIPES').
        """
        for key, value in kwargs.items():
            # Check if the attribute exists as a property setter (e.g., _igm_type has igm_type.setter)
            if hasattr(self, key):
                try:
                    setattr(self, key, value)
                except ValueError as e:
                    print(f"Error setting '{key}': {e}")
            else:
                print(f"Warning: Parameter '{key}' not recognized.")

    def __repr__(self):
        params_list = []
        # Iterate over all public properties (those with getters)
        for key in dir(self):
            if not key.startswith('_') and not key.endswith('__') and hasattr(getattr(type(self), key), 'fget'):
                try:
                    val = getattr(self, key)
                    if isinstance(val, (list, dict)):
                        # Use repr for accurate representation of lists/dictionaries
                        params_list.append(f"{key}={repr(val)}")
                    elif isinstance(val, str):
                        # Add quotes for string values
                        params_list.append(f"{key}='{val}'")
                    else:
                        params_list.append(f"{key}={val}")
                except AttributeError:
                    # This can happen if a property raises an error during access (e.e., if a required init param is missing)
                    pass
        return f"GalaxySynthesizer({', '.join(params_list)})"

    def check_ssp_filepath(self):
        """
        Check that the pre-computed SSP grid file is set and exists.

        Raises:
            ValueError: If no SSP file is set.
            FileNotFoundError: If the specified SSP file does not exist.
        """
        if self._ssp_filepath is None:
            raise ValueError("ssp_filepath is required: GalSyn reads the SSP spectra from a pre-computed grid.")
        if not os.path.exists(self._ssp_filepath):
            raise FileNotFoundError(f"SSP file not found at specified path: {self._ssp_filepath}")

    # Method to run the synthesis process
    def run_synthesis(self):
        """
        Executes the full galaxy image synthesis process.

        This is the main method to run the pipeline. It gathers all configured
        parameters, selects the appropriate backend (FSPS or Bagpipes), calls the
        corresponding engine to perform the synthesis, and saves the resulting
        FITS file.
        """

        self.check_ssp_filepath()

        try:
            if self.ssp_code == 'FSPS':
                generate_images_func = galsyn_run_fsps.generate_images
            elif self.ssp_code == 'BAGPIPES':
                generate_images_func = galsyn_run_bagpipes.generate_images
            else:
                raise ValueError(f"Unsupported SSP code: {self.ssp_code}")

            ssp_params = {
                'bc_method': self.bc_method,
                'bc_fcov': self.bc_fcov,
            }
            if self.include_agn:      # AGN module (only passed when on, so the default call is unchanged)
                ssp_params.update(include_agn=True, agn_params=self.agn_params)
                ssp_params['agn_params'] = {**self.agn_params, 'torus_emission': self.add_dust_emission}   # torus IR only with dust emission
            if self.add_dust_emission:      # dust-emission module (only passed when on)
                ssp_params.update(add_dust_emission=True, dust_emission_params=self.dust_emission_params)
            if self.dust_method == 'los_physical':      # physical law (only passed when used)
                ssp_params['physical_dust_params'] = self.physical_dust_params

            if self.dust_method == 'sfr_AV' and self.av_sfrden_relation is None:
                print("dust_method='sfr_AV' without av_sfrden_relation: using the built-in relation that emerges from los_physical.")

            # Common parameters for both SSP codes
            common_params = {
                'sim_file': self.sim_file,
                'z': self.z,
                'filters': self.filters,
                'filter_transmission_path': self.filter_transmission_path,
                'dim_kpc': self.dim_kpc,
                'smoothing_length': self.smoothing_length,
                'pix_arcsec': self.pix_arcsec,
                'pix_kpc': self.pix_kpc,
                'flux_unit': self.flux_unit,
                'polar_angle_deg': self.polar_angle_deg,
                'azimuth_angle_deg': self.azimuth_angle_deg,
                'name_out_img': self.name_out_img,
                'n_jobs': self.ncpu,
                'ssp_code': self.ssp_code, # Pass ssp_code to the run module for FITS header
                'igm_type': self.igm_type,
                'dust_index_bc': self.dust_index_bc,
                'dust_index': self.dust_index,
                't_esc': self.t_esc,
                'dust_eta': self.dust_eta,
                'scale_dust_redshift': self.scale_dust_redshift,
                'cosmo_str': self.cosmo_str,
                'dust_method': self.dust_method,
                'av_sfrden_relation': self.av_sfrden_relation,
                'dust_law': self.dust_law,
                'bump_amp': self.bump_amp,
                'bump_dwave': self.bump_dwave,
                'salim_a0': self.salim_a0,
                'salim_a1': self.salim_a1,
                'salim_a2': self.salim_a2,
                'salim_a3': self.salim_a3,
                'salim_RV': self.salim_RV,
                'salim_B': self.salim_B,
                'initdim_kpc': self.initdim_kpc,
                'initdim_mass_fraction': self.initdim_mass_fraction,
                'ssp_filepath': self.ssp_filepath, 
                'ssp_interpolation_method': self.ssp_interpolation_method, 
                'output_pixel_spectra': self.output_pixel_spectra, 
                'rest_wave_min': self.rest_wave_min, 
                'rest_wave_max': self.rest_wave_max,
                'rest_delta_wave': self.rest_delta_wave,
                'max_dist_neb': self.max_dist_neb,
                'log_xi_ion': self.log_xi_ion,
                'epsilon': self.epsilon
            }
            
            # Merge SSP-specific parameters with common parameters
            all_params = {**common_params, **ssp_params}

            generate_images_func(**all_params)
            
        except Exception as e:
            print(f"\nError during galaxy image synthesis: {e}")
            import traceback
            traceback.print_exc()