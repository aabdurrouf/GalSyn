import os, sys 
import numpy as np
from astropy.io import fits 
from .imgutils import *
from .utils import *

baseUrl_tng = 'https://www.tng-project.org/api/'
headers = {}

# Particle types and fields needed by make_sim_file_from_tng_data. Skipping dark
# matter and black holes (and unused fields) greatly reduces the size of the
# download and avoids server-side 504 time-outs for massive subhalos.
CUTOUT_PARAMS_STARS_GAS = {
    "gas": "Coordinates,Masses,Velocities,GFM_Metallicity,StarFormationRate,InternalEnergy,ElectronAbundance",
    "stars": "Coordinates,Masses,Velocities,GFM_InitialMass,GFM_StellarFormationTime,GFM_Metallicity",
}

# Black hole (PartType5) fields needed by the AGN module. Added to the request only
# when `include_bh=True` is passed to the cutout download functions.
CUTOUT_PARAMS_BH = {
    "bhs": "Coordinates,Velocities,BH_Mass,BH_Mdot,BH_MdotEddington,BH_MdotBondi,BH_Density,BH_Hsml,ParticleIDs",
}
CUTOUT_PARAMS_STARS_GAS_BH = {**CUTOUT_PARAMS_STARS_GAS, **CUTOUT_PARAMS_BH}

# TNG black hole sub-grid model: radiative efficiency used in L = eps_r * Mdot * c^2
# and in the Eddington accretion rate (Weinberger et al. 2017).
TNG_BH_RADIATIVE_EFFICIENCY = 0.2

# TNG code time unit is (kpc/h)/(km/s) = 0.978 Gyr/h, so a mass rate in
# (1e10 Msun/h)/(0.978 Gyr/h) converts to Msun/yr with this factor (h cancels).
TNG_MDOT_TO_MSUN_PER_YR = 1e+10 / (3.085678e+16 / 3.15576e+7)

# Default black-hole fields for appending BH data to an existing sim file
# (see append_tng_particles).
CUTOUT_PARAMS_BHS = CUTOUT_PARAMS_BH

# Maps the TNG API particle-type query keys to their HDF5 group names.
PARTTYPE_GROUP = {
    "gas": "PartType0",
    "dm": "PartType1",
    "tracers": "PartType3",
    "stars": "PartType4",
    "bhs": "PartType5",
}

def get(path, params=None, api_key=None, max_retries=8, out_dir=".", max_wait=180, filename=None):
    """
    Handles TNG API requests for JSON metadata and HDF5 cutouts.

    Downloads are streamed to a temporary file in `out_dir` and atomically renamed
    on success. Failed requests (including 504 time-outs) are retried with
    exponential back-off. `filename`, if given, overrides the name suggested by the
    server; this is required when several requests for the same subhalo are made
    into one directory, since the server suggests the same name for all of them.
    If `api_key` is None, the module-level `headers` is used.
    """
    import time
    import requests

    hdrs = {"api-key": api_key} if api_key is not None else headers

    for attempt in range(max_retries):
        try:
            r = requests.get(path, params=params, headers=hdrs, stream=True, timeout=(15, 300))
            r.raise_for_status()

            if "json" in r.headers.get("content-type", "").lower():
                return r.json()

            dest = filename
            disp = r.headers.get("content-disposition", "")
            if not dest and "filename=" in disp:
                dest = disp.split("filename=")[1].strip('" \t')

            if not dest:
                return r

            final_path = os.path.join(out_dir, dest)
            part_path = f"{final_path}.tmp_{os.getpid()}"
            with open(part_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
            os.replace(part_path, final_path)
            return final_path

        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                break
            wait = min(5 * (2 ** attempt), max_wait)
            print(f"[Retry {attempt+1}/{max_retries}] Failed for {path}: {e}. Retrying in {wait}s...")
            time.sleep(wait)

    raise RuntimeError(f"Failed to fetch data from {path} after {max_retries} attempts.")

def _merge_particle_cutouts(file_paths_by_ptype, target_path):
    """
    Merges single-particle-type cutout files into one HDF5 file at `target_path`,
    each under its normal PartTypeN group. Particle types absent from the subhalo
    (e.g. gas in a gas-free galaxy) are skipped with a note.
    """
    import h5py

    with h5py.File(target_path, "w") as fout:
        for ptype, path in file_paths_by_ptype.items():
            group_name = PARTTYPE_GROUP[ptype]
            with h5py.File(path, "r") as fin:
                if group_name in fin:
                    fin.copy(fin[group_name], fout, name=group_name)
                else:
                    print(f"Note: no {group_name} ({ptype}) data found for this subhalo.")

def get_tng_snaps_info(sim='TNG50-1', api_key="api-key"):
    """
    Retrieves metadata for all snapshots of a given TNG simulation.

    Args:
        sim (str): The name of the TNG simulation (e.g., 'TNG50-1').
        api_key (str): Your personal TNG API key.

    Returns:
        list: A list of dictionaries, each containing information for a snapshot.
    """
    global headers
    headers = {"api-key":api_key}
    r = get(baseUrl_tng)
    names = [sim['name'] for sim in r['simulations']]
    sim_info = get( r['simulations'][names.index(sim)]['url'])
    snaps = get(sim_info['snapshots'])
    return snaps

def get_snap_z(snap_number, sim='TNG50-1', snaps_info=None, api_key="api-key"):
    """
    Gets the redshift for a single snapshot number.

    Args:
        snap_number (int): The snapshot number.
        sim (str): The name of the TNG simulation.
        snaps_info (list, optional): Pre-fetched snapshot info to avoid a new API call.
        api_key (str): Your TNG API key, used if snaps_info is not provided.

    Returns:
        float: The redshift of the specified snapshot.
    """
    if snaps_info is None:
        snaps_info = get_tng_snaps_info(sim, api_key=api_key)
    return snaps_info[int(snap_number)]['redshift']

def get_snap_z_batch(snap_numbers, sim='TNG50-1', snaps_info=None, api_key="api-key"):
    """
    Gets the redshifts for a list of snapshot numbers.

    Args:
        snap_numbers (list of int): A list of snapshot numbers.
        sim (str): The name of the TNG simulation.
        snaps_info (list, optional): Pre-fetched snapshot info to avoid new API calls.
        api_key (str): Your TNG API key, used if snaps_info is not provided.

    Returns:
        np.ndarray: An array of redshifts corresponding to the input snapshots.
    """
    if snaps_info is None:
        snaps_info = get_tng_snaps_info(sim, api_key=api_key)

    snap_z = []
    for ii in snap_numbers:
        snap_z.append(snaps_info[ii]['redshift'])
 
    return np.asarray(snap_z)

def get_num_subhalos(snap_number, sim='TNG50-1', snaps_info=None, api_key="api-key"):
    """
    Gets the total number of subhalos in a specific snapshot.

    Args:
        snap_number (int): The snapshot number.
        sim (str): The name of the TNG simulation.
        snaps_info (list, optional): Pre-fetched snapshot info to avoid a new API call.
        api_key (str): Your TNG API key, used if snaps_info is not provided.

    Returns:
        int: The number of subhalos.
    """
    if snaps_info is None:
        snaps_info = get_tng_snaps_info(sim, api_key=api_key)
    return snaps_info[int(snap_number)]['num_groups_subfind']

def cosmic_times_snapshots(sim='TNG50-1',snaps_info=None, cosmo='Planck18', api_key="api-key"):
    """
    Calculates the age of the universe (cosmic time) for all 100 snapshots.

    Args:
        sim (str): The name of the TNG simulation.
        snaps_info (list, optional): Pre-fetched snapshot info.
        cosmo (str): The cosmological model for age calculation.
        api_key (str): Your TNG API key.

    Returns:
        np.ndarray: An array of cosmic times in Gyr for each snapshot from 0 to 99.
    """
    if snaps_info is None:
        snaps_info = get_tng_snaps_info(sim, api_key=api_key)

    nsnaps = 100
    cosmic_times = np.zeros(nsnaps)
    for ii in range(nsnaps):
        snap_z = get_snap_z(ii, sim=sim, snaps_info=snaps_info, api_key=api_key)
        cosmic_times[ii] = cosmo.age(snap_z).value

    return cosmic_times

def cosmic_times_of_snapshots(snaps, sim='TNG50-1', snaps_info=None, cosmo='Planck18', api_key="api-key"):
    """
    Calculates the age of the universe (cosmic time) for a specific list of snapshots.

    Args:
        snaps (list of int): A list of snapshot numbers.
        sim (str): The name of the TNG simulation.
        snaps_info (list, optional): Pre-fetched snapshot info.
        cosmo (str): The cosmological model for age calculation.
        api_key (str): Your TNG API key.

    Returns:
        np.ndarray: An array of cosmic times in Gyr for the specified snapshots.
    """
    if snaps_info is None:
        snaps_info = get_tng_snaps_info(sim, api_key=api_key)

    cosmic_times = []
    for ii in snaps:
        snap_z = get_snap_z(ii, sim=sim, snaps_info=snaps_info, api_key=api_key)
        cosmic_times.append(cosmo.age(snap_z).value)

    return np.asarray(cosmic_times)

def _download_cutout(cutout_url, name, tag, api_key, params, split_requests):
    """
    Shared download logic: fetches `cutout_url` to `name`, optionally one particle
    type per request (merged locally). `tag` labels temporary files.
    """
    out_dir = os.path.dirname(name) or "."
    os.makedirs(out_dir, exist_ok=True)

    if split_requests and params and len(params) > 1:
        temp_paths = {}
        try:
            for ptype, fields in params.items():
                print(f"Fetching {ptype} particles for {tag}...")
                temp_paths[ptype] = get(cutout_url, params={ptype: fields}, api_key=api_key,
                                        out_dir=out_dir,
                                        filename=f"_split_{ptype}_{tag}_{os.getpid()}.hdf5")
            _merge_particle_cutouts(temp_paths, name)
        finally:
            for path in temp_paths.values():
                if path and os.path.exists(path):
                    os.remove(path)
        return name

    tmp = get(cutout_url, params=params, api_key=api_key, out_dir=out_dir,
              filename=f"_tmp_{tag}_{os.getpid()}.hdf5")
    os.replace(tmp, name)
    return name

def download_cutout_subhalo_hdf5(snap_number, subhalo_id, api_key="api-key", sim='TNG50-1',
                                 params=CUTOUT_PARAMS_STARS_GAS, name=None, split_requests=True, include_bh=False):
    """
    Downloads the HDF5 data cutout for a specific subhalo.

    By default only the star and gas particles, and only the fields required by
    `make_sim_file_from_tng_data`, are requested (see CUTOUT_PARAMS_STARS_GAS). This
    keeps the download small and avoids time-outs for massive galaxies.

    Args:
        snap_number (int): The snapshot number.
        subhalo_id (int): The ID of the target subhalo.
        api_key (str): Your TNG API key.
        sim (str): The name of the TNG simulation.
        params (dict, optional): Particle-type -> comma-separated fields (or 'all'),
                                 e.g., {'gas':'Coordinates,Masses', 'stars':'all'}.
                                 Pass None to download the full cutout.
        name (str, optional): Desired output name.
        split_requests (bool): If True and `params` has several particle types, each
                               type is requested separately and merged locally,
                               which lowers the load on the server per request.
        include_bh (bool): If True, black hole particles with the fields in
                           CUTOUT_PARAMS_BH are added to the request (needed for AGN modeling).

    Returns:
        str: The filename of the downloaded HDF5 file.
    """
    snap_number, subhalo_id = int(snap_number), int(subhalo_id)
    if include_bh and params is not None:
        params = {**params, **CUTOUT_PARAMS_BH}
    url = f"{baseUrl_tng}{sim}/snapshots/{snap_number}/subhalos/{subhalo_id}/"
    sub = get(url, api_key=api_key)
    cutout_url = sub['cutouts']['subhalo']

    if name is None:
        name = f'cutout_shalo_{snap_number}_{subhalo_id}.hdf5'
    return _download_cutout(cutout_url, name, f"{snap_number}_{subhalo_id}", api_key, params, split_requests)

def download_cutout_parent_halo_hdf5(snap_number, subhalo_id, api_key="api-key", sim='TNG50-1',
                                     params=CUTOUT_PARAMS_STARS_GAS, name=None, split_requests=True, include_bh=False):
    """
    Downloads the HDF5 data cutout for the parent halo of a specified subhalo.

    Parent halos are much larger than subhalos, so by default only star and gas
    particles with the fields in CUTOUT_PARAMS_STARS_GAS are requested, one particle
    type per request (merged locally), with retries on time-outs.

    Args:
        snap_number (int): The snapshot number of the subhalo.
        subhalo_id (int): The ID of the target subhalo.
        api_key (str): Your TNG API key.
        sim (str): The name of the TNG simulation.
        params (dict, optional): Particle-type -> comma-separated fields (or 'all').
                                 Pass None to download the full cutout.
        name (str, optional): Desired output name.
        split_requests (bool): Request each particle type separately and merge locally.
        include_bh (bool): If True, also request black hole particles (CUTOUT_PARAMS_BH).

    Returns:
        str: The filename of the downloaded HDF5 file.
    """
    snap_number, subhalo_id = int(snap_number), int(subhalo_id)
    if include_bh and params is not None:
        params = {**params, **CUTOUT_PARAMS_BH}
    url = f"{baseUrl_tng}{sim}/snapshots/{snap_number}/subhalos/{subhalo_id}/"
    sub = get(url, api_key=api_key)
    if name is None:
        name = f'cutout_phalo_{snap_number}_{subhalo_id}.hdf5'
    return _download_cutout(sub['cutouts']['parent_halo'], name, f"phalo_{snap_number}_{subhalo_id}",
                            api_key, params, split_requests)

def get_basic_subhalo_properties(snap_number, subhalo_id, api_key="api-key", sim='TNG50-1', params=None):
    """
    Fetches basic properties (metadata) for a specific subhalo.

    This returns a JSON object with information like mass, position, etc.,
    without downloading the full particle data cutout.

    Args:
        snap_number (int): The snapshot number.
        subhalo_id (int): The ID of the target subhalo.
        api_key (str): Your TNG API key.
        sim (str): The name of the TNG simulation.

    Returns:
        dict: A dictionary containing the subhalo's properties.
    """
    global headers
    headers = {"api-key":api_key}
    url = "http://www.tng-project.org/api/" + sim + "/snapshots/" + str(int(snap_number)) + "/subhalos/" + str(int(subhalo_id))
    sub = get(url, params=params)
    return sub

TNG_BOX_SIZE_CKPC_H = {'TNG50': 35000.0, 'TNG100': 75000.0, 'TNG300': 205000.0}   # comoving box sizes [ckpc/h] (TNG50-x, TNG100-x, TNG300-x)


def unwrap_periodic(coords_list, box_kpc, ref=None, masses=None):
    """
    Minimum-image unwrapping of periodic-box coordinates : every coordinate is moved by whole box lengths to lie within
    box_kpc/2 of `ref` along each axis. `ref` defaults to the mass-weighted circular mean of coords_list[0] (weights `masses`). Coordinates of a
    galaxy that does not straddle the box edge are returned unchanged (bit for bit). Returns the list of unwrapped arrays and the reference point.
    """
    if ref is None:
        c0 = np.asarray(coords_list[0], dtype=float); w = np.ones(len(c0)) if masses is None else np.asarray(masses, dtype=float)
        ang = 2.0 * np.pi * c0 / box_kpc
        ref = (np.arctan2((w[:, None] * np.sin(ang)).sum(0), (w[:, None] * np.cos(ang)).sum(0)) % (2.0 * np.pi)) * box_kpc / (2.0 * np.pi)
    ref = np.asarray(ref, dtype=float)
    out = []
    for c in coords_list:
        c = np.asarray(c, dtype=float)
        out.append(c - box_kpc * np.round((c - ref) / box_kpc))
    return out, ref


def make_sim_file_from_tng_data(input_hdf5, z, cosmo_h=0.6774, XH=0.76, output_hdf5='sim_file_tng.hdf5', include_bh=True, box_size=None, sim=None):
    """
    Converts a raw TNG cutout into a standardized HDF5 file for analysis.

    This function extracts star and gas particle data, converts units from
    TNG-specific conventions to physical units (e.g., kpc, Msun), calculates
    additional properties like gas temperature, and saves the result to a
    new HDF5 file. If the cutout contains black hole particles (PartType5) and
    `include_bh` is True, they are written to a 'bh' group (see `read_tng_bh_particles`).

    Args:
        input_hdf5 (str): Path to the raw TNG cutout HDF5 file to process.
        z (float): The redshift of the snapshot.
        cosmo_h (float): The dimensionless Hubble parameter 'h'.
        XH (float): The primordial mass fraction of hydrogen.
        output_hdf5 (str): The path for the new, processed HDF5 file.
        include_bh (bool): If True, black hole particles are converted and stored.
        box_size (float, optional): comoving box size [ckpc/h] for unwrapping periodic coordinates; if None, the cutout's Header attribute
            'BoxSize' is used when present, else TNG_BOX_SIZE_CKPC_H[sim] when `sim` ('TNG50-1', 'TNG100-1', ...) is given. Without any of these the
            coordinates are written as in the cutout (a warning is printed if the particles span more than 10 Mpc). Unwrapping:
            minimum image around the most massive BH, or the mass-weighted circular mean of the stars if there is no BH
            (`unwrap_periodic`); galaxies that do not straddle the box edge are unchanged.
        sim (str, optional): simulation name, used only to look up the box size.

    Returns:
        None
    """
    
    import h5py

    f = h5py.File(input_hdf5,'r')

    # get star particles data
    stars_init_mass = f['PartType4']['GFM_InitialMass'][:] * 1e+10 / cosmo_h
    stars_form_a = f['PartType4']['GFM_StellarFormationTime'][:]
    stars_form_z = (1.0/stars_form_a) - 1.0
    stars_mass = f['PartType4']['Masses'][:] * 1e+10 / cosmo_h
    stars_zmet = f['PartType4']['GFM_Metallicity'][:]
    snap_a = 1.0/(1.0 + z)
    stars_coords = f['PartType4']['Coordinates'][:] * snap_a / cosmo_h  # in kpc
    stars_vel = f['PartType4']['Velocities'][:] * np.sqrt(snap_a)  # peculiar velocities in km/s

    idx = np.where(stars_form_a>0)[0]
    stars_init_mass = stars_init_mass[idx]
    stars_form_z = stars_form_z[idx]
    stars_mass = stars_mass[idx]
    stars_zmet = stars_zmet[idx]
    stars_coords = stars_coords[idx,:]
    stars_vel = stars_vel[idx,:]

    # get gas particles data
    if 'PartType0' in f:
        gas_mass = f['PartType0']['Masses'][:] * 1e+10 / cosmo_h
        gas_zmet = f['PartType0']['GFM_Metallicity'][:]
        gas_sfr_inst = f['PartType0']['StarFormationRate'][:]   # in Msun/yr
        u = f['PartType0']['InternalEnergy'][:]
        Xe = f['PartType0']['ElectronAbundance'][:]
        gamma = 5.0/3.0
        KB = 1.3807e-16
        mp = 1.6726e-24
        mu = (4*mp)/(1 + (3*XH) + (4*XH*Xe))
        gas_temp = (gamma-1.0)*(u/KB)*mu*1e+10
        gas_coords = f['PartType0']['Coordinates'][:] * snap_a / cosmo_h   # in kpc
        gas_vel = f['PartType0']['Velocities'][:] * np.sqrt(snap_a)   # peculiar velocity in km/s
        gas_mass_H = gas_mass * XH

    else:
        gas_mass = [0]
        gas_zmet = [0]
        gas_sfr_inst = [0]
        gas_temp = [0]
        gas_coords = np.zeros((1,3))
        gas_vel = np.zeros((1,3))
        gas_mass_H = [0]
    
    # get black hole particles data (absent in many low-mass subhalos)
    bh = read_tng_bh_particles(f, z, cosmo_h=cosmo_h) if include_bh else None

    # periodic box: unwrap particles of a subhalo that straddles the box edge 
    if box_size is None and 'Header' in f and 'BoxSize' in f['Header'].attrs:
        box_size = float(f['Header'].attrs['BoxSize'])
    if box_size is None and sim is not None:
        box_size = next((v for k, v in TNG_BOX_SIZE_CKPC_H.items() if str(sim).upper().startswith(k.upper() + '-') or str(sim).upper() == k.upper()), None)
    f.close()
    if box_size is not None:
        box_kpc = float(box_size) * snap_a / cosmo_h
        ref = bh['coords'][int(np.argmax(bh['mass']))] if (bh is not None and len(bh['mass']) > 0) else None
        groups = [stars_coords, gas_coords] + ([bh['coords']] if bh is not None else [])
        new, _ = unwrap_periodic(groups, box_kpc, ref=ref, masses=stars_mass if ref is None else None)
        stars_coords, gas_coords = new[0], new[1]
        if bh is not None: bh['coords'] = new[2]
    else:
        ext = max(np.ptp(stars_coords, axis=0).max() if len(stars_coords) else 0.0, np.ptp(np.asarray(gas_coords), axis=0).max())
        if ext > 1.0e4:
            print('make_sim_file_from_tng_data: particles span %.0f kpc: the subhalo probably straddles the periodic box edge; pass box_size or sim '
                  'to unwrap the coordinates.' % ext)

    bh_attrs = {'radiative_efficiency': TNG_BH_RADIATIVE_EFFICIENCY, 'source_sim': 'TNG'} if bh is not None else None
    create_hdf5_file(output_hdf5, stars_init_mass, stars_form_z, stars_mass, stars_zmet, stars_coords,
                    stars_vel, gas_mass, gas_zmet, gas_sfr_inst, gas_temp, gas_coords, gas_vel, gas_mass_H,
                    bh=bh, bh_attrs=bh_attrs)

def read_tng_bh_particles(f, z, cosmo_h=0.6774):
    """
    Reads black hole particles from an open TNG cutout and converts them to physical units.

    Args:
        f (h5py.File): Open TNG cutout file.
        z (float): The redshift of the snapshot.
        cosmo_h (float): The dimensionless Hubble parameter 'h'.

    Returns:
        dict or None: Arrays 'mass' [Msun], 'mdot' and 'mdot_edd' [Msun/yr], 'coords' [kpc],
                      'vel' [km/s], 'hsml' [kpc], and, when present in the cutout,
                      'mdot_bondi' [Msun/yr], 'density' [Msun/kpc^3] and 'id'.
                      None if the cutout has no black holes.
    """
    if 'PartType5' not in f or 'BH_Mass' not in f['PartType5']:
        return None

    snap_a = 1.0/(1.0 + z)
    g = f['PartType5']
    bh = {
        'mass': g['BH_Mass'][:] * 1e+10 / cosmo_h,
        'mdot': g['BH_Mdot'][:] * TNG_MDOT_TO_MSUN_PER_YR,
        'mdot_edd': g['BH_MdotEddington'][:] * TNG_MDOT_TO_MSUN_PER_YR,
        'coords': g['Coordinates'][:] * snap_a / cosmo_h,   # in kpc
        'vel': g['Velocities'][:] * np.sqrt(snap_a),        # peculiar velocities in km/s
        'hsml': g['BH_Hsml'][:] * snap_a / cosmo_h,         # in kpc
    }
    if 'BH_MdotBondi' in g:
        bh['mdot_bondi'] = g['BH_MdotBondi'][:] * TNG_MDOT_TO_MSUN_PER_YR
    if 'BH_Density' in g:
        bh['density'] = g['BH_Density'][:] * 1e+10 * cosmo_h**2 / snap_a**3   # in Msun/kpc^3
    if 'ParticleIDs' in g:
        bh['id'] = g['ParticleIDs'][:]
    return bh


# Group names used in the standardized simulation file for each particle type.
SIM_FILE_GROUP = {
    "gas": "gas",
    "dm": "dm",
    "tracers": "tracer",
    "stars": "star",
    "bhs": "bh",
}

# Standardized names and unit conversions for common TNG fields. Each conversion is
# a function of (data, a, h) returning physical units. Fields not listed here are
# stored under their TNG name in TNG code units (see the 'units' attribute).
TNG_FIELD_CONVERSIONS = {
    "Coordinates": ("coords", lambda d, a, h: d * a / h, "kpc"),
    "Velocities": ("vel", lambda d, a, h: d * np.sqrt(a), "km/s"),
    "Masses": ("mass", lambda d, a, h: d * 1e+10 / h, "Msun"),
    "GFM_InitialMass": ("init_mass", lambda d, a, h: d * 1e+10 / h, "Msun"),
    "GFM_Metallicity": ("zmet", lambda d, a, h: d, "mass fraction"),
    "StarFormationRate": ("sfr_inst", lambda d, a, h: d, "Msun/yr"),
    "GFM_StellarFormationTime": ("form_z", lambda d, a, h: (1.0 / d) - 1.0, "redshift"),
    "Density": ("density", lambda d, a, h: d * 1e+10 * h * h / (a ** 3), "Msun/kpc^3"),
    "SubfindHsml": ("hsml", lambda d, a, h: d * a / h, "kpc"),
    "StellarHsml": ("hsml", lambda d, a, h: d * a / h, "kpc"),
    "ParticleIDs": ("ids", lambda d, a, h: d, ""),
}

# Black hole fields follow the 'bh' group layout of make_sim_file_from_tng_data
# (see read_tng_bh_particles), which is what the AGN module reads.
TNG_BH_FIELD_CONVERSIONS = {
    "BH_Mass": ("mass", lambda d, a, h: d * 1e+10 / h, "Msun"),
    "BH_Mdot": ("mdot", lambda d, a, h: d * TNG_MDOT_TO_MSUN_PER_YR, "Msun/yr"),
    "BH_MdotEddington": ("mdot_edd", lambda d, a, h: d * TNG_MDOT_TO_MSUN_PER_YR, "Msun/yr"),
    "BH_MdotBondi": ("mdot_bondi", lambda d, a, h: d * TNG_MDOT_TO_MSUN_PER_YR, "Msun/yr"),
    "BH_Density": ("density", lambda d, a, h: d * 1e+10 * h * h / (a ** 3), "Msun/kpc^3"),
    "BH_Hsml": ("hsml", lambda d, a, h: d * a / h, "kpc"),
    "ParticleIDs": ("id", lambda d, a, h: d, ""),
}

def _normalize_params(params):
    """Returns {ptype: [field, ...] or 'all'} from a TNG API-style params dict."""
    out = {}
    for ptype, fields in params.items():
        if ptype not in PARTTYPE_GROUP:
            raise ValueError(f"Unknown particle type '{ptype}'. Use one of {list(PARTTYPE_GROUP)}.")
        if isinstance(fields, str):
            out[ptype] = 'all' if fields.strip() == 'all' else [x.strip() for x in fields.split(',') if x.strip()]
        else:
            out[ptype] = list(fields)
    return out

def _missing_cutout_params(cutout_file, params):
    """
    Compares `params` against the datasets already in `cutout_file` and returns an
    API-style params dict with only the fields that still need to be downloaded.
    """
    import h5py

    params = _normalize_params(params)
    missing = {}
    exists = os.path.exists(cutout_file)
    with (h5py.File(cutout_file, 'r') if exists else _NullContext()) as f:
        for ptype, fields in params.items():
            group_name = PARTTYPE_GROUP[ptype]
            have = set(f[group_name].keys()) if (f is not None and group_name in f) else set()
            if fields == 'all':
                # The full list of fields is only known to the server.
                missing[ptype] = 'all'
                continue
            need = [x for x in fields if x not in have]
            if need:
                missing[ptype] = ",".join(need)
    return missing

class _NullContext:
    def __enter__(self):
        return None
    def __exit__(self, *args):
        return False

def _add_datasets_to_cutout(new_file, cutout_file):
    """
    Copies the PartTypeN datasets of `new_file` that are not yet in `cutout_file`
    into it. Particle counts of a type already present must agree, since the TNG
    API returns the particles of a given cutout in a fixed order.
    """
    import h5py

    added = {}
    with h5py.File(new_file, 'r') as fin, h5py.File(cutout_file, 'a') as fout:
        for group_name in fin:
            if not group_name.startswith('PartType'):
                if group_name not in fout:
                    fin.copy(fin[group_name], fout, name=group_name)
                continue
            gin = fin[group_name]
            if group_name in fout:
                gout = fout[group_name]
                ref = next((k for k in gout if isinstance(gout[k], h5py.Dataset)), None)
                if ref is not None:
                    n_old = gout[ref].shape[0]
                    for key in gin:
                        if gin[key].shape[0] != n_old:
                            raise ValueError(f"{group_name}/{key} has {gin[key].shape[0]} particles but "
                                             f"{cutout_file} has {n_old}; refusing to mix cutouts.")
            else:
                gout = fout.create_group(group_name)
            for key in gin:
                if key not in gout:
                    gin.copy(gin[key], gout, name=key)
                    added.setdefault(group_name, []).append(key)
    return added

def append_particles_to_cutout(cutout_file, snap_number, subhalo_id, params, api_key="api-key",
                               sim='TNG50-1', halo='subhalo'):
    """
    Adds particle fields/types to an existing TNG cutout file, downloading only the
    fields that are not in it yet (one request per particle type).

    Args:
        cutout_file (str): Path to the cutout HDF5 file. Created if it does not exist.
        snap_number (int): The snapshot number.
        subhalo_id (int): The ID of the target subhalo.
        params (dict): Particle-type -> comma-separated fields (or 'all'),
                       e.g., {'gas': 'Density,NeutralHydrogenAbundance', 'dm': 'Coordinates'}.
        api_key (str): Your TNG API key.
        sim (str): The name of the TNG simulation.
        halo (str): 'subhalo' or 'parent_halo', matching how `cutout_file` was made.

    Returns:
        dict: PartTypeN group -> list of fields that were added.
    """
    missing = _missing_cutout_params(cutout_file, params)
    if not missing:
        print(f"All requested fields are already in {cutout_file}; nothing to download.")
        return {}

    snap_number, subhalo_id = int(snap_number), int(subhalo_id)
    url = f"{baseUrl_tng}{sim}/snapshots/{snap_number}/subhalos/{subhalo_id}/"
    sub = get(url, api_key=api_key)
    cutout_url = sub['cutouts'][halo]

    out_dir = os.path.dirname(cutout_file) or "."
    os.makedirs(out_dir, exist_ok=True)
    added = {}
    for ptype, fields in missing.items():
        print(f"Fetching {ptype} fields [{fields}] for {snap_number}_{subhalo_id}...")
        tmp = get(cutout_url, params={ptype: fields}, api_key=api_key, out_dir=out_dir,
                  filename=f"_append_{ptype}_{snap_number}_{subhalo_id}_{os.getpid()}.hdf5")
        try:
            group_name = PARTTYPE_GROUP[ptype]
            import h5py
            with h5py.File(tmp, 'r') as ft:
                if group_name not in ft:
                    print(f"Note: no {group_name} ({ptype}) data found for this subhalo.")
            for g, keys in _add_datasets_to_cutout(tmp, cutout_file).items():
                added.setdefault(g, []).extend(keys)
        finally:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
    return added

def append_particles_to_sim_file(input_hdf5, z, sim_file, params, cosmo_h=0.6774, field_names=None,
                                 overwrite=False):
    """
    Appends particle fields/types from a TNG cutout to an existing standardized
    simulation file (made by `make_sim_file_from_tng_data`), without rebuilding it.

    Common fields are renamed and converted to physical units following
    TNG_FIELD_CONVERSIONS (e.g., 'Coordinates' -> 'coords' in kpc). Other fields are
    stored under their TNG name in TNG code units; the 'units' attribute of each new
    dataset records which. Star fields use the same selection as the standardized
    file (GFM_StellarFormationTime > 0, i.e. wind particles excluded). New particle
    types (e.g., 'dm', 'bhs') get their own group ('dm', 'bh', ...).

    Args:
        input_hdf5 (str): Path to the TNG cutout file holding the fields.
        z (float): The redshift of the snapshot.
        sim_file (str): Path to the existing standardized simulation file.
        params (dict): Particle-type -> comma-separated fields (or 'all') to append.
        cosmo_h (float): The dimensionless Hubble parameter 'h'.
        field_names (dict, optional): {(ptype, TNG field): name} to override the
                                      dataset name used in `sim_file`.
        overwrite (bool): Replace datasets that already exist in `sim_file`.

    Returns:
        dict: sim-file group -> list of datasets that were written.
    """
    import h5py

    params = _normalize_params(params)
    field_names = field_names or {}
    snap_a = 1.0 / (1.0 + z)
    written = {}

    with h5py.File(input_hdf5, 'r') as fin, h5py.File(sim_file, 'a') as fout:
        for ptype, fields in params.items():
            part_group = PARTTYPE_GROUP[ptype]
            sim_group = SIM_FILE_GROUP[ptype]
            gin = fin[part_group] if part_group in fin else None
            if fields == 'all':
                fields = list(gin.keys()) if gin is not None else []

            idx = None
            if ptype == 'stars' and gin is not None:
                if 'GFM_StellarFormationTime' not in gin:
                    raise KeyError(f"{input_hdf5} lacks PartType4/GFM_StellarFormationTime, which is "
                                   "needed to select the same star particles as in the sim file.")
                idx = np.where(gin['GFM_StellarFormationTime'][:] > 0)[0]

            gout = fout.require_group(sim_group)
            if ptype == 'bhs':
                if 'radiative_efficiency' not in gout.attrs:
                    gout.attrs['radiative_efficiency'] = TNG_BH_RADIATIVE_EFFICIENCY
                if 'source_sim' not in gout.attrs:
                    gout.attrs['source_sim'] = 'TNG'
            for field in fields:
                dm_mass = (ptype == 'dm' and field == 'Masses' and 'Header' in fin
                           and 'MassTable' in fin['Header'].attrs)
                if gin is not None and field not in gin and not dm_mass:
                    raise KeyError(f"{part_group}/{field} is not in {input_hdf5}. "
                                   "Fetch it first with append_particles_to_cutout.")
                conv = (TNG_BH_FIELD_CONVERSIONS.get(field) if ptype == 'bhs' else None) or TNG_FIELD_CONVERSIONS.get(field)
                name = field_names.get((ptype, field), conv[0] if conv else field)

                if gin is None:
                    # Particle type absent from the subhalo: same placeholder as make_sim_file_from_tng_data.
                    data = np.zeros((1, 3)) if field in ('Coordinates', 'Velocities') else np.zeros(1)
                    units = ""
                    print(f"Note: no {part_group} ({ptype}) in {input_hdf5}; writing placeholder {sim_group}/{name}.")
                else:
                    if field == 'Masses' and ptype == 'dm' and field not in gin:
                        # DM particles share one mass, stored in the header's MassTable.
                        n = next(gin[k].shape[0] for k in gin)
                        data = np.full(n, fin['Header'].attrs['MassTable'][1])
                    else:
                        data = gin[field][:]
                    if idx is not None:
                        data = data[idx]
                    if conv:
                        data, units = conv[1](data, snap_a, cosmo_h), conv[2]
                    else:
                        units = "TNG code units"

                    ref = next((k for k in gout if isinstance(gout[k], h5py.Dataset) and k != name), None)
                    if ref is not None and gout[ref].shape[0] > 1 and gout[ref].shape[0] != data.shape[0]:
                        raise ValueError(f"{sim_group}/{name} would have {data.shape[0]} particles but "
                                         f"{sim_group}/{ref} in {sim_file} has {gout[ref].shape[0]}.")

                if name in gout:
                    if not overwrite:
                        print(f"Skipping {sim_group}/{name}: already in {sim_file} (use overwrite=True).")
                        continue
                    del gout[name]
                ds = gout.create_dataset(name, data=data, compression="gzip")
                ds.attrs['units'] = units
                ds.attrs['tng_field'] = field
                written.setdefault(sim_group, []).append(name)

    print(f"Appended to '{sim_file}': {written}")
    return written

def append_tng_particles(sim_file, snap_number, subhalo_id, z, params=CUTOUT_PARAMS_BHS, api_key="api-key",
                         cutout_file=None, sim='TNG50-1', halo='subhalo', cosmo_h=0.6774,
                         field_names=None, overwrite=False):
    """
    Adds new particle fields/types to an existing standardized simulation file.

    Only the requested fields are downloaded (not the full cutout), e.g. to add
    black holes to sim files that were made with stars and gas only. If
    `cutout_file` is given, fields already in it are not downloaded again and the
    new ones are added to it; otherwise the download goes to a temporary file that
    is removed afterwards.

    Args:
        sim_file (str): Existing standardized simulation file.
        snap_number (int), subhalo_id (int): Identify the subhalo.
        z (float): The redshift of the snapshot.
        params (dict): Particle-type -> comma-separated fields (or 'all') to add,
                       e.g., {'bhs': 'Coordinates,BH_Mass'} or {'gas': 'Density'}.
                       Defaults to CUTOUT_PARAMS_BHS.
        api_key (str): Your TNG API key.
        cutout_file (str, optional): A local cutout to reuse and extend.
        sim (str), halo (str): As in `append_particles_to_cutout`.
        cosmo_h, field_names, overwrite: As in `append_particles_to_sim_file`.

    Returns:
        dict: sim-file group -> list of datasets that were written.
    """
    fetch = dict(_normalize_params(params))
    # Star fields need the formation time to apply the same selection as the sim file.
    if 'stars' in fetch and fetch['stars'] != 'all' and 'GFM_StellarFormationTime' not in fetch['stars']:
        fetch['stars'] = fetch['stars'] + ['GFM_StellarFormationTime']
    # DM particles have no 'Masses' field; their mass comes from the header's MassTable.
    if 'dm' in fetch and fetch['dm'] != 'all':
        fetch['dm'] = [x for x in fetch['dm'] if x != 'Masses'] or ['Coordinates']
    fetch = {k: (v if v == 'all' else ",".join(v)) for k, v in fetch.items()}

    keep = cutout_file is not None
    if not keep:
        cutout_file = os.path.join(os.path.dirname(sim_file) or ".",
                                   f"_append_cutout_{int(snap_number)}_{int(subhalo_id)}_{os.getpid()}.hdf5")
    try:
        append_particles_to_cutout(cutout_file, snap_number, subhalo_id, fetch, api_key=api_key,
                                   sim=sim, halo=halo)
        return append_particles_to_sim_file(cutout_file, z, sim_file, params, cosmo_h=cosmo_h,
                                            field_names=field_names, overwrite=overwrite)
    finally:
        if not keep and os.path.exists(cutout_file):
            os.remove(cutout_file)






